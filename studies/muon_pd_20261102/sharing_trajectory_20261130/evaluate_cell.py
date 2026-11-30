"""Score a saved checkpoint using a complete C8 field orbit and paired Heun128 samples."""
import argparse
import json
import os
import resource
import time
import traceback
from pathlib import Path

import numpy as np
from prepare import GRID, OUT, REPO, RING, new_json, read_json
from common import Projection, base, orbit, pullback, sample_stats, torch
from gpu_resolution import builder
from stage0_reference import numpy_sw2, score


def decompose(v, u):
    v_bar, u_bar = v.mean(0), u.mean(0)
    dv, du = v-v_bar, u-u_bar
    def mse(z):
        return float(z.square().mean())
    total, preserved, breaking = mse(v-u), mse(v_bar-u_bar), mse(dv-du)
    residual = abs(total-preserved-breaking)/max(total,np.finfo(float).tiny)
    assert residual < 1e-10, (total,preserved,breaking,residual)
    return dict(total_mse=total,preserved_error=preserved,breaking_error=breaking,
                model_asymmetry=mse(dv),target_asymmetry=mse(du),identity_relative=residual)


def field_metrics(model, data, group):
    x=torch.from_numpy(data["field_x"])
    t=torch.from_numpy(data["field_t"])
    pred=torch.cat([model(a,b) for a,b in zip(x.split(1024),t.split(1024))])
    v=pullback(pred.reshape(8,4096,2),group)
    u=pullback(torch.from_numpy(data["field_oracle"]).reshape(8,4096,2),group)
    result=decompose(v,u)
    bins=t[:4096,0]
    result["time_bins"]=[]
    for i in range(5):
        mask=(bins>=i/5)&((bins<(i+1)/5) if i<4 else (bins<=1))
        assert mask.any()
        result["time_bins"].append(dict(start=i/5,end=(i+1)/5,count=int(mask.sum()),**decompose(v[:,mask],u[:,mask])))
    assert sum(z["count"] for z in result["time_bins"])==4096
    return result


def masses(samples, law, label):
    arr=samples.numpy()
    labels=np.sum((arr[:,None]-law.means)**2,axis=-1).argmin(axis=1)
    counts=np.bincount(labels,minlength=8)
    row=dict(nearest_counts=counts.tolist(),mass_l1=float(np.abs(counts/len(arr)-law.weights).sum()))
    if label=="Ring8":
        row["sector_l1"]=sample_stats(arr,law,RING)["sector_l1"]
    return row


def generation(model, law, label, assets, shared, group, modes, out, step, log):
    directions=torch.from_numpy(shared["directions"])
    projected=Projection(model,group).eval()
    solve=base.train.generated_samples
    qualification=None
    if "projected" in modes:
        src=torch.from_numpy(shared["source_0"][:16]).double()
        direct=solve(projected,orbit(src,group),128)
        short=orbit(solve(projected,src,128),group)
        qualification=float((direct-short).abs().max())
    results={}
    for mode in modes:
        started=time.monotonic()
        shortcut=mode=="projected" and qualification < 1e-9
        net=model if mode=="original" else projected
        rows=[]
        arrays=[]
        target_banks=[]
        for b in range(4):
            t0=time.monotonic()
            src=shared[f"source_{b}" if shortcut else f"orbit_source_{b}"]
            # For Ring8 the scorer consumes the archived target array directly.
            bank=shared[f"orbit_target_{b}"] if label=="Ring8" else assets[f"target_{b}"]
            target=torch.from_numpy(bank)
            target_banks.append(target)
            ends=[]
            batches=torch.from_numpy(src).double().split(1024 if mode=="original" else 128)
            for i,batch in enumerate(batches):
                ends.append(solve(net,batch,128))
                if i%8==0:
                    log("sampling",mode=mode,bank=b,chunk=i+1,chunks=len(batches))
            value=torch.cat(ends)
            if shortcut:
                value=orbit(value,group)
            assert value.shape==(32768,2) and torch.isfinite(value).all()
            file=out/f"{mode}-bank{b}.npy"
            with file.open("xb") as f:
                np.save(f,value.numpy(),allow_pickle=False)
            arrays.append(value)
            rows.append(dict(bank=b,sw2=score(value,target,directions),**masses(value,law,label),
                             file=str(file),sha256=base.digest(file),seconds=time.monotonic()-t0))
            log("bank-scored",mode=mode,bank=b,sw2=rows[-1]["sw2"])
        samples=torch.cat(arrays)
        targets=torch.cat(target_banks)
        pooled=score(samples,targets,directions)
        row=dict(banks=rows,pooled_sw2=pooled,**masses(samples,law,label),
                 shortcut=shortcut,seconds=time.monotonic()-started)
        if step==20000:
            # Independent calculation starts from the persisted bytes.
            saved=np.concatenate([np.load(b["file"],allow_pickle=False) for b in rows])
            row["independent_numpy_sw2"]=numpy_sw2(saved,targets.numpy(),directions.numpy())
            assert abs(pooled-row["independent_numpy_sw2"])<=1e-12
        results[mode]=row
    return results,qualification


def ring_reference(family):
    if family=="contrast_operator_midpoint4":
        r=read_json(OUT/"stage0-reference/reference.json")["pooled"]
        return {mode+"_pooled_sw2":r[mode]["sw2"] for mode in r}
    historical=REPO/"docs/research-assessments/2026-11-16-ode-mechanism/sharing-symmetry/comparison.json"
    return next(r for r in read_json(historical)["rows"] if r["dataset"]==RING and r["family"]==family)


def evaluate(label,family,step,modes,out,log):
    t0=time.monotonic()
    inputs=read_json(OUT/"inputs/manifest.json")
    law_info=inputs["laws"][label]
    law=base.train.load_distribution(law_info["distribution"])
    assert base.digest(law_info["assets"])==law_info["sha256"]
    assert base.digest(inputs["shared_banks"])==inputs["shared_banks_sha256"]
    train_root=OUT/"training"/label/family
    cfg=read_json(train_root/"config.json")
    model_id=cfg["models"][0]
    ckpt=train_root/cfg["experiment_id"]/law_info["dataset"]/model_id/"seed000/checkpoints"/f"step_{step:07d}.pt"
    state=torch.load(ckpt,map_location="cpu",weights_only=False)
    assert state["step"]==step and state["config_sha256"]==base.digest(train_root/"config.json")
    assert state["dataset_manifest_sha256"]==law_info["manifest_sha256"]
    assert state["identity"]==dict(dataset=law_info["dataset"],model=model_id,seed=0)
    torch.manual_seed(0)
    model=builder(2,family)
    base.train.restore_model(model,state)
    model=model.double().eval()
    with np.load(law_info["assets"],allow_pickle=False) as data, np.load(inputs["shared_banks"],allow_pickle=False) as shared:
        group=torch.from_numpy(shared["group"])
        field=field_metrics(model,data,group)
        log("field-scored",relative_residual=field["identity_relative"])
        sampling,qualification=generation(model,law,label,data,shared,group,modes,out,step,log) if modes else ({},None)
    record=dict(law=label,model=family,step=step,field=field,sampling=sampling,
                checkpoint=str(ckpt),checkpoint_sha256=base.digest(ckpt),shortcut_max_abs=qualification,
                seconds=time.monotonic()-t0)
    if set(sampling)=={"original","projected"}:
        record["projection_penalty"]=sampling["projected"]["pooled_sw2"]-sampling["original"]["pooled_sw2"]
    if label=="Ring8" and step==20000:
        ref=ring_reference(family)
        measured={mode+"_pooled_sw2":r["pooled_sw2"] for mode,r in sampling.items()}
        if family!="contrast_operator_midpoint4":
            for key,field_key in [("total_field_mse","total_mse"),("projected_field_mse","preserved_error"),("breaking_field_mse","breaking_error")]:
                measured[key]=field[field_key]
            for mode in sampling:
                measured[mode+"_balance_l1"]=sampling[mode]["sector_l1"]
        record["historical_comparison"]={k:dict(measured=v,archived=ref[k],difference=v-ref[k]) for k,v in measured.items()}
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("law",choices=GRID["laws"])
    p.add_argument("model",choices=GRID["models"])
    p.add_argument("step",type=int,choices=range(1000,20001,1000))
    p.add_argument("--projected-every",type=int,required=True,choices=(2000,4000))
    a=p.parse_args()
    modes=[]
    if a.step%2000==0:
        modes.append("original")
    if a.step%a.projected_every==0:
        modes.append("projected")
    out=OUT/"evaluation"/a.law/a.model/f"{a.step:05}"
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (out/"progress.jsonl").open("x",buffering=1) as stream:
        def log(phase,**values):
            print(json.dumps(dict(phase=phase,law=a.law,model=a.model,step=a.step,pid=os.getpid(),
                                  unix=time.time(),cpu=time.process_time(),
                                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**values)),file=stream)
        try:
            with torch.no_grad():
                result=evaluate(a.law,a.model,a.step,modes,out,log)
            new_json(out/"result.json",result)
            log("complete",seconds=result["seconds"])
        except BaseException:
            log("failed",error=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
