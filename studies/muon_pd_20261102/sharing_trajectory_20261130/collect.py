"""Verify the registered grid, assemble full-precision evidence and draw three figures."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from prepare import HERE, REPO, OUT, GRID, base, read_json
from stage0_reference import numpy_sw2
from common import ev

DOC = REPO/"docs/report4/sharing-equivariance"
SHARED = "state_midpoint4"
LABELS = dict(state_midpoint4="Shared",stage_operator_midpoint4="Stage",
              contrast_operator_midpoint4="Stage0",free_isru="Free ISRU",swiglu64="SwiGLU")


def flatten(record):
    row={k:record[k] for k in ("law","model","step","checkpoint_sha256")}
    field=record["field"]
    row.update({k:v for k,v in field.items() if k!="time_bins"})
    for i,interval in enumerate(field["time_bins"]):
        for k,v in interval.items():
            row[f"time_{i+1}_{k}"]=v
    for mode,m in record["sampling"].items():
        for k in ("pooled_sw2","mass_l1","sector_l1"):
            if k in m:
                row[f"{mode}_{k}"]=m[k]
        for b in m["banks"]:
            for k in ("sw2","mass_l1","sector_l1"):
                if k in b:
                    row[f"{mode}_bank{b['bank']}_{k}"]=b[k]
    if "projection_penalty" in record:
        row["projection_penalty"]=record["projection_penalty"]
    return row


def add_differences(rows):
    index={(r["law"],r["model"],r["step"]):r for r in rows}
    for row in rows:
        shared=index[row["law"],SHARED,row["step"]]
        if row["model"]==SHARED:
            continue
        row["asymmetry_minus_shared"]=row["model_asymmetry"]-shared["model_asymmetry"]
        for mode in ("original","projected"):
            key=mode+"_pooled_sw2"
            if key not in row:
                continue
            row[mode+"_pooled_sw2_minus_shared"]=row[key]-shared[key]
            count=0
            for b in range(4):
                key=f"{mode}_bank{b}_sw2"
                val=row[key]-shared[key]
                row[key+"_minus_shared"]=val
                count+=val>0
            row[mode+"_banks_above_shared"]=count


def figures(rows, out):
    os.environ.setdefault("MPLCONFIGDIR",str(OUT/"plot-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    out.mkdir(exist_ok=False)
    models=GRID["models"]
    laws=GRID["laws"]
    def selected(law,model):
        return [r for r in rows if r["law"]==law and r["model"]==model]
    def save(fig,name):
        fig.savefig(out/name,dpi=170,bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,layout="constrained")
    for law,ax in zip(laws,axes.flat):
        for m in models:
            seq=selected(law,m)
            ax.plot([r["step"]/1000 for r in seq],[r["model_asymmetry"] for r in seq],label=LABELS[m])
        ax.set_title(law)
        ax.grid(axis="y",alpha=.2)
    fig.supxlabel("Training updates (thousands)")
    fig.supylabel("Model asymmetry (mean squared velocity)")
    axes[0,0].legend(fontsize=8)
    save(fig,"asymmetry.png")
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True,layout="constrained")
    for mode,ax in zip(("original","projected"),axes):
        key=mode+"_pooled_sw2"
        for m in models:
            seq=[r for r in selected("Ring8",m) if key in r]
            ax.plot([r["step"]/1000 for r in seq],[r[key] for r in seq],marker=".",label=LABELS[m])
        ax.set_title("Original field" if mode=="original" else "C8-projected field")
        ax.set_xlabel("Training updates (thousands)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("Ring8 pooled SW2")
    axes[1].legend(fontsize=8)
    save(fig,"ring8-sw2.png")
    fig,(left,right)=plt.subplots(1,2,figsize=(9,4),sharey=True,width_ratios=[3,1],layout="constrained")
    for i,m in enumerate(models[1:]):
        vals={law:selected(law,m)[-1]["original_pooled_sw2_minus_shared"] for law in laws}
        left.plot([0,.25,.5],[vals[l] for l in laws[:3]],marker="o",label=LABELS[m],color=f"C{i+1}")
        right.scatter([0],[vals["G30"]],color=f"C{i+1}",marker=["o","^","s","D"][i])
    left.set_xticks([0,.25,.5],["Ring8","W25","W50"])
    right.set_xticks([0],["G30"])
    left.set_xlabel("Mode-mass tilt")
    right.set_xlabel("Mode placement")
    left.set_ylabel("Comparator − shared pooled SW2 at 20k")
    for ax in (left,right):
        ax.axhline(0,lw=.8,color=".4")
    left.legend(fontsize=8)
    save(fig,"endpoint-advantage.png")


def main():
    queue=read_json(OUT/"queue/terminal.json")
    assert not queue["failed"] and not queue["not_started"] and len(queue["completed"])==418
    launch=read_json(OUT/"queue/launch.json")
    budget=launch["budget"]
    inputs=read_json(OUT/"inputs/manifest.json")
    assert launch["inputs_sha256"]==base.digest(OUT/"inputs/manifest.json")
    assert base.digest(inputs["shared_banks"])==inputs["shared_banks_sha256"]
    with np.load(inputs["shared_banks"],allow_pickle=False) as z:
        dirs=z["directions"]
    rows,records,training=[],[],{}
    for law in GRID["laws"]:
        data=inputs["laws"][law]
        assert base.digest(data["assets"])==data["sha256"]
        split_manifest=Path(data["data_root"])/"manifest.json"
        assert base.digest(split_manifest)==data["manifest_sha256"]
        split_bindings=read_json(split_manifest)["files"]
        data["split_files"]={k:v for k,v in split_bindings.items() if k.startswith(data["dataset"]+"/")}
        with np.load(data["assets"],allow_pickle=False) as z:
            assert {k:ev.array_hash(z[k]) for k in z.files}==data["arrays"]
            target=np.concatenate([z[f"target_{i}"] for i in range(4)])
        for model in GRID["models"]:
            work=OUT/"training"/law/model
            complete=read_json(work/"complete.json")
            assert len(complete["checkpoints"])==21
            cell=dict(training=complete,config=read_json(work/"config.json"))
            if law=="Ring8":
                cmp=read_json(work/"archive-checks/step_0020000.json")
                assert not cmp["mismatches"] and cmp["max_parameter_diff"]==0
                cell["historical_checkpoint"]=cmp
            training[law+"/"+model]=cell
            for step in range(1000,20001,1000):
                r=read_json(OUT/"evaluation"/law/model/f"{step:05}"/"result.json")
                assert (r["law"],r["model"],r["step"])==(law,model,step)
                assert base.digest(r["checkpoint"])==r["checkpoint_sha256"]==complete["checkpoints"][str(step)]["sha256"]
                assert max(p["identity_relative"] for p in [r["field"],*r["field"]["time_bins"]])<1e-10
                expected={m for m,k in [("original",2000),("projected",budget["projected_every"])] if step%k==0}
                assert set(r["sampling"])==expected
                for mode,sample in r["sampling"].items():
                    assert [b["bank"] for b in sample["banks"]]==list(range(4))
                    for b in sample["banks"]:
                        assert base.digest(b["file"])==b["sha256"]
                    if step==20000:
                        draws=np.concatenate([np.load(b["file"],allow_pickle=False) for b in sample["banks"]])
                        val=numpy_sw2(draws,target,dirs)
                        assert abs(sample["pooled_sw2"]-val)<=1e-12
                        assert abs(sample["independent_numpy_sw2"]-val)<=1e-12
                rows.append(flatten(r))
                records.append(r)
    assert len(rows)==400
    add_differences(rows)
    old=read_json(DOC/"results.json")
    assert old["record_type"]=="frozen_reference_preflight"
    with (DOC/"results.csv").open("x",newline="") as handle:
        columns=list(dict.fromkeys(k for r in rows for k in r))
        writer=csv.DictWriter(handle,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    figures(rows,DOC/"figures")
    modules={Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m,"__file__",None)}
    source_paths={p for p in modules if p.is_relative_to(STUDY_ROOT) and p.suffix==".py"}
    source_paths.update(HERE.glob("*.py"))
    sources={str(p.relative_to(REPO)):base.digest(p) for p in sorted(source_paths)}
    result=dict(record_type="completed_trajectories",grid=GRID,inputs=inputs,training=training,
                launch=launch,terminal=queue,source_sha256=sources,results_csv_sha256=base.digest(DOC/"results.csv"),
                frozen_reference=old,checkpoint_evaluations=records,
                figures={p.name:base.digest(p) for p in (DOC/"figures").iterdir()})
    temp=DOC/"results.json.tmp"
    with temp.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")
    temp.replace(DOC/"results.json")
    print("verified",len(training),"runs,",len(rows),"rows,",sum(len(r["sampling"]) for r in records),"sampling evaluations")


STUDY_ROOT=HERE.parent
if __name__=="__main__":
    main()
