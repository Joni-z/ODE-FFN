"""Run one registered cell using the pinned training loop and its original optimizer."""
import argparse
import os
import random
import resource
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from prepare import GRID, OUT, base, new_json, read_json
from common import torch
from gpu_resolution import builder


def equal_state(left, right):
    if isinstance(left, torch.Tensor):
        if left.shape != right.shape or left.dtype != right.dtype:
            return False
        return torch.equal(left.reshape(-1).contiguous().view(torch.uint8),
                           right.reshape(-1).contiguous().view(torch.uint8))
    if isinstance(left, np.ndarray):
        return left.dtype == right.dtype and left.shape == right.shape and left.tobytes()==right.tobytes()
    if isinstance(left, dict):
        return left.keys()==right.keys() and all(equal_state(left[k],right[k]) for k in left)
    if isinstance(left,(tuple,list)):
        return len(left)==len(right) and all(equal_state(a,b) for a,b in zip(left,right))
    return left==right


def compare_checkpoint(path, archive):
    a = torch.load(path, map_location="cpu", weights_only=False)
    b = torch.load(archive, map_location="cpu", weights_only=False)
    # Only the per-run configuration hash necessarily differs (checkpoint cadence and paths).
    assert a.keys()==b.keys()
    keys = a.keys()-{"config_sha256"}
    mismatches=sorted(k for k in keys if not equal_state(a[k],b[k]))
    delta=max(float((v.double()-b["model"][k].double()).abs().max()) for k,v in a["model"].items())
    return dict(step=a["step"], mismatches=mismatches, max_parameter_diff=delta,
                archive_sha256=base.digest(archive), checkpoint_sha256=base.digest(path))


def run(law, family, dest):
    started=time.monotonic()
    inputs=read_json(OUT/"inputs/manifest.json")
    source=inputs["models"][family]
    data=inputs["laws"][law]
    original=source["config"]
    dataset=data["dataset"]
    model_id=original["models"][0]
    cfg=dict(original, data_root=data["data_root"], datasets=[dataset], checkpoint_interval=1000)
    assert (cfg["steps"],cfg["batch_size"],cfg["seeds"])==(20000,512,[0])
    archive=Path(source["archive"])
    folder=Path(cfg["data_root"])
    assert base.digest(folder/"manifest.json")==data["manifest_sha256"]
    base.verify_sources()
    for k, entry in read_json(folder/"manifest.json")["files"].items():
        if k.startswith(dataset+"/"):
            assert base.digest(folder/k)==entry["sha256"]
    run_dir=dest/cfg["experiment_id"]/dataset/model_id/"seed000"
    new_json(dest/"config.json", cfg)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train=base.train
    train.VelocityNet=lambda dim,_id,**kw: builder(dim,family)
    opt=original["cell"]
    def optimizer(model):
        return base.ProjectionOptimizer(model,opt["optimizer"],opt["projection_lr"],run_dir/"update_spectra.jsonl")

    original_snapshot=train.save_snapshot
    records={}
    def save(directory,model,optim,data_rng,step,*args):
        before=(torch.get_rng_state(), data_rng.get_state(), np.random.get_state(), random.getstate())
        path=original_snapshot(directory,model,optim,data_rng,step,*args)
        if step%1000==0:
            records[step]=dict(path=str(path),sha256=base.digest(path))
        counterpart=archive/"checkpoints"/path.name
        audit=None
        if law=="Ring8" and counterpart.is_file():
            audit=compare_checkpoint(path,counterpart)
            new_json(dest/"archive-checks"/(path.stem+".json"),audit)
        assert equal_state(before,(torch.get_rng_state(),data_rng.get_state(),np.random.get_state(),random.getstate()))
        print(dict(phase="checkpoint",step=step,archive_check=audit and audit["mismatches"],
                   seconds=time.monotonic()-started,pid=os.getpid(),maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),flush=True)
        if audit and step==20000 and source["provenance"]=="cpu" and audit["mismatches"]:
            raise RuntimeError(f"Ring8 endpoint differs from archived CPU run: {audit}")
        return path
    train.save_snapshot=save
    train.run(SimpleNamespace(config=str(dest/"config.json"),dataset=dataset,model=model_id,
                              seed=0,device="cpu",output_root=str(dest),steps=None,
                              dry_run=False,resume=None,optimizer_factory=optimizer))
    assert set(records)==set(range(0,20001,1000))
    new_json(dest/"complete.json",dict(law=law,model=family,pid=os.getpid(),device="cpu",
                                       seconds=time.monotonic()-started,checkpoints=records,
                                       config_sha256=base.digest(dest/"config.json"),
                                       manifest_sha256=data["manifest_sha256"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("law",choices=GRID["laws"])
    p.add_argument("model",choices=GRID["models"])
    a=p.parse_args()
    dest=OUT/"training"/a.law/a.model
    dest.mkdir(parents=True,exist_ok=False)
    try:
        run(a.law,a.model,dest)
    except BaseException:
        new_json(dest/"failed.json",dict(pid=os.getpid(),error=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
