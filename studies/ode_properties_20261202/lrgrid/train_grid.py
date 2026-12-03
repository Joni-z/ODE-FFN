"""Execute the registered training grid for one task, retaining nonfinite cells."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import os
import time
from types import SimpleNamespace
from grid import (CELLS, DATASETS, DIMS, FACTORS, RAW, base, folder, model_for,
                  optimizer, read, reuse, s1, tag, torch, verify_reuse, write)


def train(key):
    task, cell, factor = key
    started = time.time()
    log = RAW / "logs" / task / tag(cell, factor)
    log.parent.mkdir(parents=True, exist_ok=True)
    opt = read(s1.run_folder(task, "euler1") / "config.json")
    data = base.verify_data(s1.WORK / "data/synthetic", opt["cell"])
    assert str(data) == opt["data_root"]
    base.verify_sources()
    run = folder(*key)
    receipt = dict(task=task, cell=cell, factor=factor, lr=3e-4 * factor, seed=0,
                   pid=os.getpid(), device="cpu", threads=torch.get_num_threads(),
                   started_unix=started, parameters=model_for(DIMS[task], cell).parameter_count(),
                   training_path=str(run))
    if reuse(cell, factor):
        receipt.update(status="reused", s1_checkpoint_hashes=verify_reuse(task, cell))
    else:
        name = tag(cell, factor)
        rate = 3e-4 * factor
        method = {"plain": "two projections", "linear": "linear Euler",
                  "S-N1": "Xavier MLP", "S-R1": "Xavier MLP with linear Euler",
                  "swiglu64": "native SwiGLU", "euler1": "ISRU Euler",
                  "midpoint4": "ISRU midpoint"}[cell]
        order = 2 if cell == "midpoint4" else 1 if cell in ("euler1", "linear", "S-R1") else None
        opt.update(experiment_id="s2", models=[name], learning_rate=rate,
                   cell=dict(opt["cell"], id=name, family=cell, solver=method, order=order,
                             substeps=4 if cell == "midpoint4" else order,
                             response=method, role="S2", factor=factor,
                             projection_lr=rate, auxiliary_lr=rate))
        path = RAW / "configs" / task / (name + ".json")
        write(path, opt)
        base.train.VelocityNet = lambda dim, _name, **kw: model_for(dim, cell)
        args = SimpleNamespace(config=str(path), dataset=DATASETS[task], model=name, seed=0,
                               device="cpu", output_root=RAW / "training", steps=None, resume=None,
                               dry_run=False, optimizer_factory=lambda m: optimizer(
                                   m, factor, run / "update_spectra.jsonl"))
        try:
            with log.with_name(name + ".log").open("x") as f, redirect_stdout(f):
                base.train.run(args)
        except FloatingPointError as exc:
            if not str(exc).startswith(("nonfinite loss at step ", "nonfinite gradient at step ")):
                raise
            receipt.update(status="failed", reason=str(exc))
        else:
            assert (run / "COMPLETE").read_text().strip() == "20000"
            receipt.update(status="trained")
    receipt.update(wall_seconds=time.time()-started)
    write(log.with_name(tag(cell, factor) + ".json"), receipt)
    print(task, cell, factor, receipt["status"], flush=True)
    return receipt["wall_seconds"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DATASETS)
    task = parser.parse_args().task
    assert read(RAW / "probe.json")["decision"] == "run"
    if task == "Product16":
        assert read(RAW / "Ring8-evaluated.json")["grid_cells"] == 35
    start = time.time()
    keys = [(task, c, f) for c in CELLS for f in FACTORS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        durations = list(pool.map(train, keys))
    write(RAW / f"{task}-trained.json", dict(grid_cells=len(keys), wall_seconds=time.time()-start,
                                            worker_seconds=sum(durations), completed_unix=time.time()))
