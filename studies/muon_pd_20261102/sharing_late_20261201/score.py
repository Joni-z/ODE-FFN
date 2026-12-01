"""Run the three reproduction cases or the 60 registered original-field evaluations."""
import argparse
import csv
import json
import os
import platform
import socket
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sharing_trajectory_20261130"))
from evaluate_cell import evaluate, torch
from prepare import GRID, OUT as ARCHIVE, REPO, base, new_json, read_json

RAW = ARCHIVE.parent / "sharing-late-20261201"
DOC = REPO / "docs/report4/sharing-late"
HISTORY = DOC.parent / "sharing-equivariance"
INPUTS = ARCHIVE / "inputs/manifest.json"
GATE = (("Ring8", "state_midpoint4", 20000), ("W50", "free_isru", 16000), ("G30", "swiglu64", 18000))
ODD = tuple(product(GRID["laws"], GRID["models"], (15000, 17000, 19000)))
TOL = 1e-12


def outdir(case):
    law, model, step = case
    return RAW / ("gate" if case in GATE else "odd") / law / model / str(step)


def verify_inventory(cases):
    history = read_json(HISTORY / "results.json")
    manifest = read_json(INPUTS)
    assert base.digest(INPUTS) == history["launch"]["inputs_sha256"], INPUTS
    assert base.digest(HISTORY / "results.csv") == history["results_csv_sha256"]
    for path, digest in history["source_sha256"].items():
        assert base.digest(REPO / path) == digest, path
    with (HISTORY / "results.csv").open() as stream:
        published = {(r["law"], r["model"], int(r["step"])): r for r in csv.DictReader(stream)}
    hashes = {}
    for law, model, step in cases:
        key = (law, model, step)
        train = ARCHIVE / "training" / law / model
        run = history["training"][f"{law}/{model}"]["training"]
        cfg = read_json(train / "config.json")
        info = manifest["laws"][law]
        ck = run["checkpoints"][str(step)]
        path = train / cfg["experiment_id"] / info["dataset"] / cfg["models"][0] / "seed000/checkpoints" / f"step_{step:07d}.pt"
        assert str(path) == ck["path"] and path.is_file(), path
        hashes[key] = base.digest(path)
        assert hashes[key] == ck["sha256"] == published[key]["checkpoint_sha256"], path
        assert base.digest(train / "config.json") == run["config_sha256"], train
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert (state["step"], state["config_sha256"], state["dataset_manifest_sha256"]) == (
            step, run["config_sha256"], info["manifest_sha256"]), path
        assert state["identity"] == dict(dataset=info["dataset"], model=cfg["models"][0], seed=0), path
    return hashes, published


def worker_setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def score_case(case, digest):
    law, model, step = case
    folder = outdir(case)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "progress.jsonl").open("x", buffering=1) as stream:
        def log(phase, **kw):
            print(json.dumps(dict(time=time.time(), pid=os.getpid(), phase=phase, **kw)), file=stream)
        log("start", threads=torch.get_num_threads(), interop=torch.get_num_interop_threads())
        with torch.no_grad():
            row = evaluate(law, model, step, ["original"], folder, log)
        assert row["checkpoint_sha256"] == digest and set(row["sampling"]) == {"original"}, case
        new_json(folder / "result.json", row)
        log("complete", seconds=row["seconds"])
    return row["sampling"]["original"]["pooled_sw2"]


def check_gate(published):
    checks = []
    for case in GATE:
        row = read_json(outdir(case) / "result.json")
        reference = float(published[case]["original_pooled_sw2"])
        score = row["sampling"]["original"]["pooled_sw2"]
        error = abs(score-reference)
        print("GATE", *case, "measured", repr(score), "published", repr(reference), "abs_error", error, flush=True)
        if not error <= TOL:
            raise ValueError(f"Reproduction gate failed for {case}: {error}")
        checks.append(dict(law=case[0], model=case[1], step=case[2], measured=score, published=reference, abs_error=error))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gate", "odd"))
    phase = parser.parse_args().phase
    if platform.system() != "Darwin" or not socket.gethostname().lower().startswith("zzzs-mac-mini"):
        raise RuntimeError("This study runs only on the Mac mini")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if os.environ.get(key) != "1":
            raise RuntimeError(f"Set {key}=1 before starting Python")
    worker_setup()
    cases = GATE if phase == "gate" else ODD
    hashes, published = verify_inventory((*GATE, *ODD))
    if phase == "odd":
        assert check_gate(published) == read_json(RAW / "gate/pass.json")
    phase_dir = RAW / phase
    phase_dir.mkdir(parents=True, exist_ok=False)
    started = time.time()
    print("START", phase, len(cases), socket.gethostname(), os.getloadavg(), flush=True)
    with ProcessPoolExecutor(3, mp_context=get_context("spawn"), initializer=worker_setup) as pool:
        todo = iter(cases)
        active = {}
        while True:
            for _ in range(3-len(active)):
                case = next(todo, None)
                if case is not None:
                    active[pool.submit(score_case, case, hashes[case])] = case
            if not active:
                break
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for job in finished:
                print("SCORED", *active.pop(job), repr(job.result()), flush=True)
    if phase == "gate":
        new_json(phase_dir / "pass.json", check_gate(published))
    new_json(phase_dir / "complete.json", dict(start=started, end=time.time(), count=len(cases), pid=os.getpid()))
    print("COMPLETE", phase, len(cases), flush=True)


if __name__ == "__main__":
    main()
