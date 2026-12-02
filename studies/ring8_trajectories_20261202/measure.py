"""Time the registered workload, then record the 31 trajectories on the local CPU."""
import argparse
import csv
import io
import json
import multiprocessing as mp
import os
import platform
import socket
import sys
import time

import numpy as np
import torch

from trajectory import (BATCH, CASES, DOC, FD_ATOL, FD_EPS, FD_RTOL, FD_SAMPLES, FD_STATES,
                        HEUN, HISTORY, INPUTS, LABELS, METRICS, N, RAW, STEPS, base,
                        fields, inventory, read_json, record, sample_metrics, source_bank, worker_setup)

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
LIMIT = 2 * 3600
WORKERS = 3


def save_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def probe(root):
    started = time.time()
    checkpoints = inventory()
    source, binding = source_bank()
    runs = []
    serial_estimate = 0.
    for case in [(label, 15000) for label in LABELS] + [("Exact", None)]:
        label, step = case
        start = time.monotonic()
        native, differentiable = fields(case, checkpoints.get(case))
        arrays, error, fd = record(native, differentiable, source[:BATCH], check_fd=label in ("Exact", "Shared"))
        sample_metrics(arrays)
        seconds = time.monotonic() - start
        runs.append(dict(model=label, step=step, samples=BATCH, seconds=seconds, endpoints_equal=True,
                         differentiable_velocity_max_abs=error, fd_max_abs_by_step=fd))
        serial_estimate += seconds * (N / BATCH) * (len(STEPS) if step is not None else 1)
        print("Probe", label, f"{seconds:.3f}s", flush=True)
    # Conservative gate: charge serial time for all rows, plus a 25% margin for I/O and verification.
    finished = time.time()
    projected = (finished - started) + 1.25 * serial_estimate
    result = dict(start_unix=started, end_unix=finished, source=binding, rows=runs,
                  fd=dict(epsilon=FD_EPS, atol=FD_ATOL, rtol=FD_RTOL, first_samples=FD_SAMPLES,
                          predictor_step_indices=FD_STATES),
                  serial_estimate_seconds=serial_estimate, projected_total_seconds=projected,
                  budget_seconds=LIMIT, within_budget=projected <= LIMIT)
    save_json(root / "probe.json", result)
    if not result["within_budget"]:
        raise RuntimeError(f"Projection {projected:.1f}s exceeds budget {LIMIT}s")
    print("Projection including probe and margin", f"{projected:.1f}s", flush=True)


def measure_case(task):
    root, case, checkpoint = task
    start = time.monotonic()
    source, _ = source_bank()
    native, differentiable = fields(case, checkpoint)
    batches = []
    max_error = 0.
    for batch in source.split(BATCH):
        arrays, error, _ = record(native, differentiable, batch)
        arrays.update(sample_metrics(arrays))
        batches.append(arrays)
        max_error = max(max_error, error)
    combined = {key: torch.cat([b[key] for b in batches]).numpy() for key in batches[0]}
    if not all(np.isfinite(a).all() for a in combined.values()):
        raise ValueError(f"Nonfinite arrays in {case}")
    label, step = case
    filename = (label if step is None else f"{label}-{step}") + ".npz"
    path = root / filename
    with path.open("xb") as f:
        np.savez(f, **combined)
    return dict(model=label, step=step, family=LABELS.get(label), checkpoint=checkpoint,
                file=filename, sha256=base.digest(path), endpoints_equal=True,
                endpoint_max_abs=float(np.abs(combined["state"][:, -1] - combined["native_endpoint"]).max()),
                differentiable_velocity_max_abs=max_error, seconds=time.monotonic()-start,
                means={key: float(combined[key].mean()) for key in METRICS})


def measure(root):
    gate = read_json(root / "probe.json")
    if not gate["within_budget"] or gate["projected_total_seconds"] > LIMIT:
        raise ValueError("Probe exceeds time budget")
    deadline = gate["start_unix"] + LIMIT
    if time.time() >= deadline:
        raise TimeoutError("Probe and measurement window expired")
    checkpoints = inventory()
    _, binding = source_bank()
    assert binding == gate["source"]
    started = time.time()
    jobs = [(root, case, checkpoints.get(case)) for case in CASES]
    rows = {}
    with mp.get_context("spawn").Pool(WORKERS, initializer=worker_setup) as pool:
        completed = pool.imap_unordered(measure_case, jobs)
        for i in range(len(jobs)):
            row = completed.next(timeout=max(0., deadline - time.time()))
            rows[row["model"], row["step"]] = row
            print(f"{i+1}/{len(jobs)}", row["model"], row["step"], f"{row['seconds']:.3f}s", flush=True)
    ordered = [rows[case] for case in CASES]
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=["model", "step", "samples", *METRICS], lineterminator="\n")
    writer.writeheader()
    for r in ordered:
        writer.writerow(dict(model=r["model"], step=r["step"], samples=N, **r["means"]))
    with (DOC / "results.csv").open("x", newline="") as f:
        f.write(table.getvalue())
    save_json(DOC / "results.json", dict(
        raw_directory=str(root), probe_sha256=base.digest(root / "probe.json"), probe=gate,
        inputs_manifest=str(INPUTS), inputs_sha256=base.digest(INPUTS),
        checkpoint_records="docs/report4/sharing-equivariance/results.json",
        checkpoint_records_sha256=base.digest(HISTORY / "results.json"),
        source=binding, host=socket.gethostname(), python=sys.version.split()[0],
        torch=torch.__version__, numpy=np.__version__, device="cpu", dtype="float64",
        seed=0, heun_steps=HEUN, samples=N, batch=BATCH, workers=WORKERS, threads_per_worker=1,
        start_unix=started, end_unix=time.time(), results_csv_sha256=base.digest(DOC / "results.csv"),
        rows=ordered))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "measure"))
    args = parser.parse_args()
    if platform.system() != "Darwin" or not socket.gethostname().lower().startswith("zzzs-mac-mini"):
        raise RuntimeError("This registration is for the local Mac mini CPU")
    if not __debug__ or any(os.environ.get(v) != "1" for v in THREAD_VARS):
        raise RuntimeError("Run without -O and set the four numerical thread variables to 1")
    worker_setup()
    RAW.mkdir(exist_ok=True)
    (probe if args.phase == "probe" else measure)(RAW)
