"""Frozen Stage0 reference on the four archived C8 banks. CPU only."""
import argparse
import json
import os
import resource
import socket
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from check_targets import RING, STUDY, read_json
from common import Projection, base, ev, orbit, sample_stats, torch
from contrast_trial import build_model


def numpy_sw2(samples, targets, directions):
    # Blocks of directions keep peak memory bounded for the 131,072-point pool.
    sums = []
    for d in np.array_split(directions, 32):
        left = np.sort(samples @ d.T, axis=0)
        right = np.sort(targets @ d.T, axis=0)
        sums.append(np.square(left - right).sum(dtype=np.float64))
    return float(np.sqrt(sum(sums) / (len(samples) * len(directions))))


def score(samples, targets, directions):
    # The native metric is an RMS over all directions. Each of the 32
    # blocks contains exactly eight directions and has equal weight.
    vals = [base.train.sliced_w2(samples, targets, d) for d in directions.chunk(32)]
    return float(np.sqrt(np.mean(np.square(vals))))


def load_inputs(workspace):
    raw = workspace / "coefficient-20261116"
    portable = raw / "sharing-symmetry/portable-v2"
    receipt = next(r for r in read_json(portable / "portable.json")["asset_bindings"]
                   if r["dataset"] == RING)
    banks = portable / receipt["file"]
    assert base.digest(banks) == receipt["sha256"]
    with np.load(banks, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    assert {k: ev.array_hash(v) for k, v in arrays.items()} == receipt["arrays"]
    record = STUDY.parents[1] / "docs/research-assessments/2026-11-16-ode-mechanism/coordinate-control/cost.json"
    case = next(r for r in read_json(record)["rows"] if r["dataset"] == RING
                and r["family"] == "contrast_operator_midpoint4")
    folder = raw / "mean-preserving/output/mean_preserving_stages_20261116" / RING / case["id"] / "seed000"
    checkpoint = folder / "checkpoints/step_0020000.pt"
    manifest = workspace / "data/synthetic/v1/manifest.json"
    cfg = read_json(folder / "config.json")
    identity = case["checkpoint"]
    assert base.digest(checkpoint) == identity["checkpoint_sha256"]
    assert base.digest(folder / "config.json") == identity["config_sha256"]
    assert base.digest(manifest) == identity["manifest_sha256"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert state["step"] == 20000 and state["config_sha256"] == identity["config_sha256"]
    assert state["dataset_manifest_sha256"] == identity["manifest_sha256"]
    assert cfg["cell"]["substeps"] == 4 and cfg["seeds"] == [0]
    torch.manual_seed(0)
    model = build_model(2, case["family"])
    base.train.restore_model(model, state)
    law = base.train.load_distribution(read_json(manifest)["datasets"][RING])
    return model.double().eval(), law, arrays, dict(**identity, banks_sha256=receipt["sha256"])


def evaluate(workspace, out, log):
    model, law, arrays, identity = load_inputs(workspace)
    snap = ev.tensor_snapshot(model)
    group = torch.from_numpy(arrays["group"])
    directions = torch.from_numpy(arrays["directions"])
    targets = [torch.from_numpy(arrays[f"orbit_target_{b}"]) for b in range(4)]
    projected = Projection(model, group).eval()
    source = torch.from_numpy(arrays["source_0"][:16]).double()
    solve = base.train.generated_samples
    direct = solve(projected, orbit(source, group), 128)
    shortcut = orbit(solve(projected, source, 128), group)
    diff = float((direct - shortcut).abs().max())
    qualified = diff < 1e-9
    log("shortcut-check", max_abs=diff, qualified=qualified)
    results = dict(bindings=identity, seed=0, step=20000, heun_steps=128, dtype="float64",
                   device="cpu", cpu_threads=torch.get_num_threads(), shortcut_max_abs=diff,
                   shortcut_used=qualified, banks={}, pooled={})
    for mode in ("original", "projected"):
        rows = []
        paths = []
        for bank, target in enumerate(targets):
            start = time.monotonic()
            use_shortcut = mode == "projected" and qualified
            key = f"source_{bank}" if use_shortcut else f"orbit_source_{bank}"
            sources = torch.from_numpy(arrays[key]).double()
            net = model if mode == "original" else projected
            chunk = 128 if mode == "projected" else 1024
            ends = []
            for idx, batch in enumerate(sources.split(chunk)):
                ends.append(solve(net, batch, 128))
                if idx % 4 == 0:
                    log("sampling", mode=mode, bank=bank, completed=min((idx+1)*chunk, len(sources)),
                        total=len(sources), bank_seconds=time.monotonic()-start)
            samples = torch.cat(ends)
            if use_shortcut:
                samples = orbit(samples, group)
            assert samples.shape == target.shape and torch.isfinite(samples).all()
            elapsed = time.monotonic() - start
            path = out / f"{mode}-bank{bank}.npy"
            with path.open("xb") as f:
                np.save(f, samples.numpy(), allow_pickle=False)
            sw2 = score(samples, target, directions)
            row = dict(bank=bank, sw2=sw2, sample_seconds=elapsed, sample_sha256=base.digest(path),
                       **sample_stats(samples.numpy(), law, RING))
            rows.append(row)
            paths.append(path)
            log("bank-complete", mode=mode, **row)
        saved = np.concatenate([np.load(p, allow_pickle=False) for p in paths])
        target_pool = torch.cat(targets)
        sw2 = score(torch.from_numpy(saved), target_pool, directions)
        independent = numpy_sw2(saved, target_pool.numpy(), directions.numpy())
        assert abs(sw2 - independent) <= 1e-12, (sw2, independent)
        results["banks"][mode] = rows
        results["pooled"][mode] = dict(sw2=sw2, numpy_sw2=independent,
                                       **sample_stats(saved, law, RING))
        log("pool-complete", mode=mode, sw2=sw2, numpy_sw2=independent)
    ev.same_tensors(model, snap)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    a = parser.parse_args()
    out = a.workspace / "sharing-trajectory-20261130/stage0-reference"
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    with (out / "progress.jsonl").open("x", buffering=1) as f:
        def log(phase, **values):
            usage = resource.getrusage(resource.RUSAGE_SELF)
            row = dict(phase=phase, pid=os.getpid(), host=socket.gethostname(),
                       elapsed=time.monotonic()-started, unix_time=time.time(),
                       cpu_seconds=usage.ru_utime+usage.ru_stime, maxrss_bytes=usage.ru_maxrss, **values)
            line = json.dumps(row, allow_nan=False)
            print(line, file=f)
            print(line, flush=True)
        log("start")
        try:
            with torch.no_grad():
                results = evaluate(a.workspace, out, log)
            results["elapsed_seconds"] = time.monotonic() - started
            with (out / "reference.json").open("x") as result:
                json.dump(results, result, allow_nan=False, indent=2)
            log("complete")
        except BaseException:
            log("failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
