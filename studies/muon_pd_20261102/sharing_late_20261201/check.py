"""Rebuild the 60-row table from original-mode receipts; audit saved coordinates with NumPy."""
import argparse
import csv
import io
import platform
import socket

import numpy as np

from score import (DOC, GATE, GRID, HERE, HISTORY, INPUTS, ODD, RAW, REPO, TOL, base,
                   check_gate, new_json, outdir, read_json, torch, verify_inventory, worker_setup)

# Cover all laws, models and odd steps. This selection is independent of score values.
WITNESSES = {
    ("Ring8", "state_midpoint4", 15000), ("W25", "stage_operator_midpoint4", 17000),
    ("W50", "contrast_operator_midpoint4", 19000), ("G30", "free_isru", 15000),
    ("Ring8", "swiglu64", 19000),
}


def recompute(paths, law, manifest):
    with np.load(manifest["shared_banks"], allow_pickle=False) as banks:
        directions = banks["directions"]
        if law == "Ring8":
            targets = np.concatenate([banks[f"orbit_target_{b}"] for b in range(4)])
    if law != "Ring8":
        with np.load(manifest["laws"][law]["assets"], allow_pickle=False) as assets:
            targets = np.concatenate([assets[f"target_{b}"] for b in range(4)])
    samples = np.concatenate([np.load(p, allow_pickle=False) for p in paths])
    assert samples.shape == targets.shape == (131072, 2) and directions.shape == (256, 2)
    # Compute the empirical 1-D transport cost for each projection, pooling
    # all four banks before sorting. This path does not call any study metric.
    costs = []
    for direction in directions:
        left = np.sort(samples @ direction)
        right = np.sort(targets @ direction)
        costs.append(np.mean(np.square(left - right), dtype=np.float64))
    return float(np.sqrt(np.mean(costs)))


def collect():
    hashes, published = verify_inventory((*GATE, *ODD))
    gate = check_gate(published)
    assert gate == read_json(RAW / "gate/pass.json")
    m = read_json(INPUTS)
    for key, path in [(m["shared_banks_sha256"], m["shared_banks"]),
                      *((v["sha256"], v["assets"]) for v in m["laws"].values())]:
        assert base.digest(path) == key, path
    inventory = {p for p in (RAW / "odd").glob("*/*/*/result.json")}
    assert inventory == {outdir(case) / "result.json" for case in ODD}
    rows, receipts, audits = [], [], []
    for case in ODD:
        law, model, step = case
        path = outdir(case) / "result.json"
        r = read_json(path)
        assert tuple(r[k] for k in ("law", "model", "step")) == case
        assert r["checkpoint_sha256"] == hashes[case] and set(r["sampling"]) == {"original"}, case
        z = r["sampling"]["original"]
        assert not z["shortcut"] and [b["bank"] for b in z["banks"]] == list(range(4)), case
        paths = [outdir(case) / f"original-bank{b}.npy" for b in range(4)]
        counts = np.sum([b["nearest_counts"] for b in z["banks"]], axis=0)
        assert counts.sum() == 131072 and list(counts) == z["nearest_counts"]
        weights = np.asarray(m["laws"][law]["mode_weights"])
        assert abs(np.abs(counts / 131072 - weights).sum() - z["mass_l1"]) <= 1e-12
        for bank, bankfile in zip(z["banks"], paths, strict=True):
            assert str(bankfile) == bank["file"] and base.digest(bankfile) == bank["sha256"], bankfile
        row = dict(law=law, model=model, step=step, original_pooled_sw2=z["pooled_sw2"],
                   **{f"original_bank{b['bank']}_sw2": b["sw2"] for b in z["banks"]},
                   original_mass_l1=z["mass_l1"], checkpoint_sha256=hashes[case])
        rows.append(row)
        receipts.append(dict(path=str(path), sha256=base.digest(path)))
        if case in WITNESSES:
            value = recompute(paths, law, m)
            error = abs(value-z["pooled_sw2"])
            assert error <= TOL, (case, error)
            audits.append(dict(law=law, model=model, step=step, numpy_sw2=value, abs_error=error))
            print("NUMPY", *case, repr(value), "abs_error", error, flush=True)
    assert len(rows) == 60 and len(audits) == len(WITNESSES)
    result = read_json(HISTORY / "results.json")
    sources = dict(result["source_sha256"])
    for path in (HERE/"check.py", HERE/"score.py", DOC/"protocol.md", HISTORY/"results.csv", HISTORY/"results.json"):
        sources[str(path.relative_to(REPO))] = base.digest(path)
    config = dict(laws=GRID["laws"], models=GRID["models"], model_seed=0, steps=[15000,17000,19000],
                  field="original", solver="Heun", heun_steps=128, dtype="float64", device="cpu",
                  stream=2026112200, banks=4, base_sources_per_bank=4096, rotations=8,
                  directions=256, points_per_bank=32768, batch=1024, tolerance=TOL,
                  manifest=str(INPUTS), manifest_sha256=base.digest(INPUTS), shared_banks=m["shared_banks"],
                  shared_banks_sha256=m["shared_banks_sha256"], shared_arrays=m["shared_arrays"],
                  laws_assets={law:{k:v[k] for k in ("dataset","manifest_sha256","assets","sha256","arrays")}
                               for law,v in m["laws"].items()})
    timing = {phase:read_json(RAW / phase / "complete.json") for phase in ("gate","odd")}
    assert timing["gate"]["count"] == 3 and timing["odd"]["count"] == 60
    assert timing["gate"]["end"] <= timing["odd"]["start"]
    doc = dict(configuration=config, source_sha256=sources, timings=timing, gate=gate, rows=rows,
               raw_receipts=receipts, independent_numpy=audits, host=socket.gethostname(),
               versions=dict(python=platform.python_version(),numpy=np.__version__,pytorch=torch.__version__))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return doc, buf.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    worker_setup()
    doc, table = collect()
    jp, cp = DOC / "results.json", DOC / "results.csv"
    if args.write:
        if jp.exists() or cp.exists():
            raise FileExistsError("Refusing to replace published results")
        new_json(jp, doc)
        with cp.open("xb") as f:
            f.write(table)
    assert read_json(jp) == doc and cp.read_bytes() == table
    print("PASS: 3 reproduction cases, 60 rows, 240 sample files, 5 independent pooled SW2 checks")


if __name__ == "__main__":
    main()
