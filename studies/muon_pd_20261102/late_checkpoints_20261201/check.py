"""Recompute pooled SW2 from saved native samples, verify receipts, and collect."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

from score import (ASSETS, BANK, CONFIG, DATASET, DOC, EQUAL, HERE, MANIFEST, MID, OUT,
                   ROOT, SHARING, STEPS, TOL, WORK, cell, digest, inventory, np,
                   read, records, write_new)


def numpy_sw2(generated, target, directions):
    """Sort projections of the saved points. Pool by sorting all banks together."""
    x = generated.reshape(-1, 2).astype(np.float64)
    y = target.reshape(-1, 2).astype(np.float64)
    total = 0.0
    for d in directions.astype(np.float64):
        gx = np.sort(x[:, 0] * d[0] + x[:, 1] * d[1])
        ty = np.sort(y[:, 0] * d[0] + y[:, 1] * d[1])
        total += np.square(gx - ty).sum()
    return float(np.sqrt(total / (len(x) * len(directions))))


def verify_midpoint_tensors(path):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    archive_dir = read(WORK / "sharing-trajectory-20261130/inputs/manifest.json")["models"][MID]["archive"]
    original = Path(archive_dir) / "checkpoints" / path.name
    assert digest(original) == records(EQUAL / "results.json")[MID]["checkpoint_sha256"]
    a, b = [torch.load(p, map_location="cpu", weights_only=False) for p in (path, original)]
    counts = {}
    for group in ("model", "runtime_buffers"):
        assert a[group].keys() == b[group].keys()
        for key, v in a[group].items():
            w = b[group][key]
            assert v.dtype == w.dtype and v.shape == w.shape
            assert v.numpy().tobytes() == w.numpy().tobytes(), key
        counts[group] = len(a[group])
    return dict(archive=str(original), archive_sha256=digest(original),
                retrain_sha256=digest(path), bitwise_equal_tensor_counts=counts)


def collect():
    listed = inventory()
    refs = records(EQUAL / "results.json")
    binding, = [r for r in read(ASSETS / "manifest.json")["rows"]
                if r["dataset"] == DATASET and r["split"] == CONFIG["split"]]
    assert digest(BANK) == binding["sha256"]
    with np.load(BANK, allow_pickle=False) as z:
        targets = np.stack([z[f"target_{i}"] for i in range(CONFIG["banks"])])
        directions = z["directions"]
    assert targets.shape == (8, 4096, 2) and directions.shape == (256, 2)

    rows, sources, configurations, endpoints = [], {}, {}, {}
    scoring_path = str((HERE / "score.py").relative_to(ROOT))
    archived_sources = {}
    for (model, step), (path, fingerprint) in listed.items():
        folder = cell(model, step)
        rec = read(folder / "score.json")
        assert (rec["model"], rec["step"], rec["checkpoint"]) == (model, step, str(path))
        assert rec["checkpoint_sha256"] == fingerprint and rec["asset_sha256"] == digest(BANK)
        cfg = path.parents[1] / "config.json"
        assert rec["config_sha256"] == digest(cfg) and rec["manifest_sha256"] == digest(MANIFEST)
        configurations[model] = read(cfg)
        samples = folder / "generated.npy"
        assert digest(samples) == rec["samples_sha256"]
        x = np.load(samples, allow_pickle=False)
        assert x.shape == targets.shape and x.dtype == np.float32 and np.isfinite(x).all()
        bank = np.asarray(rec["bank_sw2"])
        assert bank.shape == (8,) and np.isfinite(bank).all() and (bank >= 0).all()
        independent = numpy_sw2(x, targets, directions)
        delta = abs(independent - rec["pooled_sw2"])
        assert delta <= TOL, (model, step, delta)
        bank_errors = []
        for i in range(CONFIG["banks"]):
            bank_diff = abs(numpy_sw2(x[i], targets[i], directions) - bank[i])
            assert bank_diff <= TOL, (model, step, i, bank_diff)
            bank_errors.append(bank_diff)
        if step == STEPS[model][-1]:
            pub = refs[model]
            dif = abs(rec["pooled_sw2"] - pub["pooled_sw2"])
            bank_diff = float(np.max(np.abs(bank - pub["bank_sw2"])))
            assert dif <= TOL and bank_diff <= TOL, (model, dif, bank_diff)
            endpoints[model] = dict(step=step, published_pooled_sw2=pub["pooled_sw2"],
                                    pooled_absolute_error=dif, max_bank_absolute_error=bank_diff)
        for name, value in rec["source_sha256"].items():
            if name == scoring_path and value != digest(ROOT / name):
                archived = OUT / "sources" / (value + ".py")
                assert digest(archived) == value, archived
                archived_sources[value] = str(archived)
            else:
                assert digest(ROOT / name) == value, name
                sources[name] = value
        row = {k: v for k, v in rec.items() if k != "source_sha256"}
        rows.append(dict(row, scoring_script_sha256=rec["source_sha256"][scoring_path],
                         numpy_pooled_sw2=independent, numpy_pooled_absolute_error=delta,
                         numpy_max_bank_absolute_error=max(bank_errors),
                         receipt=str(folder / "score.json"), receipt_sha256=digest(folder / "score.json")))
    historical = verify_midpoint_tensors(listed[MID, STEPS[MID][-1]][0])
    for path in (HERE / "score.py", Path(__file__).resolve(), DOC / "protocol.md",
                 SHARING, EQUAL / "budget.json", EQUAL / "results.json"):
        sources[str(path.relative_to(ROOT))] = digest(path)
    assert len(rows) == 12 and len(endpoints) == 3
    assets = dict(path=str(BANK), sha256=digest(BANK), manifest=str(ASSETS / "manifest.json"),
                  manifest_sha256=digest(ASSETS / "manifest.json"), arrays_sha256=binding["arrays"])
    result = dict(configuration=CONFIG, registered_steps={k: list(v) for k, v in STEPS.items()},
                  archived_training_configurations=configurations, source_sha256=sources,
                  archived_scoring_sources=archived_sources, assets=assets, midpoint_provenance=historical,
                  reproduction=endpoints, tolerance=TOL, rows=rows)
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["model", "step", "pooled_sw2", *(f"bank_{i}_sw2" for i in range(8)), "checkpoint_sha256"])
    for row in rows:
        writer.writerow([row["model"], row["step"], row["pooled_sw2"], *row["bank_sw2"], row["checkpoint_sha256"]])
    return result, out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="create the two curated result files once")
    args = parser.parse_args()
    result, table = collect()
    j, c = DOC / "results.json", DOC / "results.csv"
    if args.write:
        if j.exists() or c.exists():
            sys.exit("A results file exists; use the read-only check instead.")
        write_new(j, result)
        with c.open("x", newline="") as f:
            f.write(table)
    assert read(j) == result and c.read_bytes() == table.encode()
    for name, ep in result["reproduction"].items():
        print(f"{name} {ep['step']}: published={ep['published_pooled_sw2']!r} "
              f"pooled_error={ep['pooled_absolute_error']:.3g} bank_max_error={ep['max_bank_absolute_error']:.3g}")
    rows = result["rows"]
    print("20k midpoint byte-identical inference tensors:", result["midpoint_provenance"]["bitwise_equal_tensor_counts"])
    print(f"NumPy: {len(rows)} pooled and {len(rows)*8} bank scores verified; "
          f"largest pooled difference={max(r['numpy_pooled_absolute_error'] for r in rows):.3g}")
    print("PASS: 12 rows, three endpoints, CSV and JSON verified")
