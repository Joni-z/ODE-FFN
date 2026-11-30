"""Verify the published tables against completed files. Never train or sample a model."""
import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from collect import DOC, SHARED, figures
from prepare import GRID, HERE, OUT, REPO, RING, base, ev, independent_oracle, law_spec, read_json
from check_replicas import target_replicas
from check_targets import fm_batch, orbit_np
from stage0_reference import numpy_sw2
from train_cell import compare_checkpoint

MODES = ("original", "projected")
HISTORY = REPO / "docs/research-assessments/2026-11-16-ode-mechanism/sharing-symmetry/comparison.json"


def check_queue(report):
    journal = OUT / "queue/events.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    launch, terminal = (read_json(OUT / "queue" / name) for name in ("launch.json", "terminal.json"))
    assert launch == report["launch"] and terminal == report["terminal"]
    assert events[-1]["kind"] == "collection" and events[-1]["code"] == 0
    starts = [e for e in events if e["kind"] == "start"]
    exits = [e for e in events if e["kind"] == "exit"]
    keys = set(launch["jobs"])
    assert len(keys) == len(starts) == len(exits) == 418
    assert keys == {e["key"] for e in starts} == {e["key"] for e in exits} == set(terminal["completed"])
    assert not terminal["failed"] and not terminal["not_started"]
    pids = {e["key"]: e["pid"] for e in starts}
    assert all(pids[e["key"]] == e["pid"] and e["code"] == 0 and e["success"]
               and Path(e["receipt"]).is_file() for e in exits)
    assert max(len(e["workers"]) for e in events if e["kind"] == "resources") == 3
    for name, digest in launch["source_sha256"].items():
        assert base.digest(HERE / name) == digest, name
    assert base.digest(HERE / "grid.json") == launch["grid_sha256"] and GRID == report["grid"] == launch["grid"]
    for name, digest in report["source_sha256"].items():
        assert base.digest(REPO / name) == digest, name
    assert base.digest(OUT / "inputs/manifest.json") == launch["inputs_sha256"]
    return dict(starts=len(starts), exits=len(exits), max_workers=3, collection_exit=0,
                dispatch_seconds=events[-1]["elapsed"], events_sha256=base.digest(journal))


def check_inputs(report):
    raw = read_json(OUT / "inputs/manifest.json")
    checked = report["inputs"]
    assert {k:v for k,v in checked.items() if k != "laws"} == {k:v for k,v in raw.items() if k != "laws"}
    shared = Path(raw["shared_banks"])
    assert base.digest(shared) == raw["shared_banks_sha256"]
    with np.load(shared, allow_pickle=False) as z:
        arrays = {k:z[k] for k in z.files}
    assert {k:ev.array_hash(v) for k,v in arrays.items()} == raw["shared_arrays"]
    ring_spec = raw["laws"]["Ring8"]["distribution"]
    group = arrays["group"]
    errors = {}
    for label in GRID["laws"]:
        bound = checked["laws"][label]
        assert {k:v for k,v in bound.items() if k != "split_files"} == raw["laws"][label]
        assert bound["distribution"] == law_spec(label, ring_spec)
        folder = Path(bound["data_root"])
        assert base.digest(folder / "manifest.json") == bound["manifest_sha256"]
        manifest = read_json(folder / "manifest.json")
        split_files = {k:v for k,v in manifest["files"].items() if k.startswith(bound["dataset"] + "/")}
        assert split_files == bound["split_files"]
        for name, record in split_files.items():
            assert base.digest(folder / name) == record["sha256"], name
        law = base.train.load_distribution(bound["distribution"])
        assert base.digest(bound["assets"]) == bound["sha256"]
        with np.load(bound["assets"], allow_pickle=False) as z:
            assert {k:ev.array_hash(z[k]) for k in z.files} == bound["arrays"]
            rng = np.random.default_rng(2026113200)
            x, t, _ = fm_batch(law.sample(rng, 4096), rng)
            assert np.array_equal(z["field_x"], orbit_np(x, group))
            assert np.array_equal(z["field_t"], np.tile(t.astype(float), (8, 1)))
            u = law.velocity(z["field_x"], z["field_t"])
            assert np.array_equal(u, z["field_oracle"])
            errors[label] = float(np.max(np.abs(independent_oracle(law, z["field_x"], z["field_t"]) - u)))
            assert errors[label] == bound["oracle_max_abs"] and errors[label] < 1e-9
            if label == "Ring8":
                c8 = float(np.max(np.abs(u - orbit_np(arrays["field_oracle"], group))))
                assert c8 < 1e-9
            for b in range(4):
                rng = np.random.default_rng(2026112200 + b)
                assert np.array_equal(rng.standard_normal((4096, 2)).astype(np.float32), arrays[f"source_{b}"])
                samples, ids = target_replicas(law, group, rng.random(4096), rng.standard_normal((4096, 2)))
                target = z[f"target_{b}"]
                assert ev.array_hash(samples) == ev.array_hash(target)
                if label == "Ring8":
                    assert ev.array_hash(target) == raw["shared_arrays"][f"orbit_target_{b}"]
                nearest = ((target[:, None] - law.means)**2).sum(axis=2).argmin(axis=1)
                assert bound["target_counts"][b] == dict(component=np.bincount(ids, minlength=8).tolist(),
                                                          nearest=np.bincount(nearest, minlength=8).tolist())
        print("oracle", label, errors[label])
    return dict(oracle_max_abs=errors, ring8_c8_max_abs=c8), arrays


def check_training(report):
    extras, historical = {}, {}
    for label in GRID["laws"]:
        law = report["inputs"]["laws"][label]
        for model in GRID["models"]:
            key = f"{label}/{model}"
            root = OUT / "training" / key
            cell = report["training"][key]
            complete, cfg = read_json(root / "complete.json"), read_json(root / "config.json")
            assert complete == cell["training"] and cfg == cell["config"]
            assert (complete["law"], complete["model"], complete["device"]) == (label, model, "cpu")
            assert base.digest(root / "config.json") == complete["config_sha256"]
            source = report["inputs"]["models"][model]
            expected = dict(source["config"], data_root=law["data_root"], datasets=[law["dataset"]], checkpoint_interval=1000)
            assert cfg == expected and cfg["seeds"] == [0] and cfg["steps"] == 20000 and cfg["batch_size"] == 512
            assert base.digest(Path(source["archive"]) / "config.json") == source["config_sha256"]
            assert set(map(int, complete["checkpoints"])) == set(range(0, 20001, 1000))
            for step, ck in complete["checkpoints"].items():
                path = Path(ck["path"])
                assert path.is_relative_to(root) and path.name == f"step_{int(step):07}.pt"
                assert base.digest(path) == ck["sha256"], path
                state = torch.load(path, map_location="cpu", weights_only=False)
                assert state["step"] == int(step) and state["config_sha256"] == complete["config_sha256"]
                assert state["dataset_manifest_sha256"] == complete["manifest_sha256"] == law["manifest_sha256"]
                assert state["identity"] == dict(seed=0, dataset=law["dataset"], model=cfg["models"][0])
                assert {"model","optimizer","data_rng","torch_rng","cuda_rng","numpy_rng","python_rng"} <= state.keys()
            endpoint = Path(complete["checkpoints"]["20000"]["path"])
            extra = endpoint.with_name("step_0002500.pt")
            extras[key] = dict(file=str(extra), sha256=base.digest(extra))
            assert {p.name for p in endpoint.parent.glob("step_*.pt")} == {Path(c["path"]).name for c in complete["checkpoints"].values()} | {extra.name}
            if label == "Ring8":
                ref = Path(source["archive"]) / "checkpoints" / endpoint.name
                check = compare_checkpoint(endpoint, ref)
                assert check == cell["historical_checkpoint"] == read_json(root / "archive-checks/step_0020000.json")
                assert check["archive_sha256"] == source["checkpoint_sha256"] and check["max_parameter_diff"] == 0 and not check["mismatches"]
                historical[model] = check["max_parameter_diff"]
    return extras, historical


def csv_measurements(receipt, shared):
    """Build the expected row from receipts without using the publishing code."""
    row = {k: receipt[k] for k in ("law", "model", "step", "checkpoint_sha256")}
    field = receipt["field"]
    field_names = ("total_mse", "preserved_error", "breaking_error",
                   "model_asymmetry", "target_asymmetry", "identity_relative")
    row.update({k: field[k] for k in field_names})
    for i, interval in enumerate(field["time_bins"], start=1):
        for k in ("start", "end", "count", *field_names):
            row[f"time_{i}_{k}"] = interval[k]

    comparator = receipt["model"] != SHARED
    if comparator:
        row["asymmetry_minus_shared"] = field["model_asymmetry"] - shared["field"]["model_asymmetry"]
    for mode, stats in receipt["sampling"].items():
        reference = shared["sampling"][mode]
        row[f"{mode}_pooled_sw2"] = stats["pooled_sw2"]
        mass_keys = ("mass_l1", "sector_l1") if receipt["law"] == "Ring8" else ("mass_l1",)
        for k in mass_keys:
            row[f"{mode}_{k}"] = stats[k]
        gaps = []
        for bank, shared_bank in zip(stats["banks"], reference["banks"], strict=True):
            prefix = f"{mode}_bank{bank['bank']}"
            assert bank["bank"] == shared_bank["bank"]
            for k in ("sw2", *mass_keys):
                row[f"{prefix}_{k}"] = bank[k]
            if comparator:
                gap = bank["sw2"] - shared_bank["sw2"]
                gaps.append(gap)
                row[f"{prefix}_sw2_minus_shared"] = gap
        if comparator:
            row[f"{mode}_pooled_sw2_minus_shared"] = stats["pooled_sw2"] - reference["pooled_sw2"]
            row[f"{mode}_banks_above_shared"] = sum(gap > 0 for gap in gaps)
    if receipt["sampling"]:
        penalty = receipt["sampling"]["projected"]["pooled_sw2"] - receipt["sampling"]["original"]["pooled_sw2"]
        assert penalty == receipt["projection_penalty"]
        row["projection_penalty"] = penalty
    return row


def verify_receipts(report):
    receipts = {}
    residuals = {"whole_bank": [], "time_bin": []}
    scheduled = {(law, m, n) for law in GRID["laws"] for m in GRID["models"] for n in range(1000, 20001, 1000)}
    archived = {(r["law"],r["model"],r["step"]):r for r in report["checkpoint_evaluations"]}
    assert len(report["checkpoint_evaluations"]) == 400 and set(archived) == scheduled
    assert set((OUT / "evaluation").rglob("result.json")) == {
        OUT/"evaluation"/law/m/f"{n:05}"/"result.json" for law,m,n in scheduled}
    for key, embedded in archived.items():
        law, model, n = key
        path = OUT / "evaluation" / law / model / f"{n:05}" / "result.json"
        r = read_json(path)
        assert r == embedded, path
        ck = report["training"][law+"/"+model]["training"]["checkpoints"][str(n)]
        assert (r["checkpoint"], r["checkpoint_sha256"]) == (ck["path"], ck["sha256"])
        assert set(r["sampling"]) == (set(MODES) if n % 2000 == 0 else set()), key
        field = r["field"]
        bins = field["time_bins"]
        assert [(b["start"], b["end"]) for b in bins] == [(j/5, (j+1)/5) for j in range(5)]
        assert sum(b["count"] for b in bins) == 4096 and all(b["count"] > 0 for b in bins)
        for i, p in enumerate([field, *bins]):
            rel = abs(p["total_mse"]-p["preserved_error"]-p["breaking_error"]) / p["total_mse"]
            assert rel == p["identity_relative"] and rel < 1e-10
            residuals["time_bin" if i else "whole_bank"].append((rel, law, model, n, i))
        weights = np.asarray(report["inputs"]["laws"][law]["mode_weights"])
        for mode, stats in r["sampling"].items():
            assert [b["bank"] for b in stats["banks"]] == list(range(4))
            for b in stats["banks"]:
                sample = path.parent/f"{mode}-bank{b['bank']}.npy"
                assert str(sample) == b["file"] and base.digest(sample) == b["sha256"], sample
            bank_counts = np.array([b["nearest_counts"] for b in stats["banks"]])
            assert np.array_equal(bank_counts.sum(axis=0), stats["nearest_counts"])
            for stats_part, size in [(stats, 131072), *((b,32768) for b in stats["banks"])]:
                counts = np.asarray(stats_part["nearest_counts"])
                assert sum(counts) == size and stats_part["mass_l1"] == float(abs(counts / size - weights).sum())
                assert ("sector_l1" in stats_part) == (law == "Ring8")
        receipts[key] = r
    rows = [csv_measurements(r, receipts[law, SHARED, step])
            for (law, _, step), r in receipts.items()]
    with (DOC/"results.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(rows) == 400
    assert set(csv_rows[0]) == set().union(*(row.keys() for row in rows))
    for row, txt in zip(rows, csv_rows, strict=True):
        assert {k:str(v) for k,v in row.items()} == {k:v for k,v in txt.items() if v != ""}, (row["law"],row["model"],row["step"])
    assert base.digest(DOC/"results.csv") == report["results_csv_sha256"]
    return rows, receipts, {k:max(v) for k,v in residuals.items()}


def compare_endpoints(report, receipts):
    previous = {r["family"]:r for r in read_json(HISTORY)["rows"] if r["dataset"] == RING}
    stage0 = read_json(OUT/"stage0-reference/reference.json")
    assert stage0 == report["frozen_reference"]["stage0_reference"]
    rows = {}
    for model in GRID["models"]:
        r = receipts["Ring8",model,20000]
        row = {}
        for mode in MODES:
            measured = r["sampling"][mode]["pooled_sw2"]
            k = f"{mode}_pooled_sw2"
            reference = previous[model][k] if model in previous else stage0["pooled"][mode]["sw2"]
            assert r["historical_comparison"][k] == dict(archived=reference, measured=measured, difference=measured-reference)
            assert abs(measured-reference) <= 1e-12
            row[mode] = dict(measured=measured, archived=reference, delta=measured-reference)
        if model in previous:
            for key, item in r["historical_comparison"].items():
                assert item["archived"] == previous[model][key] and abs(item["difference"]) <= 1e-12
        rows[model] = row
        print("Ring8 20k",model,row)
    return rows


def check_pools(report, receipts, shared):
    checks = []
    for label in GRID["laws"]:
        assets = report["inputs"]["laws"][label]["assets"]
        with np.load(assets, allow_pickle=False) as z:
            target = np.concatenate([shared[f"orbit_target_{i}"] if label == "Ring8" else z[f"target_{i}"] for i in range(4)])
        cases = [(m,20000) for m in GRID["models"]] if label == "Ring8" else [(SHARED,10000)]
        for model,n in cases:
            for mode in MODES:
                stats = receipts[label,model,n]["sampling"][mode]
                draws = np.concatenate([np.load(b["file"], allow_pickle=False) for b in stats["banks"]])
                assert draws.shape == target.shape == (131072,2) and shared["directions"].shape == (256,2)
                result = numpy_sw2(draws, target, shared["directions"])
                error = abs(result-stats["pooled_sw2"])
                assert error <= 1e-12, (label, model, n, mode, error)
                checks.append(dict(law=label,model=model,step=n,mode=mode,numpy_sw2=result,
                                   recorded_sw2=stats["pooled_sw2"],abs_error=error))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Add the audit to the worktree results.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base.verify_sources()
    path = DOC / "results.json"
    report = read_json(path)
    queue = check_queue(report)
    print("queue", queue, flush=True)
    inputs, banks = check_inputs(report)
    extras, parameters = check_training(report)
    rows, receipts, maximum = verify_receipts(report)
    print("400 matching field rows; original/projected pools", Counter(m for r in receipts.values() for m in r["sampling"]))
    print("maximum residuals (error, law, model, step, bin; 0 = whole bank)", maximum, flush=True)
    historical = compare_endpoints(report, receipts)
    pools = check_pools(report, receipts, banks)
    print("independent NumPy pools", len(pools), "maximum error", max(p["abs_error"] for p in pools), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = str(Path(tmp)/"cache")
        rendered = Path(tmp)/"figures"
        figures(rows, rendered)
        assert {p.name:base.digest(p) for p in rendered.iterdir()} == report["figures"]
        assert {p.name:base.digest(p) for p in (DOC/"figures").iterdir()} == report["figures"]
    audit = dict(verifier_sha256=base.digest(Path(__file__)), queue=queue, inputs=inputs,
                 gaps=[], initial_checkpoints=20, scheduled_checkpoints=400, legacy_2500_checkpoints=extras,
                 parameter_max_abs=parameters, largest_relative_residual=maximum,
                 ring8_endpoints=historical, independent_numpy_pools=pools)
    # Round-trip tuples as JSON lists for the repeatable read-only check.
    audit = json.loads(json.dumps(audit, allow_nan=False))
    if args.record and report.get("acceptance_audit") != audit:
        report["acceptance_audit"] = audit
        temp = path.with_suffix(".audit.tmp")
        with temp.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        temp.replace(path)
    elif "acceptance_audit" in report:
        assert report["acceptance_audit"] == audit
    print("PASS 20 runs; 400 rows; 1,600 scored bank files; 3 figures redrawn identically; gaps: 0")


if __name__ == "__main__":
    main()
