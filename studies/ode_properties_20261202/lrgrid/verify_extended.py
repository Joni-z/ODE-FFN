"""Independently recompute all eight factors from the original two raw archives."""
import csv
from pathlib import Path

from run_extended import ALL_FACTORS, NEW_FACTORS, RAW, S2_RAW, s2_bindings
from collect_extended import markdown
from grid import CELLS, DATASETS, DIMS, DOC, STEPS, STREAMS, base, folder, np, read, s1, tag, torch, write
from verify_grid import check_folds, check_init, independent_sw2, reference


def replay_checkpoint(ck, run, raw):
    t, c, f, step = (ck[k] for k in ("task", "cell", "factor", "step"))
    assert ck == dict(read(raw / "evaluation" / t / tag(c, f) / str(step) / "result.json"),
                      source_round=ck["source_round"])
    file = s1.checkpoint(run, step)
    assert base.digest(file) == ck["checkpoint_sha256"]
    state = torch.load(file, map_location="cpu", weights_only=False)
    assert state["step"] == state["optimizer"]["count"] == step
    assert state["config_sha256"] == base.digest(run / "config.json")
    assert state["dataset_manifest_sha256"] == base.digest(Path(read(run / "config.json")["data_root"]) / "manifest.json")
    assert state["identity"] == dict(seed=0, dataset=DATASETS[t], model=run.parent.name)
    for group in ("projections", "aux"):
        assert all(g["lr"] == f*3e-4 and g["weight_decay"] == 0
                   for g in state["optimizer"][group]["param_groups"])
    scores, folds, tested, error = {}, 0, 0, 0.
    for split in STREAMS:
        info = ck["streams"][split]
        asset = raw / "evaluation" / t / tag(c, f) / str(step) / (split + ".npz")
        assert (raw / info["arrays"]) == asset and base.digest(asset) == info["arrays_sha256"]
        dirs, target, bank_sha = reference(t, split)
        assert bank_sha == info["bank_sha256"]
        with np.load(asset, allow_pickle=False) as z:
            generated = z["samples"]
            assert generated.shape == (8, 4096, DIMS[t]) and np.isfinite(generated).all()
            scores[split] = independent_sw2(generated, dirs, target)
            if split == "confirmation" and c in ("euler1", "linear"):
                by_flow = check_folds(c, z, state["model"])
                assert by_flow == info["folds_by_flow"]
                folds, tested = sum(by_flow), z["signs"].size
        error = max(error, abs(scores[split] - info["pooled_sw2"]))
    assert error < 1e-12
    return scores, folds, tested, error


def verify():
    base.verify_sources()
    data = read(DOC / "lrgrid-extended.json")
    old = read(DOC / "lrgrid.json")
    assert all(data[k] == old[k] for k in ("seed", "weights", "updates", "outer_heun_steps", "banks",
                                           "samples_per_bank", "directions", "streams"))
    assert data["new_factors"] == list(NEW_FACTORS) and data["factors"] == list(ALL_FACTORS)
    assert data["s2_sha256"] == read(RAW / "probe.json")["original_tables"] == s2_bindings()
    assert data["raw_roots"] == {"S2": str(S2_RAW), "S2b": str(RAW)}
    old_rows = {(r["task"], r["cell"], r["factor"]): r for r in old["rows"]}
    keys = {(t, c, f) for t in DATASETS for c in CELLS for f in ALL_FACTORS}
    with (DOC / "lrgrid-extended.csv").open() as f:
        csvrows = list(csv.DictReader(f))
    ck = {(r["task"], r["cell"], r["factor"], r["step"]): r for r in data["checkpoints"]}
    assert len(ck) == len(data["checkpoints"]) and len(csvrows) == len(keys) == 112
    medians, winners, max_error, nfolds, nscored = {}, {}, 0., 0, 0
    for row, csvrow in zip(data["rows"], csvrows, strict=True):
        assert {k: "" if v is None else str(v) for k, v in row.items()} == csvrow
        t, c, f = key = row["task"], row["cell"], row["factor"]
        keys.remove(key)
        assert row["lr"] == f * 3e-4
        new = f in NEW_FACTORS
        raw = RAW if new else S2_RAW
        assert row["source_round"] == ("S2b" if new else "S2")
        path = folder(t, c, f)
        if new:
            path = raw / path.relative_to(S2_RAW)
        else:
            prior = old_rows.pop(key)
            assert all(row[k] == value for k, value in prior.items() if k != "chosen")
        receipt = read(raw / "logs" / t / (tag(c, f) + ".json"))
        assert receipt["training_path"] == str(path) and receipt["status"] == row["status"]
        assert receipt["device"] == "cpu" and receipt["seed"] == 0 and receipt["threads"] == 1
        assert receipt["parameters"] == row["parameters"]
        check_init(t, c, f, path, row["parameters"])
        if receipt["status"] == "failed":
            assert receipt["reason"] == row["reason"] and not row["chosen"] and not (path / "COMPLETE").exists()
            assert all(row[f"{s}_{k}"] is None for s in STREAMS for k in (*STEPS, "median"))
            continue
        assert (path / "COMPLETE").read_text().strip() == "20000"
        assert receipt["status"] == ("reused" if f == 1 and c in ("euler1", "midpoint4") else "trained")
        scores = {s: [] for s in STREAMS}
        count = tested = 0
        for step in STEPS:
            point = ck.pop((*key, step))
            assert point["source_round"] == row["source_round"]
            values, folds, trials, error = replay_checkpoint(point, path, raw)
            max_error = max(max_error, error)
            count += folds
            tested += trials
            for s in STREAMS:
                assert point["streams"][s]["pooled_sw2"] == row[f"{s}_{step}"]
                scores[s].append(values[s])
            nscored += len(values)
        medians[key] = {s: sorted(values)[1] for s, values in scores.items()}
        assert all(abs(row[f"{s}_median"] - medians[key][s]) < 1e-12 for s in STREAMS)
        if c in ("euler1", "linear"):
            assert row["folded_states"] == count and row["tested_states"] == tested == 18432
        else:
            assert row["folded_states"] is row["tested_states"] is None
        nfolds += tested
    assert not keys and not ck and not old_rows
    for t in DATASETS:
        for c in CELLS:
            valid = [(medians[t, c, f]["selection"], f) for f in ALL_FACTORS if (t, c, f) in medians]
            best = min(v[0] for v in valid)
            factor, = [f for score, f in valid if score == best]
            elected, = [r for r in data["rows"] if (r["task"], r["cell"]) == (t, c) and r["chosen"]]
            assert elected["factor"] == factor
            winners[t, c] = factor
    edges = [dict(task=t, cell=c) for (t, c), f in winners.items() if f == min(ALL_FACTORS)]
    assert edges == data["lowest_factor_choices"]
    assert {(r["task"], r["rates"]) for r in data["comparisons"]} == {(t, p) for t in DATASETS for p in ("base", "tuned")}
    assert len(data["comparisons"]) == 4
    for item in data["comparisons"]:
        t = item["task"]
        for label, group in (("O", ("euler1", "midpoint4")), ("C", ("plain", "linear", "swiglu64")),
                             ("SN1", ("S-N1",)), ("SR1", ("S-R1",))):
            values = []
            for c in group:
                f = winners[t, c] if item["rates"] == "tuned" else 1
                if (t, c, f) in medians:
                    values.append((medians[t, c, f]["confirmation"], c, f))
            if not values:
                assert item[label] is None
                continue
            score, c, f = min(values)
            assert (item[label]["cell"], item[label]["factor"]) == (c, f)
            assert abs(item[label]["confirmation"] - score) < 1e-12
    assert (DOC / "lrgrid-extended-execution.md").read_text() == markdown(data)
    return dict(passed=True, cells=len(csvrows), new_cells=len(NEW_FACTORS)*len(CELLS)*len(DATASETS),
                scores=nscored, medians=2*len(medians), choices=len(winners), fold_signs=nfolds,
                max_sw2_abs_difference=max_error, s2_checksums_equal=True)


if __name__ == "__main__":
    result = verify()
    receipt = RAW / "verification.json"
    if receipt.exists():
        assert read(receipt) == result
    else:
        write(receipt, result)
    print(result)
