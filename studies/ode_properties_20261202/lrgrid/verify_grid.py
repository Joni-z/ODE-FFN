"""Recompute each SW2, median, fold count and factor choice from immutable arrays."""
import csv
from functools import lru_cache
import math
from pathlib import Path
from grid import (CELLS, DATASETS, DIMS, DOC, FACTORS, RAW, STEPS, STREAMS, assets, base,
                  folder, model_for, np, read, reuse, s1, tag, torch, verify_reuse, write)
from collect_grid import markdown


@lru_cache(maxsize=2)
def reference(task, split):
    _, target, directions, binding = assets(task, split)
    dirs = directions.astype(float)
    target = target.reshape(-1, DIMS[task]).astype(float)
    return dirs, np.sort(dirs @ target.T, axis=1), binding


def independent_sw2(samples, directions, sorted_target):
    # Compute the marginal transport in blocks using NumPy, independent of torch.sort.
    x = samples.reshape(-1, samples.shape[-1]).astype(float)
    ss = 0.
    for i in range(0, 256, 16):
        d = np.sort(directions[i:i+16] @ x.T, axis=1) - sorted_target[i:i+16]
        ss += np.square(d).sum()
    return float(np.sqrt(ss / (256 * len(x))))


def check_folds(cell, arrays, state):
    signs, ops, hidden = arrays["signs"], arrays["operators"], arrays["hidden_inputs"]
    assert signs.shape == (6, 1024) and hidden.shape == (6, 1024, 64)
    assert np.isfinite(hidden).all()
    for flow, (p, bank) in enumerate(zip(ops.astype(float), hidden.astype(float))):
        layer = ("ode1", "ode2") if cell == "euler1" else ("first", "second")
        weight = f"blocks.{flow//2}.ffn.{layer[flow%2]}.proj.weight"
        np.testing.assert_array_equal(p, state[weight].numpy())
        if cell == "linear":
            expected = np.full(1024, np.linalg.slogdet(np.eye(64) + p).sign)
        else:
            derivative = (1. + 1.2 * bank**2)**(-1.5)
            # Evaluate Sylvester's det(I + D P) form in batches as a separate implementation.
            expected = np.concatenate([np.linalg.slogdet(np.eye(64) + d[:, :, None] * p).sign
                                       for d in np.split(derivative, 32)])
        np.testing.assert_array_equal(expected, signs[flow])
    return (signs < 0).sum(axis=1).tolist()


def check_init(task, cell, factor, path, count):
    cfg = read(path / "config.json")
    recipe = read(s1.run_folder(task, "euler1") / "config.json")
    for k in ("datasets", "data_root", "steps", "batch_size", "weight_decay", "grad_clip", "seeds",
              "training_targets", "sampling_split", "model_options", "milestone_steps", "sample_interval",
              "eval_interval", "checkpoint_interval", "sample_count", "sliced_directions", "heun_steps"):
        assert cfg[k] == recipe[k]
    assert cfg["learning_rate"] == cfg["cell"]["projection_lr"] == factor * 3e-4
    z = torch.load(s1.checkpoint(path, 0), map_location="cpu", weights_only=False)
    torch.manual_seed(0)
    initial = model_for(DIMS[task], cell)
    assert initial.parameter_count() == count and z["step"] == 0
    assert z["model"].keys() == initial.state_dict().keys()
    assert all(torch.equal(z["model"][k], v) for k, v in initial.state_dict().items())
    assert all(torch.equal(z["runtime_buffers"][k], v) for k, v in initial.named_buffers())
    assert torch.equal(z["data_rng"], torch.Generator().manual_seed(100000).get_state())


def verify():
    base.verify_sources()
    table = read(DOC / "lrgrid.json")
    with (DOC / "lrgrid.csv").open() as f:
        csvrows = list(csv.DictReader(f))
    assert len(table["rows"]) == len(csvrows) == 70
    assert table["streams"] == STREAMS and table["updates"] == list(STEPS)
    assert [table[k] for k in ("outer_heun_steps", "banks", "samples_per_bank", "directions", "seed", "weights")
            ] == [128, 8, 4096, 256, 0, "live"]
    refs = {(r["task"], r["cell"], r["factor"], r["step"]): r for r in table["checkpoints"]}
    assert len(refs) == len(table["checkpoints"])
    checked, selected, scores, folds, reused_banks = {}, {}, 0, 0, 0
    max_error = 0.
    for r, csvrow in zip(table["rows"], csvrows, strict=True):
        t, c, f = r["task"], r["cell"], r["factor"]
        assert (t, c, f) not in checked and csvrow.keys() == r.keys()
        for k, value in r.items():
            assert csvrow[k] == ("" if value is None else str(value))
        assert r["lr"] == 3e-4 * f
        path = folder(t, c, f)
        training = read(RAW / "logs" / t / (tag(c, f) + ".json"))
        assert training["training_path"] == str(path) and training["parameters"] == r["parameters"]
        assert training["status"] == r["status"] and training["threads"] == 1
        check_init(t, c, f, path, r["parameters"])
        checked[t, c, f] = {}
        if r["status"] == "failed":
            assert training["reason"] == r["reason"] and not (path / "COMPLETE").exists()
            assert all(r[f"{s}_median"] is None for s in STREAMS)
            assert not r["chosen"]
            continue
        assert (path / "COMPLETE").read_text().strip() == "20000"
        if reuse(c, f):
            assert r["status"] == "reused"
            verify_reuse(t, c)
        else:
            assert r["status"] == "trained"
        total_folds = 0
        for step in STEPS:
            result = refs.pop((t, c, f, step))
            ck = s1.checkpoint(path, step)
            assert base.digest(ck) == result["checkpoint_sha256"]
            state = torch.load(ck, weights_only=False, map_location="cpu")
            assert state["step"] == state["optimizer"]["count"] == step
            assert state["config_sha256"] == base.digest(path / "config.json")
            assert state["dataset_manifest_sha256"] == base.digest(Path(read(path / "config.json")["data_root"]) / "manifest.json")
            assert state["identity"] == dict(seed=0, dataset=DATASETS[t], model=path.parent.name)
            for opt in ("projections", "aux"):
                assert all(g["lr"] == f*3e-4 and g["weight_decay"] == 0.
                           for g in state["optimizer"][opt]["param_groups"])
            for s in STREAMS:
                info = result["streams"][s]
                dirs, target, binding = reference(t, s)
                file = RAW / info["arrays"]
                assert info["bank_sha256"] == binding and base.digest(file) == info["arrays_sha256"]
                with np.load(file, allow_pickle=False) as z:
                    samples = z["samples"]
                    assert samples.shape == (8, 4096, DIMS[t]) and np.isfinite(samples).all()
                    score = independent_sw2(samples, dirs, target)
                    if s == "confirmation" and c in ("linear", "euler1"):
                        by_flow = check_folds(c, z, state["model"])
                        assert info["folds_by_flow"] == by_flow
                        total_folds += sum(by_flow)
                        folds += 6 * 1024
                    if s == "confirmation" and reuse(c, f):
                        old = s1.RAW / "evaluation" / t / c / str(step) / str(s1.CELLS[c]) / "arrays.npz"
                        with np.load(old, allow_pickle=False) as orig:
                            np.testing.assert_array_equal(samples, orig["samples"])
                        reused_banks += 8
                assert score >= 0 and abs(score - info["pooled_sw2"]) < 1e-12
                assert info["pooled_sw2"] == r[f"{s}_{step}"]
                max_error = max(max_error, abs(score - info["pooled_sw2"]))
                checked[t, c, f].setdefault(s, []).append(score)
                scores += 1
        for s, values in checked[t, c, f].items():
            median = sorted(values)[1]
            assert abs(median - r[f"{s}_median"]) < 1e-12
            checked[t, c, f][s] = median
        if c in ("euler1", "linear"):
            assert r["folded_states"] == total_folds and r["tested_states"] == 18432
        else:
            assert r["folded_states"] is r["tested_states"] is None
    assert not refs
    for t in DATASETS:
        for c in CELLS:
            valid = {f: checked[t, c, f]["selection"] for f in FACTORS if checked[t, c, f]}
            factor, = [f for f, v in valid.items() if v == min(valid.values())]
            winner, = [r for r in table["rows"] if r["task"] == t and r["cell"] == c and r["chosen"]]
            assert winner["factor"] == factor
            selected[t, c] = factor
    for record in table["comparisons"]:
        t = record["task"]
        for label, cells in (("O", ("euler1", "midpoint4")), ("C", ("plain", "linear", "swiglu64")),
                             ("SN1", ("S-N1",)), ("SR1", ("S-R1",))):
            candidates = []
            for c in cells:
                f = 1 if record["rates"] == "base" else selected[t, c]
                if checked[t, c, f]:
                    candidates.append((checked[t, c, f]["confirmation"], c, f))
            if not candidates:
                assert record[label] is None
                continue
            score, cell, factor = min(candidates)
            assert (record[label]["cell"], record[label]["factor"]) == (cell, factor)
            assert math.isclose(record[label]["confirmation"], score, abs_tol=1e-12, rel_tol=0)
    assert len(table["comparisons"]) == 4
    assert (DOC / "lrgrid-execution.md").read_text() == markdown(table["rows"], table["comparisons"])
    return dict(passed=True, cells=len(checked), scores=scores, medians=scores//3, choices=len(selected),
                max_sw2_difference=max_error, fold_signs=folds, bitwise_s1_banks=reused_banks)


if __name__ == "__main__":
    output = verify()
    path = RAW / "verification.json"
    if path.exists():
        assert read(path) == output
    else:
        write(path, output)
    print(output)
