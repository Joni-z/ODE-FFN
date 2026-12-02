"""Recompute all 93 table means from the raw trajectories and recheck their identities."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from trajectory import (CASES, DOC, FD_ATOL, FD_EPS, FD_RTOL, FD_SAMPLES, FD_STATES,
                        HEUN, HISTORY, INPUTS, LABELS, METRICS, N, base, fields, inventory,
                        source_bank, worker_setup)


def verify_fd(case, checkpoint, z):
    """Differentiate the native field numerically at the saved states of the FD probe."""
    native, _ = fields(case, checkpoint)
    eye = torch.eye(2, dtype=torch.float64)
    states = torch.from_numpy(z["state"][:FD_SAMPLES])
    saved = z["jacobian"][:FD_SAMPLES]
    errors = {}
    with torch.no_grad():
        for i in FD_STATES:
            x = states[:, i].contiguous()
            t = x.new_full((len(x), 1), i / HEUN)
            columns = [(native(x + FD_EPS * e, t) - native(x - FD_EPS * e, t)) / (2 * FD_EPS)
                       for e in eye]
            difference = torch.stack(columns, dim=2).numpy()
            np.testing.assert_allclose(saved[:, i], difference, atol=FD_ATOL, rtol=FD_RTOL)
            errors[str(i)] = float(np.abs(saved[:, i] - difference).max())
    return errors


def geometry(states, velocities, jacobians):
    distance = np.linalg.norm(states[:, -1] - states[:, 0], axis=1)
    length = np.linalg.norm(np.diff(states, axis=1), axis=2).sum(axis=1)
    # In 2D atan2(|det|, dot) gives the unsigned angle and remains accurate near collinearity.
    a, b = velocities[:, :-1], velocities[:, 1:]
    det = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    dot = np.einsum("nki,nki->nk", a, b)
    angle = np.arctan2(np.abs(det), dot)
    square = np.einsum("nkij,nkij->nk", jacobians, jacobians)
    return dict(straightness=distance / length, turning_radians=angle.mean(axis=1),
                jacobian_frobenius_rms=np.sqrt(square.mean(axis=1)))


def main():
    result = json.loads((DOC / "results.json").read_text())
    table = DOC / "results.csv"
    assert base.digest(table) == result["results_csv_sha256"]
    assert base.digest(INPUTS) == result["inputs_sha256"]
    assert base.digest(HISTORY / "results.json") == result["checkpoint_records_sha256"]
    root = Path(result["raw_directory"])
    probe = root / "probe.json"
    assert base.digest(probe) == result["probe_sha256"]
    assert json.loads(probe.read_text()) == result["probe"]
    assert result["probe"]["within_budget"] and result["probe"]["projected_total_seconds"] <= 7200
    assert result["end_unix"] - result["probe"]["start_unix"] < 7200
    checkpoints = inventory()
    source, binding = source_bank()
    assert result["source"] == result["probe"]["source"] == binding
    with table.open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["model", "step", "samples", *METRICS]
        rows = list(reader)
    expected_shapes = dict(state=(N, HEUN+1, 2), predictor=(N, HEUN, 2), jacobian=(N, HEUN, 2, 2),
                           native_endpoint=(N, 2), **{key: (N,) for key in METRICS})
    max_sample_diff = dict.fromkeys(METRICS, 0.)
    max_mean_diff = dict.fromkeys(METRICS, 0.)
    fd_errors = {}
    for case, csv_row, r in zip(CASES, rows, result["rows"], strict=True):
        label, step = case
        assert (r["model"], r["step"]) == (csv_row["model"], int(csv_row["step"]) if csv_row["step"] else None) == case
        assert r["checkpoint"] == checkpoints.get(case) and r["family"] == LABELS.get(label)
        assert int(csv_row["samples"]) == N
        assert r["endpoints_equal"] and r["endpoint_max_abs"] == 0
        assert r["differentiable_velocity_max_abs"] <= 2e-12
        file = root / r["file"]
        assert base.digest(file) == r["sha256"], file
        with np.load(file, allow_pickle=False) as data:
            assert set(data.files) == set(expected_shapes)
            z = {k: data[k] for k in data.files}
        for key, shape in expected_shapes.items():
            assert z[key].shape == shape and z[key].dtype == np.float64 and np.isfinite(z[key]).all(), (file, key)
        np.testing.assert_array_equal(z["state"][:, 0], source.numpy())
        np.testing.assert_array_equal(z["state"][:, -1], z["native_endpoint"])
        independent = geometry(z["state"], z["predictor"], z["jacobian"])
        for key, values in independent.items():
            mean = float(csv_row[key])
            assert z[key].mean() == mean == r["means"][key], (file, key)
            # acos can lose O(sqrt(machine epsilon)) near parallel velocities.
            atol = 3e-8 if key == "turning_radians" else 2e-13
            np.testing.assert_allclose(values, z[key], atol=atol, rtol=2e-13)
            max_sample_diff[key] = max(max_sample_diff[key], float(np.abs(values - z[key]).max()))
            max_mean_diff[key] = max(max_mean_diff[key], abs(values.mean().item() - mean))
        if case in (("Shared", 15000), ("Exact", None)):
            errors = verify_fd(case, checkpoints.get(case), z)
            original = next(p for p in result["probe"]["rows"] if p["model"] == label)
            np.testing.assert_allclose(list(errors.values()), [original["fd_max_abs_by_step"][i] for i in errors],
                                       rtol=0, atol=1e-12)
            fd_errors[label] = max(errors.values())
    print(f"PASS {len(checkpoints)} checkpoint identities, {len(rows)} endpoint arrays ({len(rows)*N} trajectories), "
          f"{len(rows)*len(METRICS)} CSV and JSON means exactly reproduced from saved per-sample metrics.")
    print("Independent geometry maximum per-sample errors", json.dumps(max_sample_diff))
    print("Independent geometry maximum table-mean errors", json.dumps(max_mean_diff))
    print("Central difference maximum absolute errors", json.dumps(fd_errors))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the verifier without -O")
    worker_setup()
    main()
