"""Replay the Ring8 arrays and check the measure used by the historical SW2 scorer."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "sharing_symmetry_20261116"))
from common import base, ev, group_matrices, orbit_np
from synthetic.data import fm_batch

RING = "gmm_ring8_2d"


def read_json(path):
    return json.loads(path.read_text())


def check_splits(cache, law, config, bindings):
    identifier = int.from_bytes(hashlib.sha256(RING.encode()).digest()[:4], "little")
    streams = np.random.SeedSequence([config["seed"], identifier]).spawn(4)
    for name, seed in zip(("train", "validation", "test", "probe"), streams):
        rng = np.random.default_rng(seed)
        x1 = law.sample(rng, config[name + "_size"])
        values = {"x1": x1}
        if name == "probe":
            xt, t, velocity = fm_batch(x1, rng)
            values = dict(x0=x1 - velocity, x1=x1, xt=xt, t=t, pair_velocity=velocity,
                          oracle_velocity=law.velocity(xt, t).astype(np.float32))
        path = cache / RING / (name + ".npz")
        expected = bindings["files"][str(path.relative_to(cache))]["sha256"]
        assert base.digest(path) == expected, path
        with np.load(path, allow_pickle=False) as archived:
            assert set(archived.files) == set(values)
            for key, value in values.items():
                assert ev.array_hash(value) == ev.array_hash(archived[key]), (name, key)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **values)
        digest = hashlib.sha256(buffer.getvalue()).hexdigest()
        assert digest == expected, (name, digest, expected)
        print(f"{name}: {len(values)} arrays match; archive={expected} replay={digest}")


def check_banks(portable, law):
    row = next(row for row in read_json(portable / "portable.json")["asset_bindings"]
               if row["dataset"] == RING)
    path = portable / row["file"]
    assert base.digest(path) == row["sha256"]
    rng = np.random.default_rng(2026114200)
    directions = rng.standard_normal((256, law.dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    data = ev.bank_arrays(law, directions, 4096, 4, 2026112200)
    group = data["group"] = group_matrices(RING, law)
    rng = np.random.default_rng(2026113200)
    x, t, velocity = fm_batch(law.sample(rng, 4096), rng)
    oracle = law.velocity(x.astype(float), t.astype(float))
    data.update(field_x=x, field_t=t, field_y=velocity, field_oracle=oracle)
    for bank in range(4):
        for name in ("source", "target"):
            data[f"orbit_{name}_{bank}"] = orbit_np(data[f"{name}_{bank}"], group)
    with np.load(path, allow_pickle=False) as archived:
        assert set(archived.files) == set(data) == set(row["arrays"])
        for key, value in data.items():
            assert ev.array_hash(value) == ev.array_hash(archived[key]) == row["arrays"][key], key
    rotated = law.velocity(orbit_np(x, group), np.tile(t.astype(float), (len(group), 1)))
    residual = np.max(np.abs(rotated - orbit_np(oracle, group)))
    assert residual < 1e-9, residual
    print(f"orbit bank: {len(data)} arrays match; archive={row['sha256']}")
    print(f"Ring8 oracle: max C8 residual {residual:.3e}")
    return directions, group


def check_broken_targets(ring, directions, group):
    angles = np.arange(8) * (np.pi / 4)
    for name, tilt, shift in (("W25", .25, 0.), ("W50", .50, 0.), ("G30", 0., .30)):
        phi = angles + shift * np.sin(angles)
        means = 3 * np.stack((np.cos(phi), np.sin(phi)), axis=1)
        weights = 1 + tilt * np.cos(angles)
        spec = dict(means=means, variances=ring.variances, weights=weights)
        law = base.train.load_distribution(dict(family="gaussian_mixture", distribution=spec))
        banks = ev.bank_arrays(law, directions, 4096, 4, 2026112200)
        means_expected = law.weights @ law.means
        orbit_means = []
        counts = []
        for bank in range(4):
            points = orbit_np(banks[f"target_{bank}"], group)
            orbit_means.append(points.mean(axis=0))
            nearest = ((points[:, None] - law.means) ** 2).sum(axis=2).argmin(axis=1)
            counts.append(np.bincount(nearest, minlength=8))
        largest = np.abs(orbit_means).max()
        assert largest < 1e-12 and abs(means_expected[0]) > .1
        if tilt:
            assert np.all(np.array(counts) == 4096)
        print(f"{name}: law E[x]={means_expected[0]:.9f}; max absolute coordinate mean "
              f"across four orbit targets={largest:.3e}; bank 0 mode counts={counts[0].tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="read-only raw archive root")
    workspace = parser.parse_args().workspace
    cache = workspace / "data/synthetic/v1"
    bindings = read_json(STUDY / "data_identity.json")["v1"]
    assert base.digest(cache / "manifest.json") == bindings["sha256"]
    manifest = read_json(cache / "manifest.json")
    law = base.train.load_distribution(manifest["datasets"][RING])
    check_splits(cache, law, manifest["config"], bindings)
    portable = workspace / "coefficient-20261116/sharing-symmetry/portable-v2"
    directions, group = check_banks(portable, law)
    check_broken_targets(law, directions, group)
    historical = STUDY.parents[1] / "docs/research-assessments/2026-11-16-ode-mechanism/sharing-symmetry"
    families = [row["family"] for row in read_json(historical / "comparison.json")["rows"]
                if row["dataset"] == RING]
    print("Ring8 families in comparison.json:", ", ".join(families))


if __name__ == "__main__":
    main()
