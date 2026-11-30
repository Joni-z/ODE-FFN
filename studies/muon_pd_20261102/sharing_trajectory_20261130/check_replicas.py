"""Test Amendment 1 against the archived Ring8 target coordinates."""
import argparse
from pathlib import Path

import numpy as np

from check_targets import RING, base, read_json

TOLERANCE = 1e-12


def target_replicas(law, group, uniforms, noise):
    cdf = np.cumsum(law.weights)
    cdf /= cdf[-1]
    sigma = np.sqrt(law.variances)
    assert np.all(sigma == sigma[:, :1]), "this coupling is for isotropic components"
    points, modes = [], []
    for j, rotation in enumerate(group):
        labels = np.searchsorted(cdf, (uniforms + j / 8) % 1, side="right")
        centers = np.einsum("ne,ed->nd", law.means[labels], rotation)
        base_points = (centers + sigma[labels] * noise).astype(np.float32)
        points.append(np.einsum("nd,ed->ne", base_points.astype(np.float64), rotation))
        modes.append(labels)
    return np.concatenate(points), np.concatenate(modes)


def compare_bank(law, data, bank):
    nbase = 4096
    rng = np.random.default_rng(2026112200 + bank)
    source = rng.standard_normal((nbase, law.dim)).astype(np.float32)
    assert np.array_equal(source, data[f"source_{bank}"])
    u = rng.random(nbase)
    noise = rng.standard_normal((nbase, law.dim))
    cdf = np.cumsum(law.weights)
    cdf /= cdf[-1]
    modes = np.searchsorted(cdf, u, side="right")
    sigma = np.sqrt(law.variances)
    unrounded_base = law.means[modes] + sigma[modes] * noise
    assert np.array_equal(unrounded_base.astype(np.float32), data[f"target_{bank}"])
    target = data[f"orbit_target_{bank}"].reshape(8, nbase, 2)
    approved, _ = target_replicas(law, data["group"], u, noise)
    approved = approved.reshape(target.shape)
    differences = []
    for j, rotation in enumerate(data["group"]):
        shifted = np.searchsorted(cdf, (u + j / 8) % 1, side="right")
        assert np.array_equal(shifted, (modes + j) % 8)
        rotated_noise = np.einsum("nd,ed->ne", noise, rotation)
        y = law.means[shifted] + sigma[shifted] * rotated_noise
        rotated_base = np.einsum("nd,ed->ne", unrounded_base, rotation)

        # Verify that pulling the directly mapped point back before storage
        # also agrees with the approved base-frame construction on Ring8.
        local = np.einsum("ne,ed->nd", y, rotation).astype(np.float32).astype(np.float64)
        base_rounded = np.einsum("nd,ed->ne", local, rotation)
        assert np.array_equal(base_rounded, approved[j])
        differences.append([np.abs(y - target[j]).max(),
                            np.abs(y.astype(np.float32) - target[j]).max(),
                            np.abs(y - rotated_base).max(),
                            np.abs(base_rounded - target[j]).max()])
    return np.max(differences, axis=0)


def component_count_check():
    """Audit only the mixture labels. Coordinate rounding cannot affect these counts."""
    angles = np.arange(8) * (np.pi / 4)
    result = {}
    for law, tilt in (("W25", .25), ("W50", .50), ("G30", 0.)):
        weights = 1 + tilt * np.cos(angles)
        weights /= weights.sum()
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        banks = []
        for bank in range(4):
            rng = np.random.default_rng(2026112200 + bank)
            rng.standard_normal((4096, 2))
            base_u = rng.random(4096)
            uniforms = (base_u[None, :] + np.arange(8)[:, None] / 8) % 1
            labels = np.searchsorted(cdf, uniforms.ravel(), side="right")
            counts = np.bincount(labels, minlength=8)
            assert counts.sum() == 32768
            if law == "G30":
                assert np.all(counts == 4096)
            banks.append(counts.tolist())
        result[law] = dict(weights=weights.tolist(), expected_counts=(32768 * weights).tolist(),
                           component_counts_by_bank=banks)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    workspace = parser.parse_args().workspace
    cache = workspace / "data/synthetic/v1"
    law = base.train.load_distribution(read_json(cache / "manifest.json")["datasets"][RING])
    portable = workspace / "coefficient-20261116/sharing-symmetry/portable-v2"
    row = next(r for r in read_json(portable / "portable.json")["asset_bindings"]
               if r["dataset"] == RING)
    path = portable / row["file"]
    assert base.digest(path) == row["sha256"]
    with np.load(path, allow_pickle=False) as data:
        errors = np.stack([compare_bank(law, data, b) for b in range(4)])
    print("bank  direct-vs-archive   world-f32-vs-archive   unrounded-algebra   base-frame-f32")
    for i, values in enumerate(errors):
        print(i, *[f"{v:.16e}" for v in values])
    worst = errors.max(axis=0)
    print(f"aligned sources, base draws and shifted labels in all four banks; "
          f"approved base-frame max={worst[3]:.16e}, required max={TOLERANCE:g}")
    for key, row in component_count_check().items():
        print(key, "mixture-label counts by bank:", row["component_counts_by_bank"])
    if worst[3] > TOLERANCE:
        raise SystemExit("FAIL: base-frame law-aware replicas exceed the archive tolerance")


if __name__ == "__main__":
    main()
