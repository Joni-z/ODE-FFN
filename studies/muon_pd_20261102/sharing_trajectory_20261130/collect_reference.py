"""Publish the frozen Stage0 reference and its input bindings before training."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from check_replicas import TOLERANCE, compare_bank, component_count_check
from check_targets import RING, STUDY, base, read_json
from stage0_reference import numpy_sw2

ROOT = STUDY.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    a = parser.parse_args()
    out = a.workspace / "sharing-trajectory-20261130/stage0-reference"
    reference = read_json(out / "reference.json")
    events = [json.loads(line) for line in (out / "progress.jsonl").read_text().splitlines()]
    assert events[-1]["phase"] == "complete"
    assert set(reference["banks"]) == {"original", "projected"}
    base.verify_sources()
    portable = a.workspace / "coefficient-20261116/sharing-symmetry/portable-v2"
    binding = next(r for r in read_json(portable / "portable.json")["asset_bindings"]
                   if r["dataset"] == RING)
    asset = portable / binding["file"]
    assert base.digest(asset) == reference["bindings"]["banks_sha256"]
    manifest = a.workspace / "data/synthetic/v1/manifest.json"
    assert base.digest(manifest) == reference["bindings"]["manifest_sha256"]
    law = base.train.load_distribution(read_json(manifest)["datasets"][RING])
    with np.load(asset, allow_pickle=False) as data:
        errs = np.stack([compare_bank(law, data, b) for b in range(4)])
        target = np.concatenate([data[f"orbit_target_{b}"] for b in range(4)])
        for mode, rows in reference["banks"].items():
            assert [r["bank"] for r in rows] == list(range(4))
            by_bank = []
            for row in rows:
                bank = row["bank"]
                path = out / f"{mode}-bank{bank}.npy"
                assert base.digest(path) == row["sample_sha256"]
                samples = np.load(path, allow_pickle=False)
                assert samples.shape == (32768, 2) and samples.dtype == np.float64
                independent = numpy_sw2(samples, data[f"orbit_target_{bank}"], data["directions"])
                assert abs(independent - row["sw2"]) <= 1e-12
                by_bank.append(samples)
            independent = numpy_sw2(np.concatenate(by_bank), target, data["directions"])
            assert abs(independent - reference["pooled"][mode]["sw2"]) <= 1e-12
            print(mode, "pooled", reference["pooled"][mode]["sw2"], "independent", independent)
    modules = {Path(m.__file__).resolve() for m in list(sys.modules.values())
               if m is not None and getattr(m, "__file__", None)}
    sources = {str(p.relative_to(ROOT)): base.digest(p) for p in sorted(modules)
               if p.is_relative_to(STUDY) and p.suffix == ".py"}
    result = dict(
        record_type="frozen_reference_preflight",
        source_sha256=sources, array_sha256=binding["arrays"],
        stage0_reference=reference, raw_directory=str(out),
        raw_reference_sha256=base.digest(out / "reference.json"),
        resource_summary=dict(host=events[0]["host"], pid=events[0]["pid"],
                              cpu_seconds=events[-1]["cpu_seconds"],
                              maxrss_bytes=events[-1]["maxrss_bytes"]),
        replica_check=dict(tolerance=TOLERANCE, direct_pass=bool(errs[:, 0].max() <= TOLERANCE),
                           columns=["direct_vs_archive", "world_float32_vs_archive",
                                    "direct_vs_unrounded_orbit", "base_frame_float32_vs_archive"],
                           max_abs_by_bank=errs.tolist()),
        mixture_label_check=component_count_check(), training_runs_completed=0, trajectory_rows=[],
    )
    path = ROOT / "docs/report4/sharing-equivariance/results.json"
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print("saved", path)


if __name__ == "__main__":
    main()
