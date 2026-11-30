"""Build and bind the registered training splits, fixed C8 orbits and frozen controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from check_replicas import component_count_check, target_replicas, TOLERANCE
from check_targets import RING, STUDY, base, check_banks, check_splits, ev, fm_batch, orbit_np, read_json

HERE = Path(__file__).resolve().parent
REPO = STUDY.parents[1]
WORKSPACE = Path("/Users/mr.z/Projects/ODEFFN/local-archive/workspace")
OUT = WORKSPACE / "sharing-trajectory-20261130"
GRID = read_json(HERE / "grid.json")


def new_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def independent_oracle(law, x, t):
    # Bayes posterior for the component given the noised state. Within a
    # component, condition the two endpoints separately on that state.
    t = t.astype(float)[:, None, :]
    a = 1 - t
    var = a*a + t*t*law.variances
    centered = x[:, None] - t*law.means
    logits = np.log(law.weights) - .5*np.sum(np.log(var) + centered**2/var, axis=-1)
    posterior = np.exp(logits-logits.max(axis=1, keepdims=True))
    posterior /= posterior.sum(axis=1, keepdims=True)
    x0 = a*centered/var
    x1 = law.means + t*law.variances*centered/var
    return (posterior[:, :, None]*(x1-x0)).sum(axis=1)


def law_spec(name, ring):
    if name == "Ring8":
        return ring
    theta = np.arange(8)*np.pi/4
    phi = theta + (.3*np.sin(theta) if name == "G30" else 0)
    weights = 1 + {"W25": .25, "W50": .5, "G30": 0}[name]*np.cos(theta)
    distribution = dict(means=(3*np.stack((np.cos(phi), np.sin(phi)), axis=1)).tolist(),
                        variances=ring["distribution"]["variances"],
                        weights=(weights/weights.sum()).tolist())
    spec = dict(ring, distribution=distribution)
    mean, cov = base.train.load_distribution(spec).moments()
    return dict(spec, mean=mean.tolist(), covariance=cov.tolist())


def make_splits(folder, name, law, spec, cfg):
    ident = int.from_bytes(hashlib.sha256(RING.encode()).digest()[:4], "little")
    streams = np.random.SeedSequence([cfg["seed"], ident]).spawn(4)
    files = {}
    (folder/name).mkdir(parents=True, exist_ok=False)
    for split, stream in zip(("train", "validation", "test", "probe"), streams):
        rng = np.random.default_rng(stream)
        x1 = law.sample(rng, cfg[split+"_size"])
        arrays = dict(x1=x1)
        if split == "probe":
            x, t, velocity = fm_batch(x1, rng)
            arrays = dict(x0=x1-velocity, x1=x1, xt=x, t=t, pair_velocity=velocity,
                          oracle_velocity=law.velocity(x,t).astype(np.float32))
        path = folder/name/(split+".npz")
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
        files[str(path.relative_to(folder))] = dict(sha256=base.digest(path), bytes=path.stat().st_size,
                                                     arrays={k:ev.array_hash(v) for k,v in arrays.items()})
    new_json(folder/name/"distribution.json", spec)
    files[name+"/distribution.json"] = dict(sha256=base.digest(folder/name/"distribution.json"))
    new_json(folder/"manifest.json", dict(config=dict(cfg, datasets=[name]), files=files,
                                          datasets={name:spec}, seed_identifier=ident))


def main():
    root = OUT/"inputs"
    cache = WORKSPACE/"data/synthetic/v1"
    raw = WORKSPACE/"coefficient-20261116"
    portable = raw/"sharing-symmetry/portable-v2"
    rb = next(r for r in read_json(portable/"portable.json")["asset_bindings"] if r["dataset"]==RING)
    bank_path = portable/rb["file"]
    base.verify_sources()
    base.verify_data(cache.parent, dict(data_version="v1", dataset=RING))
    manifest = read_json(cache/"manifest.json")
    spec0 = manifest["datasets"][RING]
    ring = base.train.load_distribution(spec0)
    check_splits(cache, ring, manifest["config"], read_json(STUDY/"data_identity.json")["v1"])
    check_banks(portable, ring)
    with np.load(bank_path, allow_pickle=False) as z:
        archived = {k:z[k] for k in z.files}
    root.mkdir(parents=True, exist_ok=False)
    group = archived["group"]
    rows = {}
    for name in GRID["laws"]:
        spec = law_spec(name, spec0)
        law = base.train.load_distribution(spec)
        folder = cache if name=="Ring8" else root/name/"splits"
        if name != "Ring8":
            make_splits(folder, name, law, spec, manifest["config"])
        rng = np.random.default_rng(2026113200)
        x,t,y = fm_batch(law.sample(rng,4096),rng)
        field_x = orbit_np(x, group)
        field_t = np.tile(t.astype(float), (8,1))
        oracle = law.velocity(field_x,field_t)
        error = float(np.abs(independent_oracle(law,field_x,field_t)-oracle).max())
        assert error < 1e-9
        if name=="Ring8":
            assert ev.array_hash(x)==rb["arrays"]["field_x"] and ev.array_hash(t)==rb["arrays"]["field_t"]
            assert np.abs(oracle-orbit_np(archived["field_oracle"],group)).max() < 1e-9
        assets = dict(field_x=field_x, field_t=field_t, field_oracle=oracle)
        counts = []
        for b in range(4):
            rng = np.random.default_rng(2026112200+b)
            assert np.array_equal(rng.standard_normal((4096,2)).astype(np.float32),archived[f"source_{b}"])
            u = rng.random(4096)
            points, labels = target_replicas(law,group,u,rng.standard_normal((4096,2)))
            if name == "Ring8":
                diff = float(np.abs(points-archived[f"orbit_target_{b}"]).max())
                assert diff <= TOLERANCE and ev.array_hash(points)==rb["arrays"][f"orbit_target_{b}"]
                points = archived[f"orbit_target_{b}"]
            nearest = np.sum((points[:,None]-law.means)**2,axis=-1).argmin(axis=1)
            counts.append(dict(component=np.bincount(labels,minlength=8).tolist(),
                               nearest=np.bincount(nearest,minlength=8).tolist()))
            assets[f"target_{b}"] = points
        if name!="Ring8":
            assert [r["component"] for r in counts]==component_count_check()[name]["component_counts_by_bank"]
        (root/name).mkdir(exist_ok=True)
        file = root/name/"evaluation.npz"
        with file.open("xb") as f:
            np.savez_compressed(f,**assets)
        rows[name]=dict(data_root=str(folder), dataset=RING if name=="Ring8" else name,
                        manifest_sha256=base.digest(folder/"manifest.json"), distribution=spec,
                        assets=str(file), sha256=base.digest(file), arrays={k:ev.array_hash(v) for k,v in assets.items()},
                        mode_weights=law.weights.tolist(), target_counts=counts, oracle_max_abs=error)
        print(name, "oracle_max_abs", error, "mode counts", counts,flush=True)
    archive_rows = read_json(raw/"sharing-anchors.json")["cases"]
    archive_rows += read_json(raw/"mean-preserving/anchors.json")["new_cases"]
    cost = REPO/"docs/research-assessments/2026-11-16-ode-mechanism/coordinate-control/cost.json"
    models = {}
    for r in read_json(cost)["rows"]:
        if r["dataset"] != RING or r["family"] not in GRID["models"]:
            continue
        path = Path(next(v["folder"] for v in archive_rows if v["id"]==r["id"]))
        path = WORKSPACE/path.relative_to("/Users/mr.z/ode-workspace-prep")
        hashes = r["checkpoint"]
        assert base.digest(path/"config.json")==hashes["config_sha256"]
        assert base.digest(path/"checkpoints/step_0020000.pt")==hashes["checkpoint_sha256"]
        models[r["family"]]=dict(archive=str(path), **hashes, config=read_json(path/"config.json"),
                                 provenance=read_json(path/"provenance.json")["device"])
    assert set(models)==set(GRID["models"])
    new_json(root/"manifest.json",dict(laws=rows, models=models, shared_banks=str(bank_path),
                                       shared_banks_sha256=rb["sha256"], shared_arrays=rb["arrays"], grid=GRID))


if __name__ == "__main__":
    main()
