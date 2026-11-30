"""Score only the registered Ring8 checkpoints using the original CPU sampler."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = Path("/Users/mr.z/Projects/ODEFFN/local-archive/workspace")
OUT = WORK / "late-checkpoints-20261201"
DOC = ROOT / "docs/report4/late-checkpoints"
EQUAL = ROOT / "docs/report4/equal-compute"
SHARING = ROOT / "docs/report4/sharing-equivariance/results.json"
MID = "state_midpoint4"
DATASET = "gmm_ring8_2d"
STEPS = {MID: (16000, 17000, 18000, 19000, 20000),
         "free_isru": (70000, 75000, 80000, 83609),
         "swiglu64": (60000, 65000, 69061)}
CONFIG = dict(dataset=DATASET, seed=0, split="confirmation", stream=2026111800,
              banks=8, samples_per_bank=4096, projections=256, heun_steps=128,
              inference="native", midpoint_substeps=4, device="cpu")
MID_RUN = WORK / "sharing-trajectory-20261130/training/Ring8" / MID
CONT = WORK / "report4-equal-compute-20261122"
ASSETS = WORK / "coefficient-20261116/assets"
BANK = ASSETS / DATASET / "confirmation.npz"
MANIFEST = WORK / "data/synthetic/v1/manifest.json"
TOL = 1e-12


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def cell(model, step):
    return OUT / model / str(step)


def records(path):
    return {r["family"]: r for r in read(path)["rows"] if r["dataset"] == DATASET}


def inventory():
    """Check bytes against the records for the exact artifact that supplied them."""
    plan, published = records(EQUAL / "budget.json"), records(EQUAL / "results.json")
    sharing = read(SHARING)["training"]["Ring8/" + MID]
    historical = sharing["historical_checkpoint"]
    original = WORK / "coefficient-20261116/state-output/state_flow_20261116" / DATASET / plan[MID]["id"]
    original = original / "seed000/checkpoints/step_0020000.pt"
    assert digest(original) == historical["archive_sha256"] == published[MID]["checkpoint_sha256"]
    assert historical["mismatches"] == [] and historical["max_parameter_diff"] == 0
    result = {}
    for model, steps in STEPS.items():
        if model == MID:
            folder = MID_RUN / "state_flow_20261116" / DATASET / plan[model]["id"] / "seed000"
            saved = read(MID_RUN / "complete.json")
            assert saved["checkpoints"] == sharing["training"]["checkpoints"]
            config_hash = saved["config_sha256"]
        else:
            folder = CONT / "trained/response_screen_20261115" / DATASET / plan[model]["id"] / "seed000"
            config_hash = plan[model]["config_sha256"]
        assert digest(folder / "config.json") == config_hash
        assert digest(MANIFEST) == plan[model]["manifest_sha256"]
        assert digest(BANK) == published[model]["assets_sha256"]
        for step in steps:
            path = folder / "checkpoints" / f"step_{step:07d}.pt"
            value = digest(path)
            if model == MID:
                assert value == saved["checkpoints"][str(step)]["sha256"], path
                if step == steps[-1]:
                    assert value == historical["checkpoint_sha256"]
            elif step == steps[-1]:
                receipt = read(CONT / "trained-endpoints" / (plan[model]["id"] + ".json"))
                assert value == receipt["checkpoint_sha256"] == published[model]["checkpoint_sha256"], path
            result[model, step] = (path, value)
    return result


def score(job):
    # This adapter gives restore() the native four-step model builder, which
    # delegates Free ISRU and SwiGLU64 to the original response-screen builder.
    sys.path.insert(0, str(HERE.parent / "coefficient_20261116"))
    import state_evaluate
    from state_trial import base, torch
    ev = state_evaluate.parent.evaluator.ev
    model, step, path, expected_hash = job
    dest = cell(model, step)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f"Raw cell contains output: {dest}")
    start = time.time()
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    base.verify_sources()
    folder = path.parents[1]
    cfg = read(folder / "config.json")
    assert cfg["cell"]["family"] == model and cfg["seeds"] == [0]
    net, identity = ev.restore(folder, cfg, MANIFEST, step, "cpu")
    assert identity["checkpoint_sha256"] == expected_hash
    if model == MID:
        assert all(layer.substeps == 4 for _, layer in net.ode_layers())
    binding, = [r for r in read(ASSETS / "manifest.json")["rows"]
                if r["dataset"] == DATASET and r["split"] == CONFIG["split"]]
    assert binding["sha256"] == digest(BANK) and binding["stream"] == CONFIG["stream"]
    assert binding["data_manifest_sha256"] == identity["manifest_sha256"]
    with np.load(BANK, allow_pickle=False) as arrays:
        assert {k: ev.array_hash(arrays[k]) for k in arrays.files} == binding["arrays"]
        directions = torch.from_numpy(arrays["directions"]).double()
        assert directions.shape == (256, 2)
        generated, targets, scores = [], [], []
        for bank in range(CONFIG["banks"]):
            src = torch.from_numpy(arrays[f"source_{bank}"])
            target = torch.from_numpy(arrays[f"target_{bank}"])
            assert src.shape == target.shape == (4096, 2)
            sample = base.train.generated_samples(net, src, CONFIG["heun_steps"])
            assert torch.isfinite(sample).all()
            scores.append(base.train.sliced_w2(sample.double(), target.double(), directions))
            generated.append(sample)
            targets.append(target)
        pool = torch.cat(generated)
        pooled = base.train.sliced_w2(pool.double(), torch.cat(targets).double(), directions)
    samples = dest / "generated.npy"
    with samples.open("xb") as f:
        np.save(f, pool.numpy().reshape(8, 4096, 2), allow_pickle=False)
    source_files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) + [ev, base]
                    if getattr(m, "__file__", None) and str(m.__file__).endswith(".py")}
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sorted(source_files) if p.is_relative_to(HERE.parent)}
    row = dict(model=model, step=step, pooled_sw2=pooled, bank_sw2=scores,
               checkpoint=str(path), **identity, samples_sha256=digest(samples),
               asset_sha256=binding["sha256"], source_sha256=hashes, pid=os.getpid(),
               host=socket.gethostname(), torch=str(torch.__version__), numpy=np.__version__,
               start_unix=start, end_unix=time.time())
    write_new(dest / "score.json", row)
    print(f"{model} {step}: pooled={pooled!r} banks={len(scores)} elapsed={row['end_unix']-start:.1f}s", flush=True)
    if step == STEPS[model][-1]:
        check_endpoint(row)


def check_endpoint(row):
    ref = records(EQUAL / "results.json")[row["model"]]
    assert row["step"] == ref["steps"]
    error = abs(row["pooled_sw2"] - ref["pooled_sw2"])
    assert error <= TOL, (row["model"], ref["pooled_sw2"], row["pooled_sw2"], error)
    print(f"{row['model']} endpoint: published={ref['pooled_sw2']!r} |difference|={error:.3g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("endpoints", "late"))
    parser.add_argument("--remaining", action="store_true",
                        help="skip completed cells after checking the checkpoint and sample digests")
    args = parser.parse_args()
    inputs = inventory()
    if args.phase == "late":
        for name, steps in STEPS.items():
            check_endpoint(read(cell(name, steps[-1]) / "score.json"))
    jobs = [(m, k, *values) for (m, k), values in inputs.items()
            if (k == STEPS[m][-1]) == (args.phase == "endpoints")]
    if args.remaining:
        remaining = []
        for job in jobs:
            m, k, _, h = job
            dest = cell(m, k)
            if (dest / "score.json").is_file():
                r = read(dest / "score.json")
                assert (r["model"], r["step"], r["checkpoint_sha256"]) == (m, k, h)
                assert digest(dest / "generated.npy") == r["samples_sha256"]
            else:
                remaining.append(job)
        jobs = remaining
    elif any(cell(m, k).exists() for m, k, *_ in jobs):
        raise FileExistsError("A requested raw cell already exists; refusing to overwrite it")
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(score, jobs))
