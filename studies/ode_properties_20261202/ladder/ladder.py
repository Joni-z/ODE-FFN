"""S1 solver variants, original seed-0 training recipe, and bound inputs."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

# Apple Accelerate, PyTorch and other BLAS libraries must each use one thread.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PIN = REPO / "studies/muon_pd_20261102"
sys.path.insert(0, str(PIN / "coefficient_20261116"))
from state_trial import StateFlowLayer, build_model as original_model, base, torch
import numpy as np

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
WORK = Path("/Users/mr.z/Projects/ODEFFN/local-archive/workspace")
RAW = WORK / "ode-properties-20261202/ladder"
ARCHIVE = WORK / "coefficient-20261116"
DATASETS = {"Ring8": "gmm_ring8_2d", "Product16": "rotated_product_bimodal_16d"}
CELLS = {"euler1": 1, "midpoint1": 1, "midpoint2": 2, "midpoint4": 4, "midpoint8": 8}
DEPTHS = (1, 2, 4, 8, 16, 32)
STEPS = (16000, 18000, 20000)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


class EulerFlow(StateFlowLayer):
    def solve(self, x, steps):
        p, dt = self.operator(), 1 / steps
        for _ in range(steps):
            x = x + dt * torch.nn.functional.linear(x * self.step_size(x), p)
        return x

    def activation_stats(self, x, context=None):
        return dict(super().activation_stats(x, context), direct_mode="state_isru_euler",
                    P_applications=self.substeps)


def model_for(dim, cell, depth=None):
    model = original_model(dim, "state_midpoint4")
    for _, layer in model.ode_layers():
        if cell == "euler1":
            layer.__class__ = EulerFlow
            layer.orders = 1
        layer.substeps = CELLS[cell] if depth is None else depth
    return model


def reference(task):
    dataset = DATASETS[task]
    tag = dataset + "__state_midpoint4__adamw_0.0003"
    folder = ARCHIVE / "state-output/state_flow_20261116" / dataset / tag / "seed000"
    bound = next(row for row in read(REPO / "docs/report4/equal-compute/results.json")["rows"]
                 if row["dataset"] == dataset and row["family"] == "state_midpoint4")
    assert base.digest(folder / "checkpoints/step_0020000.pt") == bound["checkpoint_sha256"]
    return folder, bound


def banks(task):
    folder, bound = reference(task)
    path = ARCHIVE / "assets" / DATASETS[task] / "confirmation.npz"
    assert base.digest(path) == bound["assets_sha256"]
    with np.load(path, allow_pickle=False) as z:
        result = {k: z[k] for k in ("directions", *(f"{key}_{i}" for key in ("source", "target")
                                                     for i in range(8)))}
    assert result["directions"].shape == (256, result["source_0"].shape[1])
    assert all(result[f"{key}_{i}"].shape == (4096, result["directions"].shape[1])
               for i in range(8) for key in ("source", "target"))
    return result


def run_folder(task, cell):
    return RAW / "training" / "s1" / DATASETS[task] / ("state_" + cell) / "seed000"


def checkpoint(folder, step):
    return folder / "checkpoints" / f"step_{step:07d}.pt"


def trained(task, cell, step, depth):
    folder = run_folder(task, cell)
    cfg = read(folder / "config.json")
    state = torch.load(checkpoint(folder, step), weights_only=False, map_location="cpu")
    assert state["step"] == step and state["config_sha256"] == base.digest(folder / "config.json")
    assert state["dataset_manifest_sha256"] == base.digest(Path(cfg["data_root"]) / "manifest.json")
    assert state["identity"] == dict(seed=0, model="state_" + cell, dataset=DATASETS[task])
    model = model_for(2 if task == "Ring8" else 16, cell, depth)
    base.train.restore_model(model, state)
    return model.eval()


def train(task, cell):
    base.verify_sources()
    original, _ = reference(task)
    cfg = read(original / "config.json")
    opt = cfg["cell"]
    data = base.verify_data(WORK / "data/synthetic", opt)
    assert (cfg["steps"], cfg["batch_size"], cfg["seeds"], opt["projection_lr"],
            cfg["training_targets"]) == (20000, 512, [0], 0.0003, "bank_pair")
    folder = run_folder(task, cell)
    name = folder.parent.name
    cfg.update(experiment_id="s1", models=[name], data_root=str(data),
               cell=dict(opt, id=name, family=name, order=1 if cell == "euler1" else 2,
                         solver=cell, substeps=CELLS[cell]),
               checkpoint_interval=2000)
    # The historical grid hash labels the parent recipe only.
    cfg["parent_grid_sha256"] = cfg.pop("grid_sha256")
    path = RAW / "configs" / task / (cell + ".json")
    write(path, cfg)
    base.train.VelocityNet = lambda dim, _name, **kw: model_for(dim, cell)
    args = SimpleNamespace(config=str(path), dataset=DATASETS[task], model=name, seed=0,
                           device="cpu", output_root=RAW / "training", steps=None,
                           dry_run=False, resume=None,
                           optimizer_factory=lambda m: base.ProjectionOptimizer(
                               m, opt["optimizer"], opt["projection_lr"], folder / "update_spectra.jsonl"))
    base.train.run(args)
    if cell == "midpoint4":
        new = torch.load(checkpoint(folder, 20000), map_location="cpu", weights_only=False)
        old = torch.load(checkpoint(original, 20000), map_location="cpu", weights_only=False)
        for key in ("model", "runtime_buffers"):
            assert new[key].keys() == old[key].keys()
            assert all(torch.equal(new[key][k], old[key][k]) for k in old[key])
        assert torch.equal(new["data_rng"], old["data_rng"])
        write(folder / "archive-check.json", dict(model_and_buffers_bitwise_equal=True,
              data_rng_equal=True, reference_sha256=base.digest(checkpoint(original, 20000)),
              checkpoint_sha256=base.digest(checkpoint(folder, 20000))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=DATASETS)
    ap.add_argument("cell", choices=CELLS)
    args = ap.parse_args()
    train(args.task, args.cell)
