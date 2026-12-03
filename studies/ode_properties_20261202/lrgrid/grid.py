"""S2 bindings for the pinned synthetic trainer, S1 controls and evaluation banks."""
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ladder"))
import ladder as s1
from ladder import DATASETS, REPO, STEPS, base, np, read, torch, write

RAW = s1.WORK / "ode-properties-20261203/lrgrid"
DOC = REPO / "docs/report4/ode-properties"
CELLS = ("S-N1", "S-R1", "midpoint4", "euler1", "linear", "plain", "swiglu64")
FACTORS = (0.5, 1, 2, 4, 8)
STREAMS = {"selection": 2026111700, "confirmation": 2026111800}
DIMS = {"Ring8": 2, "Product16": 16}


def tag(cell, factor):
    return f"{cell}_x{factor:g}"


def reuse(cell, factor):
    return cell in ("euler1", "midpoint4") and factor == 1


def folder(task, cell, factor):
    if reuse(cell, factor):
        return s1.run_folder(task, cell)
    return RAW / "training/s2" / DATASETS[task] / tag(cell, factor) / "seed000"


class Projection(torch.nn.Module):
    """Preserve the pinned optimizer's projection-group naming."""
    def __init__(self, matrix, residual=False):
        super().__init__()
        self.proj = matrix
        self.residual = residual

    def forward(self, x):
        y = self.proj(x)
        return x + y if self.residual else y


def xavier():
    matrix = torch.nn.Linear(64, 64, bias=False)
    torch.nn.init.xavier_uniform_(matrix.weight)
    return Projection(matrix)


def model_for(dim, cell):
    if cell in ("euler1", "midpoint4"):
        return s1.model_for(dim, cell)
    if cell == "swiglu64":
        return s1.original_model(dim, cell)
    if cell not in ("linear", "plain", "S-N1", "S-R1"):
        raise ValueError(cell)
    model = s1.model_for(dim, "euler1")
    for block in model.blocks:
        old = block.ffn
        modules = OrderedDict()
        if cell.startswith("S-"):
            modules["w_in"] = xavier()
        if cell != "S-N1":
            modules["first"] = Projection(old.ode1.proj, residual=cell != "plain")
        modules["act"] = old.act
        if cell != "S-N1":
            modules["second"] = Projection(old.ode2.proj, residual=cell != "plain")
        if cell.startswith("S-"):
            modules["w_out"] = xavier()
        block.ffn = torch.nn.Sequential(modules)
    return model


def optimizer(model, factor, log=None):
    rate = 3e-4 * factor
    opt = base.ProjectionOptimizer(model, "adamw", rate, log)
    for group in opt.aux.param_groups:
        group["lr"] = rate
    groups = opt.projections.param_groups + opt.aux.param_groups
    assert all(g["lr"] == rate and g["weight_decay"] == 0 for g in groups)
    params = [id(p) for g in groups for p in g["params"]]
    assert len(params) == len(set(params)) == len(list(model.parameters()))
    assert set(params) == {id(p) for p in model.parameters()}
    return opt


@lru_cache(maxsize=4)
def assets(task, split):
    record, = [r for r in read(s1.ARCHIVE / "assets/manifest.json")["rows"]
               if r["dataset"] == DATASETS[task] and r["split"] == split]
    path = s1.ARCHIVE / "assets" / DATASETS[task] / f"{split}.npz"
    assert base.digest(path) == record["sha256"] and record["stream"] == STREAMS[split]
    if split == "confirmation":
        assert record["sha256"] == s1.reference(task)[1]["assets_sha256"]
    with np.load(path, allow_pickle=False) as z:
        dirs = z["directions"]
        source, target = (np.stack([z[f"{k}_{i}"] for i in range(8)]) for k in ("source", "target"))
    assert dirs.shape == (256, DIMS[task]) and source.shape == target.shape == (8, 4096, DIMS[task])
    return source, target, dirs, record["sha256"]


def verify_reuse(task, cell):
    """The same model builder and trainer use identical states, data and optimizer."""
    run = folder(task, cell, 1)
    cfg = read(run / "config.json")
    original, _ = s1.reference(task)
    template = read(original / "config.json")
    for k in ("batch_size", "learning_rate", "weight_decay", "grad_clip", "seeds", "steps",
              "training_targets", "sampling_split", "model_options", "milestone_steps",
              "eval_interval", "sample_interval", "sample_count", "sliced_directions", "heun_steps"):
        assert cfg[k] == template[k]
    assert (run / "COMPLETE").read_text().strip() == "20000"
    assert cfg["cell"]["solver"] == cell and cfg["cell"]["projection_lr"] == 3e-4
    data = base.verify_data(s1.WORK / "data/synthetic", cfg["cell"])
    assert Path(cfg["data_root"]) == data
    torch.manual_seed(0)
    m = model_for(DIMS[task], cell)
    zero = torch.load(s1.checkpoint(run, 0), map_location="cpu", weights_only=False)
    assert all(torch.equal(v, zero["model"][k]) for k, v in m.state_dict().items())
    assert all(torch.equal(v, zero["runtime_buffers"][k]) for k, v in m.named_buffers())
    assert torch.equal(zero["data_rng"], torch.Generator().manual_seed(100000).get_state())
    assert optimizer(m, 1).state_dict() == zero["optimizer"]
    saved = read(DOC / "ladder.json")["checkpoints"]
    bound = {}
    for step in STEPS:
        row, = [r for r in saved if (r["task"], r["train"], r["step"], r["inference_n"])
                == (task, cell, step, s1.CELLS[cell])]
        path = s1.checkpoint(run, step)
        assert row["checkpoint_sha256"] == base.digest(path)
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["config_sha256"] == base.digest(run / "config.json")
        assert state["dataset_manifest_sha256"] == base.digest(data / "manifest.json")
        assert state["step"] == state["optimizer"]["count"] == step
        bound[step] = row["checkpoint_sha256"]
    return bound
