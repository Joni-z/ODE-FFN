"""Record Ring8 predictor states, velocities and full spatial Jacobians in native Heun128."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MUON = HERE.parent / "muon_pd_20261102"
sys.path.insert(0, str(MUON / "sharing_late_20261201"))
from score import HISTORY, INPUTS, base, read_json, verify_inventory, worker_setup
from evaluate_cell import builder
from prepare import ev

sys.path.insert(0, str(MUON / "density_transport_20261116"))
from density_ops import MixtureOracle, exact_jacobian

LABELS = {
    "Shared": "state_midpoint4",
    "Stage": "stage_operator_midpoint4",
    "Stage0": "contrast_operator_midpoint4",
    "FreeISRU": "free_isru",
    "SwiGLU": "swiglu64",
}
STEPS = range(15000, 20001, 1000)
CASES = [(label, step) for label in LABELS for step in STEPS] + [("Exact", None)]
N, HEUN, BATCH = 2048, 128, 1024
RAW = INPUTS.parents[2] / "ring8-trajectories-20261202"
DOC = REPO / "docs/report4/ring8-trajectories"
METRICS = ("straightness", "turning_radians", "jacobian_frobenius_rms")


def inventory():
    keys = [("Ring8", LABELS[label], step) for label, step in CASES if step is not None]
    hashes, _ = verify_inventory(keys)
    history = read_json(HISTORY / "results.json")["training"]
    checkpoints = {}
    for label, step in CASES:
        if step is None:
            continue
        family = LABELS[label]
        record = history[f"Ring8/{family}"]["training"]["checkpoints"][str(step)]
        assert hashes["Ring8", family, step] == record["sha256"]
        checkpoints[label, step] = record
    return checkpoints


def source_bank():
    manifest = read_json(INPUTS)
    path = Path(manifest["shared_banks"])
    assert base.digest(path) == manifest["shared_banks_sha256"]
    with np.load(path, allow_pickle=False) as f:
        bank = f["source_0"]
    assert bank.shape == (4096, 2) and bank.dtype == np.float32
    assert ev.array_hash(bank) == manifest["shared_arrays"]["source_0"]
    selected = bank[:N].astype(np.float64)
    binding = dict(file=str(path), sha256=manifest["shared_banks_sha256"],
                   array="source_0", start=0, stop=N, float64_array_sha256=ev.array_hash(selected))
    return torch.from_numpy(selected), binding


def fields(case, checkpoint):
    label, step = case
    if step is None:
        law = base.train.load_distribution(read_json(INPUTS)["laws"]["Ring8"]["distribution"])
        oracle = MixtureOracle(law).eval()

        def native(x, t):
            return torch.from_numpy(law.velocity(x.numpy(), t.numpy()))

        def differentiable(x, t):
            return oracle.evaluate(x, t)["velocity"]

        return native, differentiable

    assert base.digest(checkpoint["path"]) == checkpoint["sha256"]
    state = torch.load(checkpoint["path"], map_location="cpu", weights_only=False)
    assert state["step"] == step
    torch.manual_seed(0)
    model = builder(2, LABELS[label])
    base.train.restore_model(model, state)
    model = model.double().eval().requires_grad_(False)
    return model, model


FD_STATES = (0, 32, 64, 96, 127)
FD_SAMPLES = 16
FD_EPS = 1e-5
FD_ATOL = FD_RTOL = 2e-6


def check_difference(native, x, t, jac):
    columns = []
    for axis in range(2):
        delta = torch.zeros_like(x)
        delta[:, axis] = FD_EPS
        columns.append((native(x + delta, t) - native(x - delta, t)) / (2 * FD_EPS))
    numerical = torch.stack(columns, dim=2)
    torch.testing.assert_close(jac, numerical, atol=FD_ATOL, rtol=FD_RTOL)
    return (jac - numerical).abs().max().item()


def record(native, differentiable, source, *, check_fd=False):
    """Observe the sampler's two calls per step, returning its unaltered native velocity."""
    states, velocities, jacobians = [], [], []
    checks = {}
    calls = 0
    max_value_error = 0.

    def observe(x, t):
        nonlocal calls, max_value_error
        i, stage = divmod(calls, 2)
        calls += 1
        assert i < HEUN and torch.all(t == (i + stage) / HEUN)
        velocity = native(x, t)
        if stage == 0:
            value, jac = exact_jacobian(differentiable, x, t)
            error = (value - velocity).abs().max().item()
            if not error <= 2e-12:
                raise ValueError(f"Differentiable velocity disagrees with the sampled field: {error}")
            max_value_error = max(max_value_error, error)
            states.append(x)
            velocities.append(velocity)
            jacobians.append(jac)
            if check_fd and i in FD_STATES:
                checks[str(i)] = check_difference(native, x[:FD_SAMPLES], t[:FD_SAMPLES], jac[:FD_SAMPLES])
        return velocity

    solve = base.train.generated_samples
    end = solve(observe, source, HEUN)
    reference = solve(native, source, HEUN)
    if not torch.equal(end, reference):
        raise ValueError(f"Sampler identity failed: max difference {(end-reference).abs().max().item()}")
    assert calls == 2 * HEUN
    states.append(end)
    arrays = dict(state=torch.stack(states, dim=1), predictor=torch.stack(velocities, dim=1),
                  jacobian=torch.stack(jacobians, dim=1), native_endpoint=reference)
    return arrays, max_value_error, checks


def sample_metrics(arrays):
    x, v = arrays["state"], arrays["predictor"]
    displacement = torch.linalg.vector_norm(x[:, -1] - x[:, 0], dim=1)
    length = torch.linalg.vector_norm(x.diff(dim=1), dim=2).sum(dim=1)
    speed = torch.linalg.vector_norm(v, dim=2)
    if not (length > 0).all() or not (speed > 0).all():
        raise ValueError("Undefined straightness or turning angle")
    directions = v / speed.unsqueeze(2)
    cosine = (directions[:, :-1] * directions[:, 1:]).sum(dim=2)
    values = (displacement / length, cosine.clamp(-1, 1).acos().mean(dim=1),
              arrays["jacobian"].square().sum(dim=(2, 3)).mean(dim=1).sqrt())
    return dict(zip(METRICS, values, strict=True))
