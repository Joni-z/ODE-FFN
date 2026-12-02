"""Amendment 3 hidden maps, paired token positions and discrete Jacobians."""
import numpy as np
import torch
import torch.nn.functional as F

from common import TIMES, q


def token_positions():
    gen = np.random.default_rng(20261202)
    picks = {}
    for b in range(12):
        width = 64 if b < 4 else 96
        for f in (1, 2):
            extra = gen.integers(len(TIMES))
            for i, t in enumerate(TIMES):
                pos = gen.choice(2048 * width, 51 + int(i == extra), replace=False)
                picks[b, f, t] = [divmod(int(j), width) for j in pos]
    return picks


def midpoint(y, proj, steps):
    h = 1 / steps
    for _ in range(steps):
        half = y + (.5 * h) * proj(q(y))
        y = y + h * proj(q(half))
    return y


def derivative(y):
    return (1 + 1.2 * y.square()).pow(-1.5)


def jacobian_steps(label, y, weight):
    """Yield each local Jacobian; columns index input coordinates."""
    if y.dtype != torch.float64 or weight.dtype != torch.float64:
        raise TypeError('Discrete Jacobian evaluation requires float64')
    eye = torch.eye(weight.shape[0], device=y.device, dtype=y.dtype)
    if label == 'R1':
        yield (eye + weight).unsqueeze(0)
    elif label == 'K1':
        yield eye + weight * derivative(y).unsqueeze(-2)
    elif label == 'M4':
        for _ in range(4):
            half = y + .125 * F.linear(q(y), weight)
            half_jac = eye + .125 * weight * derivative(y).unsqueeze(-2)
            half_drift_jac = .25 * weight * derivative(half).unsqueeze(-2)
            yield torch.baddbmm(eye, half_drift_jac, half_jac)
            y = y + .25 * F.linear(q(half), weight)
    else:
        raise ValueError(label)


def volume(label, y, weight):
    signs = torch.ones(len(y), dtype=torch.float64, device=y.device)
    logs = torch.zeros_like(signs)
    for jac in jacobian_steps(label, y, weight):
        sign, logabs = torch.linalg.slogdet(jac)
        signs *= sign
        logs += logabs
    if not torch.isfinite(logs).all() or (signs == 0).any():
        raise ValueError('Singular or nonfinite discrete Jacobian')
    return signs, logs


def finite_difference_check():
    gen = torch.Generator().manual_seed(0)
    weight = torch.randn(6, 6, generator=gen, dtype=torch.float64) * .4
    y = torch.randn(1, 6, generator=gen, dtype=torch.float64)
    eye = torch.eye(6, dtype=y.dtype)
    delta = 1e-5
    result = {}
    for label in ('K1', 'R1', 'M4'):
        def project(x):
            return F.linear(x, weight)

        def native(x):
            if label == 'M4':
                return midpoint(x, project, 4)
            return x + project(x if label == 'R1' else q(x))

        finite = ((native(y + delta * eye) - native(y - delta * eye)) / (2 * delta)).T
        jac = eye
        for local in jacobian_steps(label, y, weight):
            jac = local[0] @ jac
        sign, logabs = volume(label, y, weight)
        sign_fd, log_fd = torch.linalg.slogdet(finite)
        err = (jac - finite).abs().max().item()
        log_err = abs((logabs - log_fd).item())
        if sign.item() != sign_fd.item() or max(err, log_err) > 1e-8:
            raise ValueError(f'{label} finite differences: {err}, {log_err}')
        result[label] = dict(jacobian_max_abs=err, logabs_abs_error=log_err, sign=int(sign.item()))
    return result
