"""Float64 errors on all flow input tokens of the first 256 bank images."""
from functools import partial
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from bank import batches
from common import TIMES, solve
from control_maps import midpoint
from runtime import flow_inputs

STEPS = (1, 2, 4, 8, 16, 32)


def errors(y, weight):
    if y.dtype != torch.float64 or weight.dtype != torch.float64:
        raise TypeError('E5 needs float64 states and weights')
    proj = partial(F.linear, weight=weight)
    flow = SimpleNamespace(proj=proj)
    reference = solve(flow, y, 'rk4', 128)
    diffs = []
    for method in ('euler', 'midpoint', 'rk4'):
        for n in STEPS:
            out = midpoint(y, proj, n) if method == 'midpoint' else solve(flow, y, method, n)
            diffs.append((out - reference).square().sum())
    return torch.stack([reference.square().sum(), *diffs])


def measure(model, bank):
    rows = []
    for t in TIMES:
        totals = {}
        def take(b, f, layer, y):
            part = errors(y.double(), layer.proj.weight.double())
            if (b, f) not in totals:
                totals[b, f] = part
            else:
                totals[b, f] += part
        with flow_inputs(model, take):
            for batch in batches(bank, t, count=256, batch=32):
                model._forward_sample(*batch)
        for (b, f), sums in totals.items():
            base, *diffs = sums.tolist()
            if base <= 0 or not torch.isfinite(sums).all():
                raise ValueError(f'Nonfinite E5 errors at {t} {b} {f}')
            methods = [(m,n) for m in ('euler','midpoint','rk4') for n in STEPS]
            for (method, n), diff in zip(methods, diffs, strict=True):
                rows.append(dict(block=b, flow=f, t=t, images=256, tokens=256*(64 if b<4 else 96),
                                 method=method, steps=n, difference_sq=diff, base_sq=base))
        print('Completed E5 time', t, flush=True)
    return rows
