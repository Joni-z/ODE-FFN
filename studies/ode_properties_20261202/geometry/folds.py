"""Native token capture and signed determinants for E3 and E4."""
from collections import defaultdict
from pathlib import Path

import torch

from bank import batches
from common import TIMES, file_hash, read
from control_maps import derivative, jacobian_steps, token_positions
from controls_measure import layers
from runtime import PARENT, flow_inputs, norms

JAC_BATCH = 8


def capture(model, bank, reference=None):
    picks = token_positions()
    samples = defaultdict(list)
    velocity = []
    groups = defaultdict(list)
    for (b, f, t), selected in picks.items():
        for im, tok in selected:
            groups[b, f, t, im // 32].append((im, tok))

    def take(b, f, layer, y):
        pos = groups.get((b, f, t, batch_id), ())
        if pos:
            values = y[[im % 32 for im, _ in pos], [tok for _, tok in pos]]
            samples[b, f].append(([(t, im, tok) for im, tok in pos], values))

    for t in TIMES:
        energy = torch.zeros(2, device='cuda', dtype=torch.float64)
        with flow_inputs(model, take):
            for batch_id, batch in enumerate(batches(bank, t)):
                actual = model._forward_sample(*batch)
                if reference is not None:
                    base = reference._forward_sample(*batch).double()
                    energy += torch.stack(((actual.double() - base).square().sum(), base.square().sum()))
        if reference is not None:
            diff, base = energy.tolist()
            velocity.append(dict(t=t, difference_sq=diff, base_sq=base))
    return samples, velocity


def logdets(label, y, layer, *, compare_full=False):
    if label == 'W2':
        u, vt = layer.proj[1].weight.double(), layer.proj[0].weight.double()
        d = derivative(y)
        small = torch.eye(len(vt), device=y.device, dtype=y.dtype) + vt @ (d.unsqueeze(-1) * u)
        sign, log = torch.linalg.slogdet(small)
        gap = 0.
        if compare_full:
            full = torch.eye(len(u), device=y.device, dtype=y.dtype) + (u @ vt) * d.unsqueeze(-2)
            full_sign, full_log = torch.linalg.slogdet(full)
            gap = (full_log - log).abs().max().item()
            if not torch.equal(full_sign, sign) or gap > 1e-8:
                raise ValueError(f'W2 reduced/full determinant disagreement: {gap}')
        signs = sign[:, None]
    else:
        parts = [torch.linalg.slogdet(jac) for jac in jacobian_steps(
            'M4' if label == 'M4' else 'K1', y, layer.proj.weight.double())]
        signs = torch.stack([p.sign for p in parts], dim=1)
        log = torch.zeros_like(parts[0].logabsdet)
        for part in parts:
            log += part.logabsdet
        gap = 0.
    if not torch.isfinite(log).all() or (signs == 0).any():
        raise ValueError('Undefined log determinant')
    return signs, log, gap


def measure(model, bank, label, epoch, identity, *, reference=None, check_full=False):
    original = reference is None
    spectral = norms(label, epoch, identity) if original else {}
    samples, velocity = capture(model, bank, reference)
    rows, max_gap = [], 0.
    for b, f, layer in layers(model):
        positions = [p for indices, _ in samples[b, f] for p in indices]
        values = torch.cat([v for _, v in samples[b, f]])
        if len(set(positions)) != 256 or len(values) != 256:
            raise ValueError('Incomplete or duplicate token positions')
        h = .25 if label == 'M4' else 1.
        signed, logs = [], []
        for y in values.split(JAC_BATCH):
            steps, log, gap = logdets(label, y.double(), layer, compare_full=check_full and (b,f)==(0,1))
            signed.extend(steps.int().tolist())
            logs.extend(log.tolist())
            max_gap = max(max_gap, gap)
        if original and label != 'M4' and h*spectral[b, f] < 1 and any(min(s)<0 for s in signed):
            raise ValueError(f'P3 corollary violation: {label} {epoch} {b} {f}')
        for (t, im, tok), signs, log in zip(positions, signed, logs, strict=True):
            rows.append(dict(block=b, flow=f, t=t, image=im, token=tok, step_signs=signs,
                             sign=(-1)**signs.count(-1), logabs=log))
    return dict(tokens=rows, velocity=velocity,
                norms=[dict(block=b, flow=f, spectral_norm=v) for (b,f),v in sorted(spectral.items())],
                w2_check=(dict(tokens=256, block=0, flow=1, max_abs_log_error=max_gap) if check_full else None))


def reproduce(label, epoch, result):
    directory = PARENT['controls']['raw_directory']
    path = Path(directory) / f'{label}-{epoch}.json'
    if file_hash(path) != PARENT['controls']['raw_sha256'][path.name]:
        raise ValueError(f'Reference digest mismatch for {path}')
    def key(row):
        return tuple(row[k] for k in ('block','flow','t','image','token'))
    old = {key(r):r for r in read(path)['volume_rows']}
    new = {key(r):r for r in result['tokens']}
    if len(new) != 6144 or new.keys() != old.keys():
        raise ValueError(f'Historical token keys differ: {label} {epoch}')
    mismatch = sum(v['sign'] != old[k]['sign'] for k,v in new.items())
    delta = max(abs(v['logabs'] - old[k]['logabs']) for k,v in new.items())
    if mismatch or delta > 1e-8:
        raise ValueError(f'Historical determinants differ: {label} {epoch}, {mismatch=}, {delta=}')
    return dict(tokens=len(new), sign_mismatches=mismatch, max_abs_log_error=delta, raw_sha256=file_hash(path))
