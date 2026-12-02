"""Measure Amendment 3 at the inputs of native, uncompiled model forwards."""
import argparse
import contextlib
import functools
import os
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from bank import bank_sha256, batches, load_bank
from common import OPS, SRC, TIMES, cfg, digest_tensors, eager_metadata, file_hash, publish, q, read, solve, timed
from consistency import outputs
from control_maps import finite_difference_check, midpoint, token_positions, volume
from m4_paths import vector_norm
from precision import strict_fp32
from util.midpoint_eval import UnconditionalHeunEMA, ema_model

OUT = OPS / 'controls'
DOC = SRC / 'docs/report4/ode-insight'
CELLS = [('K1', 0), ('M4', 0), ('R1', 0), ('W3', 0), ('K1', 160), ('M4', 160), ('R1', 160)]
BATCH = 32
JAC_BATCH = 8


def records(parent):
    return {(r['model'], r['epoch']): r for r in [*parent['checkpoints'], *parent['part2']['m4_milestones']]}


def layers(model):
    for b, block in enumerate(model.net.blocks):
        for f, layer in enumerate((block.mlp.ode1, block.mlp.ode2), 1):
            yield b, f, layer


def setup(label, epoch, refs):
    rec = refs[label, epoch]
    path = Path(rec['path'])
    if file_hash(path) != rec['sha256']:
        raise ValueError(f'Checkpoint or snapshot digest mismatch: {path}')
    # For M4 use the saved training configuration even when rebuilding at epoch zero.
    if label == 'M4':
        args = torch.load(refs['M4', 160]['path'], weights_only=False, map_location='cpu', mmap=True)['args']
    else:
        args = cfg(label)
    if args.seed != 0 or args.ema_decay1 != .9999:
        raise ValueError('Seed or EMA mismatch')
    ident = dict(model=label, epoch=epoch, path=str(path), sha256=rec['sha256'], seed=0)
    if epoch:
        model = ema_model(path, epoch, args.ffn, 'cuda', args, single_branch=True)
        ident['weights'] = 'model_ema1'
    else:
        torch.manual_seed(0)
        model = UnconditionalHeunEMA(args)
        weights = model.state_dict()
        snap = torch.load(path, weights_only=True, map_location='cpu')
        stored = snap['operators']
        names = {k for k in weights if '.mlp.ode' in k}
        if snap['completed_epochs'] != 0 or len(names) != 24 or names != set(stored):
            raise ValueError(f'{label} initial operator names')
        if any(not torch.equal(weights[k], stored[k]) for k in names):
            raise ValueError(f'{label} initial operators differ from the snapshot')
        ident.update(weights='initial', exact_operators=24,
                     operator_sha256=digest_tensors((k, weights[k]) for k in sorted(names)),
                     ffn_sha256=digest_tensors((k, v) for k, v in weights.items() if '.mlp.' in k))
        model = model.eval().cuda()
    return model.requires_grad_(False), ident


@contextlib.contextmanager
def observe(model, callback):
    # Returning None leaves the original result in the normal forward.
    hooks = []
    try:
        for b, f, layer in layers(model):
            def hook(mod, args, out, b=b, f=f):
                callback(b, f, mod, args[0], out)
            hooks.append(layer.register_forward_hook(hook))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def check_forward(model, label, bank):
    batch = next(batches(bank, TIMES[0], BATCH, BATCH))
    native = outputs(model, *batch)
    seen = set()

    def check(b, f, layer, y, out):
        if label == 'M4':
            rebuilt = midpoint(y, layer.proj, 4)
        else:
            rebuilt = y + layer.proj(y if label == 'R1' else q(y))
        if y.dtype != torch.float32 or out.dtype != torch.float32 or not torch.equal(out, rebuilt):
            raise ValueError(f'Native flow identity failed: {label} block {b} flow {f}')
        seen.add((b, f))

    with observe(model, check):
        observed = outputs(model, *batch)
    if len(seen) != 24 or len(native) != 13 or any(not torch.equal(x, y) for x, y in zip(native, observed, strict=True)):
        raise ValueError(f'{label} instrumented outputs differ from native')
    return dict(flows=24, ffns=12, velocities=1, images=BATCH, t=TIMES[0], max_abs=0.0)


def probes_for(label, epoch, layer, b, f, initial):
    if label not in ('M4', 'K1'):
        return []
    sources = [(epoch, layer.proj)]
    if epoch:
        weight = initial[f'net.blocks.{b}.mlp.ode{f}.proj.weight']
        sources.append((0, functools.partial(F.linear, weight=weight)))
    return sources


def capture_time(model, label, epoch, bank, t, count, initial, picks):
    sums, activity, samples = {}, defaultdict(list), defaultdict(list)
    activity_on = epoch == 0 or label == 'M4'
    keys = {(b, f): probes_for(label, epoch, layer, b, f, initial) for b, f, layer in layers(model)}
    def capture(b, f, layer, y, out):
        if y.dtype != torch.float32:
            raise ValueError('Flow input precision mismatch')
        for op_epoch, proj in keys[b, f]:
            euler = out if label == 'K1' and epoch == op_epoch else y + proj(q(y))
            m4 = out if label == 'M4' and epoch == op_epoch else midpoint(y, proj, 4)
            for metric, base, compare in (
                ('midpoint4_to_16', m4, midpoint(y, proj, 16)),
                ('euler1_to_rk4_8', euler, solve(SimpleNamespace(proj=proj), y, 'rk4', 8)),
            ):
                ref = base.double()
                pair = torch.stack(((compare.double() - ref).square().sum(), ref.square().sum()))
                key = (op_epoch, b, f, metric)
                if key not in sums:
                    sums[key] = pair
                else:
                    sums[key] += pair
        if activity_on:
            drift = out.double() - y.double() if label == 'M4' else layer.proj(y if label == 'R1' else q(y))
            activity[b, f].append((vector_norm(drift) / vector_norm(y)).flatten().cpu().numpy())
        if label != 'W3':
            pos = [(im, tok) for im, tok in picks[b, f, t] if offset <= im < offset + BATCH]
            if pos:
                values = y[[im-offset for im, _ in pos], [tok for _, tok in pos]].clone()
                samples[b, f].append(([(t, im, tok) for im, tok in pos], values))

    with observe(model, capture):
        for i, batch in enumerate(batches(bank, t, count, BATCH)):
            offset = i * BATCH
            model._forward_sample(*batch)
    rows = []
    for (op_epoch, b, f, metric), pair in sums.items():
        err, base = pair.tolist()
        rows.append(dict(p_epoch=op_epoch, block=b, flow=f, metric=metric, t=t, difference_sq=err, base_sq=base))
    return rows, {f'b{b}f{f}': np.concatenate(a) for (b, f), a in activity.items()}, samples


def volume_rows(model, label, samples):
    result = []
    for b, f, layer in layers(model):
        blocks = samples[b, f]
        pos = [p for positions, _ in blocks for p in positions]
        values = torch.cat([v for _, v in blocks])
        if len(pos) != len(values) or len(pos) != 256:
            raise ValueError('Expected 256 paired tokens in every flow')
        weight = layer.proj.weight.double()
        if label == 'R1':  # Constant across positions, including all five times.
            sign, logabs = volume(label, values[:1].double(), weight)
            pairs = [(int(sign.item()), logabs.item())] * len(pos)
        else:
            portions = [torch.stack(volume(label, v.double(), weight), dim=1) for v in values.split(JAC_BATCH)]
            pairs = torch.cat(portions).tolist()
        for (t, image, token), (sign, logabs) in zip(pos, pairs, strict=True):
            result.append(dict(block=b, flow=f, t=t, image=image, token=token, sign=int(sign), logabs=logabs))
    return result


def full_cell(model, label, epoch, bank, initial, picks):
    rows, files, samples = [], [], defaultdict(list)
    for t in TIMES:
        point, ratios, parts = capture_time(model, label, epoch, bank, t, 2048, initial, picks)
        rows.extend(point)
        if ratios:
            path = OUT / f'activity-{label}-{epoch}-{t}.npz'
            with path.open('xb') as handle:
                np.savez(handle, **ratios)
            files.append(dict(t=t, file=path.name, sha256=file_hash(path)))
        for key, selected in parts.items():
            samples[key].extend(selected)
        print(label, epoch, t, 'complete', flush=True)
    tokens = volume_rows(model, label, samples) if label != 'W3' else []
    return dict(solver_rows=rows, activity_files=files, volume_rows=tokens)


def calibrate(model, label, epoch, bank, initial, picks):
    def field():
        return capture_time(model, label, epoch, bank, TIMES[0], BATCH, initial, picks)
    field()
    times = [timed(field)[1] for _ in range(3)]
    det_s = []
    if label != 'W3':
        # Use actual flow inputs and the same Jacobian batch size as production.
        got = []
        def sample(b, f, layer, y, out):
            if b == 0 and f == 1:
                got.append(y[0, :JAC_BATCH].double())
        with observe(model, sample):
            model._forward_sample(*next(batches(bank, TIMES[0], BATCH, BATCH)))
        weight = model.net.blocks[0].mlp.ode1.proj.weight.double()
        amount = got[0][:1] if label == 'R1' else got[0]
        def jac():
            return volume(label, amount, weight)
        jac()
        det_s = [timed(jac)[1] for _ in range(3)]
    return dict(field_batch_seconds=times, jacobian_batch_seconds=det_s, jacobian_batch=JAC_BATCH)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['probe', 'cell'])
    parser.add_argument('label', nargs='?')
    parser.add_argument('epoch', type=int, nargs='?')
    args = parser.parse_args()
    eager_metadata()
    if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1':
        raise RuntimeError('Environment forces TF32')
    start = time.monotonic()
    parent = read(DOC / 'results.json')
    refs = records(parent)
    bank = load_bank()
    if bank_sha256() != parent['input_bank']['sha256']:
        raise ValueError('Part B bank differs from manifest')
    picks = token_positions()
    initial = torch.load(refs['K1', 0]['path'], map_location='cpu', weights_only=True)['operators']
    initial = {k: v.cuda() for k, v in initial.items()}
    base = dict(job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(), bank_sha256=bank_sha256(),
                compiled=False, autocast=False, matmul_tf32=False, cudnn_tf32=False)
    with strict_fp32():
        if args.mode == 'probe':
            checks, times = {}, {}
            # Finish identity checks on all seven native forwards before timing measurements.
            for label, epoch in CELLS:
                model, identity = setup(label, epoch, refs)
                checks[f'{label}-{epoch}'] = dict(identity=identity, forward=check_forward(model, label, bank))
                del model
            for label in ('K1', 'R1'):
                if checks[f'{label}-0']['identity']['ffn_sha256'] != parent['initial_check'][label]['ffn_sha256']:
                    raise ValueError('Initial FFN fingerprint differs from Part 1')
            if checks['K1-0']['identity']['operator_sha256'] != checks['M4-0']['identity']['operator_sha256']:
                raise ValueError('Epoch-zero K1 and M4 operators differ')
            fd = finite_difference_check()
            print('PASS all forward, snapshot, common-P and finite-difference checks', flush=True)
            for label, epoch in CELLS:
                model, _ = setup(label, epoch, refs)
                times[f'{label}-{epoch}'] = calibrate(model, label, epoch, bank, initial, picks)
                print(label, epoch, times[f'{label}-{epoch}'], flush=True)
                del model
            data = dict(checks=checks, finite_difference=fd, timings=times)
            name = 'probe'
        else:
            label, epoch = args.label, args.epoch
            budget = read(OUT / 'budget.json')
            pilot = read(OUT / 'probe.json')
            if (label, epoch) not in CELLS or budget['projected_hours'] > 2 or base['gpu'] != pilot['gpu']:
                raise ValueError('Uncalibrated cell or GPU')
            name = f'{label}-{epoch}'
            model, identity = setup(label, epoch, refs)
            check = dict(identity=identity, forward=check_forward(model, label, bank))
            if check != pilot['checks'][name]:
                raise ValueError('Identity differs from the probe')
            data = dict(**check, **full_cell(model, label, epoch, bank, initial, picks))
    publish(OUT / (name + '.json'), dict(**base, elapsed_seconds=time.monotonic()-start, **data))


if __name__ == '__main__':
    main()
