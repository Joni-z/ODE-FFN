"""EMA identities, passive readouts and exact linear absorption for E1/E2."""
import contextlib
from pathlib import Path

import torch
from torch import nn

from bank import batches
from common import ARMS, OPS, TIMES, file_hash, read
from consistency import outputs
from controls_measure import observe
from generative import DOC, initial_samples, norm, record, velocity
from precision import strict_fp32
from util.midpoint_eval import ema_model

OUT = OPS.parent / 'ode-properties-20261202/function'
EPOCH = {'R1': 160, 'T': 160, 'T2': 120, 'K1': 160, 'M4': 160, 'native': 160}


def load(label):
    epoch = EPOCH[label]
    if label in ('M4', 'native'):
        path, expected = record(label, epoch)
    else:
        row, = (r for r in read(DOC / 'results.json')['checkpoints']
                if r['model'] == label and r['epoch'] == epoch)
        path, expected = Path(row['path']), row['sha256']
    if file_hash(path) != expected:
        raise ValueError(f'{label} checkpoint SHA256 differs from the accepted insight record')
    state = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    args = state['args']
    required = dict(ffn={'M4':'midpoint','native':'swiglu'}.get(label, ARMS.get(label)),
                    model='JiT-B/16', seed=0, ema_decay1=.9999, img_size=128, gen_bsz=256,
                    dataset='celeba', class_num=1, label_drop_prob=1, noise_scale=.5,
                    sampling_method='heun', num_sampling_steps=50, cfg=0, interval_min=0, interval_max=1)
    if any(getattr(args, k) != v for k,v in required.items()) or state['epoch']+1 != epoch:
        raise ValueError(f'{label} configuration mismatch')
    del state
    model = ema_model(path, epoch, args.ffn, 'cuda', args, single_branch=True).requires_grad_(False)
    return model, args, dict(model=label, epoch=epoch, checkpoint=str(path), sha256=expected)


def checkpoint_check(model, label, bank):
    batch = next(batches(bank, TIMES[0], 32, 32))
    with strict_fp32():
        native = outputs(model, *batch)
        seen = []
        def check(b, f, module, y, out):
            if not torch.equal(out, module.forward(y)):
                raise ValueError(f'{label} native flow differs at block {b}, flow {f}')
            seen.append((b, f))
        hooks = contextlib.nullcontext() if label == 'native' else observe(model, check)
        with hooks:
            observed = outputs(model, *batch)
        if (any(not torch.equal(x,y) for x,y in zip(native, observed, strict=True))
                or not torch.equal(observed[-1], velocity(model, *batch))
                or len(set(seen)) != (0 if label == 'native' else 24)):
            raise ValueError(f'{label} instrumentation changed the recorded model forward')
    return dict(images=32, t=TIMES[0], exact_ffns=12, exact_velocity=True, exact_flows=len(seen))


def archived_activation(model, label, bank):
    # The full t=0.1 bank is needed to reproduce the archived squared-energy readings.
    import csv
    import numpy as np
    if label == 'native':
        rec = read(OPS/'part2/trajectory-native.json')
        path = OPS/'part2'/rec['file']
        if file_hash(path) != rec['sha256']:
            raise ValueError('Saved trajectory SHA256')
        with np.load(path) as data:
            target = data['distance'][:8]
        z0 = initial_samples()[:8].cuda()
        z = z0
        grid = torch.linspace(0.,1.,51,device='cuda').view(51,1,1,1,1).expand(-1,8,-1,-1,-1)
        labels = torch.zeros(8, dtype=torch.long, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(50):
                z = (model._heun_step if i < 49 else model._euler_step)(z, grid[i], grid[i+1], labels)
        got = norm(z-z0).cpu().numpy()
        result = dict(target=target.tolist(), observed=got.tolist(), metric='trajectory endpoint distance',
                      max_relative_difference=float(np.max(np.abs(got-target)/target)), reference=str(path))
        if result['max_relative_difference'] > .01:
            raise ValueError(f'{label} recorded trajectory differs: {result}')
        return result
    source = DOC/('m4-flow.csv' if label=='M4' else 'flow.csv')
    with source.open() as inp:
        target = {(int(r['block']),int(r['flow'])):float(r['y_squared_sum']) for r in csv.DictReader(inp)
                  if r['model']==label and int(r['epoch'] or -1)==EPOCH[label] and r['t']=='0.1'
                  and r.get('y_squared_sum')}
    if len(target) != 24:
        raise ValueError(f'{label} missing archived activation rows: {len(target)}')
    measured = torch.zeros(12,2,dtype=torch.float64,device='cuda')
    def capture(b,f,layer,y,out):
        measured[b,f-1] += torch.linalg.vector_norm(y,dim=-1,dtype=torch.float64).square().sum()
    with observe(model, capture), torch.autocast('cuda',dtype=torch.bfloat16):
        for args in batches(bank, TIMES[0]):
            model._forward_sample(*args)
    arr = measured.tolist()
    rows = [dict(block=b, flow=f, target=value, observed=arr[b][f-1],
                 relative_difference=abs(arr[b][f-1]-value)/value) for (b,f),value in target.items()]
    gap = max(r['relative_difference'] for r in rows)
    if gap > .01:
        raise ValueError(f'{label} differs from recorded Part B norm at t=0.1: {gap}')
    return dict(rows=rows, metric='flow input squared norm', max_relative_difference=gap, reference=source.name)


def linear_maps(mlp):
    matrices = []
    for flow in (mlp.ode1, mlp.ode2):
        proj = flow.proj
        if hasattr(proj, 'p'):
            matrix = proj.p.double().diag()
        elif isinstance(proj, nn.Sequential):
            matrix = proj[1].weight.double() @ proj[0].weight.double()
        else:
            matrix = proj.weight.double().clone()
        matrix.diagonal().add_(1)
        matrices.append(matrix)
    return matrices


def collapse(model, fitted=None):
    modules = []
    for b, block in enumerate(model.net.blocks):
        native = block.mlp
        a1,a2 = linear_maps(native) if fitted is None else (fitted[b,1], fitted[b,2])
        w1 = a1 @ native.input_proj.weight.double()
        w2 = native.output_proj.weight.double() @ a2
        with torch.device('meta'):
            first = nn.Linear(w1.shape[1],w1.shape[0],bias=False)
            last = nn.Linear(w2.shape[1],w2.shape[0],bias=False)
        first.weight = nn.Parameter(w1.float(), requires_grad=False)
        last.weight = nn.Parameter(w2.float(), requires_grad=False)
        modules.append(nn.Sequential(first,nn.SiLU(),last).eval())
    return modules


@contextlib.contextmanager
def replaced(model, modules):
    originals = [b.mlp for b in model.net.blocks]
    try:
        for block,module in zip(model.net.blocks, modules, strict=True):
            block.mlp = module
        yield
    finally:
        for block,module in zip(model.net.blocks, originals, strict=True):
            block.mlp = module


def velocity_errors(model, modules, args, precision):
    ctx = strict_fp32() if precision == 'fp32' else torch.autocast('cuda',dtype=torch.bfloat16)
    with ctx:
        old = model._forward_sample(*args).double().flatten(1)
        with replaced(model, modules):
            new = model._forward_sample(*args).double().flatten(1)
    return (new-old).square().sum(1), old.square().sum(1)
