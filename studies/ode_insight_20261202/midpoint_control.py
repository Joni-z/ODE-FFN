"""Amendment 1: inference on the EMA trained through four midpoint steps."""
import argparse
import contextlib
import functools
import hashlib
import math
import os
import tempfile
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from bank import bank_sha256, batches, load_bank
from common import OPS, SRC, TIMES, eager_metadata, file_hash, publish, read, solve, timed
from consistency import outputs
from engine_jit import evaluate
from ffn import MidpointLayer
from precision import accumulate, strict_fp32
from util.midpoint_eval import ema_model

DEST = OPS/'amendment1'
PAIRED = SRC/'docs/report4/celeba128-midpoint/paired-results.json'
PARENT = SRC/'docs/report4/ode-insight/results.json'
STEPS = (2, 4, 8, 16)
MODES = [('midpoint', k) for k in STEPS] + [('rk4', 8)]


def load():
    record, = (r for r in read(PAIRED) if r['epoch'] == 160)
    from pathlib import Path
    path = Path(record['checkpoint'])
    digest = file_hash(path)
    if digest != record['checkpoint_sha256'] or record['seed'] != 0 or record['ema'] != 0.9999:
        raise ValueError(f'Checkpoint identity failed: {path}, SHA256 {digest}')
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    args = state['args']
    for k,v in dict(ffn='midpoint', ode_hidden_dim=1200, seed=0, dataset='celeba', model='JiT-B/16',
                    label_drop_prob=1, img_size=128, class_num=1, ema_decay1=.9999, noise_scale=.5,
                    sampling_method='heun', num_sampling_steps=50, gen_bsz=256, cfg=0).items():
        if getattr(args, k) != v:
            raise ValueError(f'{path}: {k} differs from training record')
    if state['epoch'] != 159 or not state['model_ema1']:
        raise ValueError(f'Expected completed epoch 160 and EMA1 at {path}')
    del state
    model = ema_model(path, 160, 'midpoint', torch.device('cuda'), args, single_branch=True)
    layers = [x for block in model.net.blocks for x in (block.mlp.ode1, block.mlp.ode2)]
    if len(set(layers)) != 24 or any(type(x) is not MidpointLayer or x.substeps != 4 for x in layers):
        raise ValueError('Expected two native four-step flows in each of 12 blocks')
    return model, layers, args, dict(path=str(path), sha256=digest, epoch=160, ema=.9999,
                                    weights='model_ema1', ffn='midpoint', seed=0, training_substeps=4)


def midpoint(flow, y, k):
    dt = 1 / k
    for _ in range(k):
        half = y + (0.5 * dt) * flow.drift(y)
        y = y + dt * flow.drift(half)
    return y


@contextlib.contextmanager
def internal(layers, method, k):
    if (method, k) not in MODES:
        raise ValueError((method,k))
    try:
        for flow in layers:
            flow.forward = (functools.partial(midpoint, flow, k=k) if method == 'midpoint' else
                            functools.partial(solve, flow, method='rk4', steps=k))
        yield
    finally:
        for flow in layers:
            del flow.forward


def point(model, layers, bank, t, nimages):
    base = torch.zeros(13, dtype=torch.float64, device='cuda')
    acc = base.new_zeros(len(MODES), 13, 2)
    seconds = []
    with strict_fp32():
        for z, ts, labels in batches(bank, t, count=nimages, batch=32):
            tick = time.monotonic()
            ref = outputs(model,z,ts,labels)
            if any(x.dtype != torch.float32 for x in ref):
                raise ValueError('Stored model output dtype')
            ref64 = [x.double() for x in ref]
            base += torch.stack([x.square().sum() for x in ref64])
            for i,(method,k) in enumerate(MODES):
                with internal(layers, method, k):
                    pred = outputs(model,z,ts,labels)
                if any(x.dtype != torch.float32 for x in pred):
                    raise ValueError('Solver output dtype')
                accumulate(acc[i], ref64, pred)
                if k == 4 and acc[i,:,1].max().item() != 0:
                    raise ValueError(f'FP32 midpoint4 differs from native at t={t}')
            torch.cuda.synchronize()
            seconds.append(time.monotonic()-tick)
    rows = []
    norms = base.tolist()
    for (method,k), stats in zip(MODES, acc.tolist(), strict=True):
        for i, ((err, peak), norm) in enumerate(zip(stats,norms,strict=True)):
            if not all(map(math.isfinite,(err,peak,norm))) or norm <= 0:
                raise ValueError('Undefined relative change')
            rows.append(dict(t=t, method=method, steps=k, block=None if i==12 else i,
                             output='velocity' if i==12 else 'FFN', base_squared_sum=norm,
                             difference_squared_sum=err, max_abs=peak, relative_l2=math.sqrt(err/norm)))
    return rows, seconds


def probe_sampler(model, layers):
    labels = torch.zeros(256, device='cuda', dtype=torch.long)
    z = .5 * torch.randn(256,3,128,128,device='cuda')
    ts = torch.full((256,1,1,1), .5, device='cuda')
    times = {}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for k in STEPS:
            with internal(layers, 'midpoint', k):
                model._euler_step(z,ts,ts+.02,labels)
                heun = [timed(lambda: model._heun_step(z,ts,ts+.02,labels))[1] for _ in range(2)]
                euler = [timed(lambda: model._euler_step(z,ts,ts+.02,labels))[1] for _ in range(2)]
            times[str(k)] = dict(heun=heun, euler=euler, batch_seconds=49*max(heun)+max(euler))
    return times


def fid(model, layers, args, k, parent):
    args.data_path = os.environ['INSIGHT_DATA']
    args.num_images = 10000
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
    if rng != parent['fid10k']['1']['cuda_rng_start_sha256']:
        raise ValueError('Initial CUDA RNG differs from the K1 pair')
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as args.output_dir:
        with internal(layers,'midpoint',k), SummaryWriter(args.output_dir) as writer:
            value = evaluate(model,args,160,batch_size=args.gen_bsz,log_writer=writer,preloaded_ema=True)
    if not math.isfinite(value):
        raise ValueError('Nonfinite FID10k')
    return dict(steps=k, fid10k=value, cuda_rng_start_sha256=rng, seed=args.seed, images=10000,
                batch=args.gen_bsz, sampler='single-branch Heun50',
                reference='official CelebA train split, deterministic 128px center crop',
                autocast='cuda-bfloat16', reference_train_images=parent['input_bank']['train_count'])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=('probe','field','fid'))
    parser.add_argument('steps',nargs='?',type=int,choices=STEPS)
    cli = parser.parse_args()
    eager_metadata()
    start = time.monotonic()
    model, layers, args, identity = load()
    gpu = torch.cuda.get_device_name()
    if cli.phase != 'probe' and gpu != read(DEST/'probe.json')['gpu']:
        raise ValueError(f'GPU {gpu} differs from the measured GPU type')
    parent = read(PARENT)
    if cli.phase=='fid':
        result = fid(model,layers,args,cli.steps,parent)
        name = f'FID-{cli.steps}'
    else:
        if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1':
            raise RuntimeError('Environment forces TF32')
        bank = load_bank()
        if bank_sha256()!=parent['input_bank']['sha256']:
            raise ValueError('Part B bank digest mismatch')
        pilot = cli.phase=='probe'
        n = 96 if pilot else 2048
        rows, dur = [], []
        for t in TIMES[:1] if pilot else TIMES:
            values, seconds = point(model,layers,bank,t,n)
            rows.extend(values)
            dur.extend(seconds)
            print(t,n,round(sum(seconds),3),'seconds',flush=True)
        result = dict(images=n, batch=32, bank_sha256=bank_sha256(), batch_seconds=dur,
                      fp32_autocast=False,matmul_tf32=False,cudnn_tf32=False)
        if pilot:
            torch.backends.cudnn.benchmark = True
            result['fid_probe'] = probe_sampler(model,layers)
        else:
            result['rows'] = rows
        name = cli.phase
    publish(DEST/(name+'.json'), dict(**result,identity=identity,gpu=gpu,compiled=False,
            job=os.environ['SLURM_JOB_ID'],elapsed_s=time.monotonic()-start))


if __name__=='__main__':
    main()
