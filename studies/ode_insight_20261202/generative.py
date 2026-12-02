"""Part 2 checkpoint identities, native outer sampler and trajectory diagnostics."""
import contextlib
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from common import OPS, SRC, file_hash, read
from denoiser import Denoiser
from engine_jit import evaluate
from util.midpoint_eval import ema_model, UnconditionalHeunEMA

OUT = OPS / 'part2'
DOC = SRC / 'docs/report4/ode-insight'
PAIR = SRC / 'docs/report4/celeba128-midpoint/paired-results.json'
MODELS = {'native':'swiglu', 'K1':'isru_d', 'W3':'diag_flow', 'T':'diag_linear',
          'G2':'swiglu_ode2', 'M4':'midpoint'}
OUTER = (5, 10, 20, 50)
BATCH = 8
PROBE_SEED = 20261202


def record(label, epoch=160):
    if label == 'M4':
        r, = (x for x in read(PAIR) if x['epoch']==epoch)
    elif label == 'native':
        r, = (x['results']['swiglu'] for x in read(PAIR) if x['epoch']==epoch)
    elif label == 'G2':
        r = read(SRC/'docs/celeba128-gate-20261202/results-g2.json')['fid'][str(epoch)]
    else:
        r, = (x for x in read(DOC/'results.json')['checkpoints'] if x['model']==label and x['epoch']==epoch)
        return Path(r['path']), r['archived_sha256']
    return Path(r['checkpoint']), r['checkpoint_sha256']


def load(label, epoch=160):
    path, expected = record(label, epoch)
    digest = file_hash(path)
    if expected != digest:
        raise ValueError(f'Identity failure {label} {epoch}: {digest} != {expected}')
    state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    args = state['args']
    checks = dict(ffn=MODELS[label], dataset='celeba', model='JiT-B/16', seed=0, ema_decay1=.9999,
                  img_size=128, gen_bsz=256, noise_scale=.5, class_num=1, label_drop_prob=1,
                  num_sampling_steps=50, sampling_method='heun', cfg=0, interval_min=0, interval_max=1)
    if any(getattr(args,key)!=value for key,value in checks.items()) or state['epoch']+1!=epoch:
        raise ValueError(f'{path} checkpoint configuration')
    del state
    model = ema_model(path,epoch,args.ffn,'cuda',args,single_branch=True).requires_grad_(False)
    if label=='M4' and any(f.substeps!=4 for b in model.net.blocks for f in (b.mlp.ode1,b.mlp.ode2)):
        raise ValueError('M4 training solver')
    if model.generate.__func__ is not Denoiser.generate or model._forward_sample.__func__ is not UnconditionalHeunEMA._forward_sample:
        raise ValueError('Outer sampler differs from Part 1')
    return model, args, dict(model=label, epoch=epoch, path=str(path), sha256=digest, ema=.9999)


def velocity(model, z, t, labels):
    """Same single-branch formula as the stored forward, with input AD enabled."""
    prediction = model.net(z, t.flatten(), torch.full_like(labels, model.num_classes))
    return (prediction-z)/(1-t).clamp_min(model.t_eps)


def initial_samples():
    gen = torch.Generator().manual_seed(0)
    return .5*torch.randn(512,3,128,128,generator=gen)


def digest_tensor(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def norm(x):
    return x.flatten(1).double().norm(dim=1)


def trajectory(model, z0, offset, count=50, *, verify=False):
    """Return sample x step squared VJP norm, angle (radians), chord and endpoint distance."""
    z = z0.cuda()
    labels = torch.zeros(len(z),device='cuda',dtype=torch.long)
    grid = torch.linspace(0.,1.,51,device='cuda').view(51,1,1,1,1).expand(-1,len(z),-1,-1,-1)
    gen = torch.Generator(device='cuda').manual_seed(PROBE_SEED+offset)
    chord, angles, jac2 = [], [], []
    previous = None
    # A fresh autocast context per AD evaluation avoids caching detached weights.
    for i in range(count):
        t, nxt = grid[i], grid[i+1]
        with torch.enable_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            point = z.detach().requires_grad_(True)
            v = velocity(model,point,t,labels)
            if verify:
                ref = model._forward_sample(point.detach(),t,labels)
                if not torch.equal(v,ref):
                    raise ValueError(f'Stored vs differentiable velocity, step {i}, max {float((v.detach()-ref).abs().max())}')
            probe = torch.empty_like(v).bernoulli_(.5,generator=gen).mul_(2).sub_(1)
            gradient, = torch.autograd.grad(v,point,grad_outputs=probe)
        v = v.detach()
        jac2.append(norm(gradient).square())
        if previous is not None:
            cosine = torch.nn.functional.cosine_similarity(v.flatten(1).double(),previous.flatten(1).double(),dim=1)
            angles.append(cosine.clamp(-1,1).acos())
        previous=v
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            predicted = z+(nxt-t)*v
            if i<49:
                corrected=model._forward_sample(predicted,nxt,labels)
                new=z+(nxt-t)*(.5*(v+corrected))
            else:
                new=predicted
            if verify:
                native=(model._heun_step if i<49 else model._euler_step)(z,t,nxt,labels)
                if not torch.equal(new,native):
                    raise ValueError(f'Instrumented step {i} differs from native Heun/Euler')
        chord.append(norm(new-z))
        z=new
    return dict(distance=norm(z-z0.cuda()).cpu().numpy(), chord=torch.stack(chord,1).cpu().numpy(),
                angle=torch.stack(angles,1).cpu().numpy(), jac2=torch.stack(jac2,1).cpu().numpy())


def fid(model,args,steps):
    reference=read(DOC/'results.json')['fid10k']['1']
    assert model.steps==50 and steps in OUTER
    model.steps=steps
    args.num_images=10000
    args.data_path=os.environ['INSIGHT_DATA']
    torch.backends.cudnn.benchmark=True
    torch.manual_seed(0)
    np.random.seed(0)
    rng=digest_tensor(torch.cuda.get_rng_state())
    if rng!=reference['cuda_rng_start_sha256']:
        raise ValueError('FID CUDA noise stream differs from Part 1')
    try:
        with torch.inference_mode(), tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as args.output_dir:
            with SummaryWriter(args.output_dir) as writer:
                value=evaluate(model,args,160,batch_size=256,log_writer=writer,preloaded_ema=True)
    finally:
        model.steps=50
    if not np.isfinite(value):
        raise ValueError('Nonfinite FID')
    return dict(fid10k=value, outer_steps=steps, seed=0, images=10000, batch=256,
                sampler='single-branch Heun, final Euler', precision='bf16', compiled=False,
                reference=reference['reference'], cuda_rng_start_sha256=rng)
