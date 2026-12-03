"""Revised E7 geometry control and four fresh-AdamW restarts per R1 milestone."""
import os
import sys
import time

import torch
from torch import nn

from bank import batches
from common import DATA, TIMES, file_hash, publish, read
from generative import digest_tensor
from models import collapse, linear_maps
from precision import strict_fp32
from util.misc import ffn_param_groups

from checkpoints import path_for, restore
from inputs import BATCH, OUT, STEPS, Stream, crop_images, stream_draws
from measure import capture, factors, readouts, recipe_loss, run_cell, update

TRAIN = 50
HELD = 4


def prepare_extension():
    base = read(OUT/'stream.json')
    excluded = set(base['held_indices'])
    for row in base['batches']:
        excluded.update(row['indices'])
    data = DATA/'celeba'
    names = [name for line in (data/'list_eval_partition.txt').read_text().splitlines()
             for name, split in [line.split()] if split == '0']
    gen = torch.Generator().manual_seed(1)
    indices = [i for i in torch.randperm(len(names),generator=gen).tolist() if i not in excluded]
    indices = indices[:(TRAIN+HELD-STEPS)*BATCH]
    flips = (torch.rand(len(indices),generator=gen)<.5).tolist()
    images = crop_images(data,names,indices,flips)
    with (OUT/'extra-images.pt').open('xb') as f:
        torch.save(images,f)
    _, draws = stream_draws(TRAIN+HELD)
    for i, row in enumerate(draws[:STEPS]):
        if any(base['batches'][i][k] != v for k,v in row.items()):
            raise ValueError('The E7c prefix differs from E7a and E7b')
    for j, row in enumerate(draws[STEPS:]):
        sl = slice(j*BATCH,(j+1)*BATCH)
        row.update(batch=j+STEPS+1, images=digest_tensor(images[sl]), indices=indices[sl],
                   flips=flips[sl], split='update' if j+STEPS<TRAIN else 'held-out')
    publish(OUT/'stream-extended.json',dict(prefix_sha256=file_hash(OUT/'stream.json'),
            batches=draws[STEPS:], extra_images_file_sha256=file_hash(OUT/'extra-images.pt'),
            image_seed=1, recipe_rng_seed=0))


class PairedStream(Stream):
    def __init__(self):
        super().__init__()
        manifest = read(OUT/'stream-extended.json')
        if manifest['prefix_sha256']!=self.sha:
            raise ValueError('Stream prefix hash mismatch')
        extra = torch.load(OUT/'extra-images.pt',mmap=True,weights_only=True)
        self.images = torch.cat([self.images,extra])
        self.rows += manifest['batches']
        self.states, draws = stream_draws(TRAIN+HELD)
        used = set(read(OUT/'stream.json')['held_indices'])
        for i,(row,draw) in enumerate(zip(self.rows,draws,strict=True)):
            ids = set(row['indices'])
            if (used & ids or len(ids)!=BATCH or any(row[k]!=v for k,v in draw.items())
                    or digest_tensor(self.batch(i)[0])!=row['images']):
                raise ValueError(f'E7c image or random draw mismatch at batch {i+1}')
            used |= ids
        self.extended_sha = file_hash(OUT/'stream-extended.json')


@torch.no_grad()
def geometry(epoch):
    started = time.monotonic()
    model,_,_,_ = restore('R1',epoch)
    gen = torch.Generator(device='cuda').manual_seed(0)
    rows = []
    for b,block in enumerate(model.net.blocks):
        m = block.mlp
        a1,a2 = linear_maps(m)
        for side,a,w in [('input',a1,m.input_proj.weight.double()),
                         ('output',a2.T,m.output_proj.weight.double().T)]:
            for i in range(20):
                g = torch.randn(w.shape,dtype=torch.float64,device='cuda',generator=gen)
                rows.append(dict(block=b,side=side,draw=i+1,**factors(a,w,g)))
    p = path_for('R1',epoch)
    seconds = time.monotonic()-started
    publish(OUT/'cells'/f'g-R1-{epoch}.json',dict(kind='g',model='R1',epoch=epoch,
            checkpoint=str(p),checkpoint_sha256=file_hash(p),seed=0,rows=rows,elapsed_s=seconds,
            gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID']))
    print(f'geometry {epoch}: {seconds:.2f}s', flush=True)


@torch.no_grad()
def initial_gap(model, stream, modules):
    """Largest relative norm per image on propagated FFN outputs and velocity."""
    from models import replaced
    model.eval()
    peaks = torch.zeros(13,device='cuda',dtype=torch.float64)
    def outputs(z,ts,labels):
        values = []
        hooks = [b.mlp.register_forward_hook(lambda m, args, out: values.append(out))
                 for b in model.net.blocks]
        try:
            pred = model.net(z,ts.flatten(),torch.full_like(labels,model.num_classes))
            values.append((pred-z)/(1-ts).clamp_min(model.t_eps))
        finally:
            for h in hooks:
                h.remove()
        return values
    with strict_fp32():
        for t in TIMES:
            for batch in batches(stream.bank,t,count=BATCH,batch=32):
                before = outputs(*batch)
                with replaced(model,modules):
                    after = outputs(*batch)
                for j,(a,b) in enumerate(zip(before,after,strict=True)):
                    x,y = a.double().flatten(1),b.double().flatten(1)
                    rel = torch.linalg.vector_norm(y-x,dim=1)/torch.linalg.vector_norm(x,dim=1)
                    peaks[j] = torch.maximum(peaks[j],rel.amax())
    return peaks.tolist()


def fresh_model(epoch,arm,stream):
    m, restored_opt, args, _ = restore('R1',epoch)
    del restored_opt
    gap = None
    if arm != 'F':
        with torch.no_grad(),strict_fp32():
            modules = collapse(m)
            if arm == 'D1':
                gap = initial_gap(m,stream,modules)
            for block,seq in zip(m.net.blocks,modules,strict=True):
                ffn = block.mlp
                ffn.input_proj.weight.copy_(seq[0].weight)
                ffn.output_proj.weight.copy_(seq[2].weight)
                ffn.ode1 = nn.Identity()
                ffn.ode2 = nn.Identity()
        args.ffn = {'D1':'mlp','D2':'mlp_init_2x','D4':'mlp_init_4x'}[arm]
    # Fresh shadows do not enter any forward, gradient or readout.
    m.ema_params1 = [p.detach().clone() for p in m.parameters()]
    m.ema_params2 = [p.detach().clone() for p in m.parameters()]
    opt = torch.optim.AdamW(ffn_param_groups(m,args.ffn,args.weight_decay), lr=args.lr,betas=(.9,.95))
    if opt.state:
        raise ValueError('Fresh AdamW already has moments')
    identities = [digest_tensor(p) for b in m.net.blocks for p in b.mlp.parameters()]
    return m,opt,args,gap,identities


@torch.no_grad()
def held_losses(model,stream):
    # Use the training loss, including unconditional labels and recipe precision.
    model.train()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return [recipe_loss(model,stream,i).item() for i in range(TRAIN,TRAIN+HELD)]


def run_paired(epoch,arm,stream):
    started = time.monotonic()
    m,opt,args,gap,initial = fresh_model(epoch,arm,stream)
    before = held_losses(m,stream)
    data = capture(m,stream)
    rows,losses = [],[]
    for i in range(TRAIN):
        losses.append(update(m,opt,args,epoch,stream,i))
        if i+1 in (1,8,50):
            readouts(m,data,i+1,rows)
    after = held_losses(m,stream)
    steps = {int(state['step']) for state in opt.state.values()}
    if steps != {TRAIN}:
        raise ValueError(f'Unexpected AdamW ages {steps}')
    p = path_for('R1',epoch)
    digest = file_hash(p)
    seconds = time.monotonic()-started
    publish(OUT/'cells'/f'c-{arm}-{epoch}.json',dict(kind='c',model=arm,epoch=epoch,
            checkpoint=str(p),checkpoint_sha256=digest,initial_ffn_hashes=initial,
            initial_max_per_image_ffn_and_velocity=gap,held_before=before,held_after=after,
            group_lrs=[g['lr'] for g in opt.param_groups],final_adamw_age=TRAIN,
            stream_sha256=stream.sha,extended_sha256=stream.extended_sha,rows=rows,losses=losses,
            elapsed_s=seconds,gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID']))
    print(f'paired {arm} {epoch}: {seconds:.2f}s',flush=True)


def main(mode):
    if 'H200' not in torch.cuda.get_device_name() or torch.cuda.device_count()!=1:
        raise ValueError('One H200 required')
    torch._dynamo.config.disable = True
    torch.backends.cudnn.benchmark = True
    if mode == 'paired-probe':
        prepare_extension()
        stream = PairedStream()
        geometry(20)
        for arm in ('F','D1'):
            run_paired(20,arm,stream)
    else:
        plan = read(OUT/'budget.json')
        if max(plan['projection_hours'],plan['wall_cap_hours'])>4:
            raise ValueError('GPU-hour cap')
        tasks = plan['jobs'][mode]['tasks']
        stream = PairedStream() if any(k=='c' for k,_,_ in tasks) else Stream()
        for k,arm,epoch in tasks:
            if k=='c':
                run_paired(epoch,arm,stream)
            elif k=='g':
                geometry(epoch)
            else:
                run_cell(k,arm,epoch,stream)


if __name__=='__main__':
    main(sys.argv[1])
