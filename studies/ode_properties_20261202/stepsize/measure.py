"""E7a minibatch sign-step sensitivity and E7b discarded AdamW updates."""
import os
import sys
import time

import torch
from bank import batches
from common import TIMES, file_hash, publish, read
from engine_jit import train_one_epoch
from generative import digest_tensor
from models import collapse, linear_maps, replaced
from precision import strict_fp32
from util.lr_sched import adjust_learning_rate

from checkpoints import inventory, path_for, restore
from inputs import BATCH, OUT, STEPS, Stream, prepare


def factors(a, w, g):
    dw, dp = a.T @ g, g @ w.T
    return dict(g_l1=g.abs().sum().item(), w_grad_l1=dw.abs().sum().item(),
                p_grad_l1=dp.abs().sum().item(), g_zero=int((g==0).sum()),
                w_grad_zero=int((dw==0).sum()), p_grad_zero=int((dp==0).sum()),
                g_entries=g.numel(), w_entries=dw.numel(), p_entries=dp.numel())


def sign_check():
    gen = torch.Generator().manual_seed(0)
    def draw(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.float64)
    rows = []
    for side in ('input','output'):
        a, w, target = torch.eye(5)+.3*draw(5,5), draw(5,3), draw(5,3)
        if side == 'output':
            w, target = w.T.contiguous(), target.T.contiguous()
        def loss(v):
            return .5*(v-target).square().sum()
        a.requires_grad_()
        w.requires_grad_()
        v = a@w if side=='input' else w@a
        g, dw, da = torch.autograd.grad(loss(v), (v,w,a))
        raw = factors(a,w,g) if side=='input' else factors(a.T,w.T,g.T)
        prediction = (raw['p_grad_l1']+raw['w_grad_l1'])/raw['g_l1']
        eta = 1e-5
        def stepped(h):
            aa, ww = a-h*da.sign(), w-h*dw.sign()
            return loss(aa@ww if side=='input' else ww@aa)
        direct = (loss(v-eta*g.sign())-loss(v+eta*g.sign())).item()/(2*eta)
        factored = (stepped(eta)-stepped(-eta)).item()/(2*eta)
        gap = abs(factored/direct-prediction)
        if gap > 1e-8:
            raise ValueError('Central sign-step difference disagrees with κ')
        rows.append(dict(side=side, eta=eta, direct_slope=direct, factored_slope=factored,
                         predicted=prediction, absolute_error=gap, **raw))
    return rows


def recipe_loss(model, stream, i):
    x, labels = stream.batch(i)
    x = x.cuda().float().div_(255)*2.-1.
    torch.cuda.set_rng_state(stream.states[i])
    loss = model(x, labels.cuda())
    if digest_tensor(torch.cuda.get_rng_state()) != stream.rows[i]['rng_after']:
        raise ValueError('Native forward did not consume the registered recipe draws')
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss')
    return loss


def update(model, opt, args, epoch, stream, i):
    model.train()
    adjust_learning_rate(opt, epoch+i/635., args)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = recipe_loss(model, stream, i)
    opt.zero_grad()
    loss.backward()
    opt.step()
    model.update_ema()
    return loss.item()


def one_step_check(stream):
    label, epoch = 'N1i-2x', 60
    model, opt, args, groups = restore(label, epoch)
    loss = update(model,opt,args,epoch,stream,0)
    ref, ref_opt, ref_args, _ = restore(label,epoch)
    # The trainer's optional progress writer would otherwise write to the original run.
    ref_args.max_train_seconds = 0
    torch.cuda.set_rng_state(stream.states[0])
    stats = train_one_epoch(ref,ref,[stream.batch(0)],ref_opt,torch.device('cuda'),epoch,args=ref_args)
    pairs = list(zip(model.state_dict().values(), ref.state_dict().values(), strict=True))
    pairs += list(zip(model.ema_params1, ref.ema_params1, strict=True))
    pairs += list(zip(model.ema_params2, ref.ema_params2, strict=True))
    left, right = opt.state_dict(), ref_opt.state_dict()
    if left['state'].keys() != right['state'].keys() or left['param_groups'] != right['param_groups']:
        raise ValueError('Real trainer optimizer groups or state keys differ')
    for k,v in left['state'].items():
        if v.keys() != right['state'][k].keys():
            raise ValueError('Real trainer optimizer state slots differ')
        pairs.extend((x, right['state'][k][slot]) for slot,x in v.items())
    exact = sum(torch.equal(p,q) for p,q in pairs)
    result = dict(model=label, epoch=epoch, checkpoint_sha256=file_hash(path_for(label,epoch)),
                  candidate_loss=loss, training_code_loss=stats['loss'], compared=len(pairs), exact=exact,
                  group_lrs=[g['lr'] for g in groups], rng_after=digest_tensor(torch.cuda.get_rng_state()))
    publish(OUT/'one-step.json', result)
    if exact != len(pairs) or loss != stats['loss'] or result['rng_after'] != stream.rows[0]['rng_after']:
        raise ValueError(f'REQUIREMENT 1 FAILED: {result}')
    print('Exact real training update:', result, flush=True)


@torch.no_grad()
def capture(model, stream):
    """Keep each original x and FFN(x) on host, preserving chunk shape for replay."""
    model.eval()
    data = {t:[[] for _ in model.net.blocks] for t in TIMES}
    with strict_fp32():
        for t in TIMES:
            def capture_block(b):
                def hook(module, inputs, output):
                    if inputs[0].dtype != torch.float32 or output.dtype != torch.float32:
                        raise ValueError('Readout must be strict float32')
                    data[t][b].append((inputs[0].cpu(), output.cpu()))
                return hook
            hooks = [block.mlp.register_forward_hook(capture_block(b)) for b,block in enumerate(model.net.blocks)]
            try:
                for z, ts, labels in batches(stream.bank,t,count=BATCH,batch=32):
                    model.net(z, ts.flatten(), torch.full_like(labels,model.num_classes))
            finally:
                for h in hooks:
                    h.remove()
    return data


@torch.no_grad()
def readouts(model, data, n, rows):
    model.eval()
    with strict_fp32():
        for t, blocks in data.items():
            for b, chunks in enumerate(blocks):
                energy = torch.zeros(2, device='cuda', dtype=torch.float64)
                tokens = 0
                for x, before in chunks:
                    before = before.cuda().double()
                    after = model.net.blocks[b].mlp(x.cuda()).double()
                    energy[0] += before.square().sum()
                    energy[1] += (after-before).square().sum()
                    tokens += x.shape[0]*x.shape[1]
                base, diff = energy.tolist()
                if base <= 0 or not torch.isfinite(energy).all():
                    raise ValueError('Undefined FFN change')
                rows.append(dict(step=n, block=b, time=t, tokens=tokens, base_sq=base, delta_sq=diff))


def measure_b(model,opt,args,epoch,stream):
    data = capture(model,stream)
    losses, rows = [], []
    for i in range(STEPS):
        losses.append(update(model,opt,args,epoch,stream,i))
        if i+1 in (1,8):
            readouts(model,data,i+1,rows)
    return rows, losses


def measure_a(model,stream):
    model.train().requires_grad_(False)
    rows, losses = [], []
    with strict_fp32():
        blocks = list(model.net.blocks)
        native = [b.mlp for b in blocks]
        maps = [linear_maps(mlp) for mlp in native]
        mods = [m.requires_grad_() for m in collapse(model)]
        with replaced(model,mods):
            for i in range(STEPS):
                model.zero_grad(set_to_none=True)
                loss = recipe_loss(model,stream,i)
                losses.append(loss.item())
                loss.backward()
                for b,(mlp,mod,(a1,a2)) in enumerate(zip(native,mods,maps,strict=True)):
                    for side,(a,w,g) in (
                        ('input',(a1,mlp.input_proj.weight.double(),mod[0].weight.grad.double())),
                        ('output',(a2.T,mlp.output_proj.weight.double().T,mod[2].weight.grad.double().T))):
                        r = factors(a,w,g)
                        if r['g_l1'] <= 0:
                            raise ValueError('Undefined κ')
                        rows.append(dict(batch=i+1,block=b,side=side,**r))
    return rows, losses


def run_cell(kind,label,epoch,stream):
    started = time.monotonic()
    path = path_for(label,epoch)
    digest = file_hash(path)
    model,opt,args,groups = restore(label,epoch)
    restored = time.monotonic()
    if kind == 'a':
        rows,losses = measure_a(model,stream)
    else:
        rows,losses = measure_b(model,opt,args,epoch,stream)
    torch.cuda.synchronize()
    seconds = time.monotonic()-started
    dest = OUT/'cells'/f'{kind}-{label}-{epoch}.json'
    publish(dest,dict(kind=kind, model=label, epoch=epoch, checkpoint=str(path),
            checkpoint_sha256=digest, stream_sha256=stream.sha, job=os.environ['SLURM_JOB_ID'],
            gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__), groups=groups,
            losses=losses, rows=rows, elapsed_s=seconds, restore_hash_s=restored-started))
    print(dest.name, f'{seconds:.2f}s', flush=True)


def main(mode):
    if 'H200' not in torch.cuda.get_device_name() or torch.cuda.device_count()!=1:
        raise ValueError('E7 requires one H200')
    torch._dynamo.config.disable = True
    torch.backends.cudnn.benchmark = True
    if mode != 'probe':
        raise ValueError('Use paired.py for the calibrated measurements')
    publish(OUT/'inventory.json', inventory())
    publish(OUT/'sign.json',sign_check())
    prepare()
    stream = Stream()
    one_step_check(stream)
    for task in [('b','N1i-2x',60), ('b','K8',20), ('b','M4',20), ('a','R1',20)]:
        run_cell(*task,stream)


if __name__ == '__main__':
    main(sys.argv[1])
