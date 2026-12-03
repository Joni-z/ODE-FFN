"""Resolve the numbered full checkpoints and reproduce main_jit's live resume."""
import numpy as np
import torch

from common import ARMS, run_dir
from denoiser import Denoiser
from main_jit import check_resume_ffn
from util.celeba_ablation import HISTORICAL, N1, OVERPARAM, RUNS, STUDIES
from util.misc import ffn_param_groups

ARMS = {**ARMS, 'native':'swiglu', 'K8':'isru_d', 'R4':'swiglu_narrow', 'M4':'midpoint',
        'N1':'mlp', 'N1i':'mlp_init', 'N1i-2x':'mlp_init_2x', 'N1i-4x':'mlp_init_4x'}
# These missing milestones were never saved (native) or the run stopped before 160.
ABSENT = {('native',20), ('native',60), ('T2',160), ('N1i',160), ('N1i-2x',160)}


def path_for(label, epoch):
    if label == 'native':
        root = RUNS / HISTORICAL['swiglu']
    elif label == 'K8':
        root = RUNS / HISTORICAL['isru_d'].replace('-k1-', '-k8-')
    elif label == 'M4':
        root = RUNS / ('20261122-midpoint4-w1200-s0' if epoch < 100 else '20261123-midpoint4-detached-s0')
    elif label == 'R4':
        root = RUNS / STUDIES['ablation'].run_name(ARMS[label])
    elif label.startswith('N1'):
        root = RUNS / (N1 if label == 'N1' else OVERPARAM).run_name(ARMS[label])
    else:
        root = run_dir(label)
    return root / f'checkpoint-{epoch:04d}.pth'


def inventory():
    cells, missing = [], []
    for model in ARMS:
        for epoch in (20, 60, 100, 160):
            p = path_for(model, epoch)
            if p.is_file():
                cells.append([model, epoch])
            elif (model, epoch) in ABSENT or (model, epoch) == ('N1i-4x', 160):
                missing.append(dict(model=model, epoch=epoch, path=str(p)))
            else:
                raise FileNotFoundError(p)
    for epoch in range(20, 161, 20):
        if not path_for('R1', epoch).is_file():
            raise FileNotFoundError(path_for('R1', epoch))
    return dict(b=cells, a=list(range(20,161,20)), absent=missing)


def restore(label, epoch):
    path = path_for(label, epoch)
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    args = ck['args']
    args.ode_hidden_dim = getattr(args, 'ode_hidden_dim', 0)
    check_resume_ffn(ck, args)
    required = dict(ffn=ARMS[label], seed=0, model='JiT-B/16', dataset='celeba',
                    img_size=128, batch_size=256, lr=5e-5, blr=5e-5, lr_schedule='constant',
                    warmup_epochs=5, weight_decay=0., P_mean=-.8, P_std=.8, noise_scale=.5,
                    class_num=1, label_drop_prob=1., proj_dropout=0., attn_dropout=0.,
                    ema_decay1=.9999, ema_decay2=.9996)
    if label in ('K1','K8'):
        required['ode_order'] = int(label[1:])
    for k,v in required.items():
        if getattr(args,k) != v:
            raise ValueError(f'{path}: {k}={getattr(args,k)} expected {v}')
    if ck['epoch']+1 != epoch:
        raise ValueError(f'Wrong epoch in {path}')
    model = Denoiser(args).cuda()
    model.load_state_dict(ck['model'], strict=True)
    for i in (1,2):
        values = [ck[f'model_ema{i}'][k].cuda() for k,_ in model.named_parameters()]
        setattr(model,f'ema_params{i}',values)
    groups = ffn_param_groups(model, args.ffn, args.weight_decay)
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(.9,.95))
    opt.load_state_dict(ck['optimizer'])
    opt_state = opt.state_dict()
    if opt_state['param_groups'] != ck['optimizer']['param_groups']:
        raise ValueError('AdamW groups differ after restore')
    info = []
    names = {id(p):n for n,p in model.named_parameters()}
    for g in opt.param_groups:
        scale = g.get('lr_scale',1)
        group_names = [names[id(p)] for p in g['params']]
        if g['lr'] != scale*args.lr:
            raise ValueError('Restored group learning rate differs from recipe')
        steps = {int(opt.state[p]['step']) for p in g['params']}
        if steps != {635*epoch}:
            raise ValueError(f'{label} {epoch}: unexpected AdamW update counts: {steps}')
        info.append(dict(names=group_names, lr=g['lr'], scale=scale, step=steps.pop(),
                         betas=list(g['betas']), eps=g['eps'], weight_decay=g['weight_decay']))
    expected_scales = {'N1i-2x':[1,1,2], 'N1i-4x':[1,1,4]}.get(label, [1,1])
    if [g['scale'] for g in info] != expected_scales:
        raise ValueError('Wrong FFN learning-rate groups')
    rng = ck['rng_state']
    torch.set_rng_state(rng['torch'])
    np.random.set_state(rng['numpy'])
    torch.cuda.set_rng_state_all(rng['cuda'])
    return model, opt, args, info
