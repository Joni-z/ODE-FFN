"""M0 native replay, architecture invariants, and bounded CUDA timings."""
import argparse
import copy
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('M0_NATIVE_SOURCE', str(ROOT)))
from denoiser import Denoiser
from main_jit import get_args_parser

BASELINE = '17b61a56af1174120e06cd01e25266625c277ce4'


def fingerprint(items):
    h = hashlib.sha256()
    for name, tensor in items:
        h.update(name.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def native_probe():
    args = get_args_parser().parse_args(['--ffn', 'swiglu', '--model', 'JiT-B/16', '--class_num', '1',
                                         '--img_size', '128', '--label_drop_prob', '1', '--noise_scale', '0.5'])
    torch.manual_seed(0)
    model = Denoiser(args)
    state = fingerprint(model.state_dict().items())
    x = torch.randn(2, 3, 128, 128)
    loss = model(x, torch.zeros(2, dtype=torch.long))
    loss.backward()
    grads = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
    assert all(g is not None for _, g in grads) and any(torch.count_nonzero(g) for _, g in grads)
    return dict(state_sha256=state, loss=loss.item(), gradients_sha256=fingerprint(grads), gradients=len(grads))


def historical_replay():
    # Export the recorded Python sources into an isolated import path. A fresh interpreter
    # prevents the current denoiser or JiT registry from resolving historical imports.
    files = subprocess.check_output(['git','ls-tree','-r','--name-only',BASELINE], text=True).splitlines()
    with tempfile.TemporaryDirectory() as folder:
        ref = Path(folder)
        for name in files:
            if name.endswith('.py') and ('/' not in name or name.startswith('util/')):
                target = ref / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(subprocess.check_output(['git','show', f'{BASELINE}:{name}']))
        raw = subprocess.check_output([sys.executable, '-B', __file__, '--native-probe'],
                                     env=dict(os.environ, M0_NATIVE_SOURCE=folder), text=True)
    recorded = json.loads(raw.splitlines()[-1])
    assert native_probe() == recorded, 'Historical native path mismatch'
    return recorded


def cpu():
    from ffn import ISRU_DLayer, LinearLayer
    from main_jit import check_resume_ffn
    from model_jit import SwiGLUFFN
    from util.celeba_ablation import ARMS, COUNTS, recipe
    from util.ablation_proof import source_hashes
    native = historical_replay()
    print('1 PASS baseline', BASELINE, json.dumps(native), flush=True)
    models = {}
    for arm in ('swiglu', 'isru_d', *ARMS):
        torch.manual_seed(0)
        model = Denoiser(recipe(arm))
        state = model.state_dict()
        rng = torch.get_rng_state()
        models[arm] = dict(total=sum(p.numel() for p in model.parameters()),
                           backbone=fingerprint((n,p) for n,p in state.items() if '.mlp.' not in n),
                           mlp=fingerprint((n,p) for n,p in state.items() if '.mlp.' in n),
                           rng=fingerprint([('cpu',rng)]))
        assert len(model.net.blocks) == 12
        if arm == 'swiglu_narrow':
            torch.set_rng_state(rng)  # replay the fork, beginning just after the native constructor
            for block in model.net.blocks:
                ref = SwiGLUFFN(768, 1800)
                assert block.mlp.ffn_dropout.p == ref.ffn_dropout.p
                for name in ('w12', 'w3'):
                    proj, expected = getattr(block.mlp, name), getattr(ref, name)
                    torch.nn.init.xavier_uniform_(expected.weight)
                    assert torch.equal(proj.weight, expected.weight)
                    assert not torch.count_nonzero(proj.bias)
        del model, state
    assert models['linear_shell'] == models['isru_d']
    torch.manual_seed(0)
    layer = LinearLayer(23)
    other = ISRU_DLayer(23, orders=1)
    other.load_state_dict(layer.state_dict())
    x = torch.randn(2,5,23)
    with patch('ffn.torch.rsqrt', side_effect=torch.ones_like):
        assert torch.equal(layer(x), other(x))
    print('2 PASS all 12 R1/K1 blocks, backbone, RNG and unit-diagonal forward', flush=True)
    for arm, count in COUNTS.items():
        assert models[arm]['total'] == count
        for key in ('backbone','rng'):
            assert models[arm][key] == models['swiglu'][key]
    print('3 PASS R4 Xavier replay, zero biases, native backbone/RNG and counts',
          {arm: models[arm]['total'] for arm in COUNTS}, flush=True)
    for arm in ARMS:
        cfg = recipe(arm)
        check_resume_ffn({'args': cfg}, cfg)
        for key, val in [('ffn', 'swiglu'), ('ode_hidden_dim', 0)]:
            wrong = copy.copy(cfg)
            setattr(wrong, key, val)
            try:
                check_resume_ffn({'args': wrong}, cfg)
            except ValueError:
                continue
            raise AssertionError((arm, key))
    print('6 PASS R1/R4 reject wrong FFN and wrong width', flush=True)
    return dict(status='PASS', reference_commit=BASELINE, native=native,
                models=models, source_sha256=source_hashes(ROOT))


def cuda(arm, data, study_name='ablation', hidden_probe=None):
    from functools import partial
    from torchvision import transforms
    from util import misc
    from util.ablation_proof import source_hashes
    from util.celeba_ablation import recipe, STUDIES
    counts = STUDIES[study_name].counts
    from util.crop import center_crop_arr
    from util.datasets import celeba_train
    from util.midpoint_eval import UnconditionalHeunEMA, speed
    cfg = recipe(arm)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    ds = celeba_train(data, transforms.Compose([transforms.Lambda(partial(center_crop_arr, image_size=128)),
                                               transforms.PILToTensor()]))
    images = torch.stack([ds[i][0] for i in range(256)]).cuda().float().div_(127.5).sub_(1)
    labels = torch.zeros(256, device='cuda', dtype=torch.long)
    model = UnconditionalHeunEMA(cfg).cuda()
    # This subclass changes only the sampling method, and inherits the training forward.
    assert sum(p.numel() for p in model.parameters()) == counts[arm]
    model.ema_params1 = copy.deepcopy(list(model.parameters()))
    model.ema_params2 = copy.deepcopy(list(model.parameters()))
    optimizer = torch.optim.AdamW(misc.ffn_param_groups(model, arm, 0), lr=5e-5, betas=(.9,.95))
    # steplr is unscreened but probes its post-warmup rates (up to 6e-4) for finite loss.
    traced = study_name in ('n1', 'steplr') or STUDIES[study_name].screen_gate_gpu_hours
    if study_name == 'steplr' or STUDIES[study_name].screen_gate_gpu_hours:
        from util.lr_sched import adjust_learning_rate
        cfg.lr = cfg.blr * cfg.batch_size / 256
        adjust_learning_rate(optimizer, cfg.warmup_epochs, cfg)
    group_lrs = [dict(lr=g['lr'], lr_scale=g.get('lr_scale', 1), tensors=len(g['params']))
                 for g in optimizer.param_groups]
    steps = []
    losses = []
    if hidden_probe is not None:
        hidden_probe.attach(model.net.blocks)
    torch.cuda.reset_peak_memory_stats()
    for i in range(8):
        torch.cuda.synchronize()
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(images, labels)
        if traced:
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite {arm} preflight loss at update {i + 1}')
            losses.append(loss.item())
        if hidden_probe is not None:
            hidden_probe.record_loss(loss)
        loss.backward()
        optimizer.step()
        model.update_ema()
        torch.cuda.synchronize()
        steps.append(time.monotonic()-start)
        assert torch.isfinite(loss)
    peak = torch.cuda.max_memory_allocated()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    del optimizer
    diagnostics = hidden_probe.finish() if hidden_probe is not None else {}
    if traced:
        diagnostics['losses'] = losses
    if study_name == 'steplr':
        diagnostics['group_lrs'] = group_lrs
    model.eval()
    measured = speed(model, 256, 0, torch.device('cuda'))
    return dict(**diagnostics, status='PASS', arm=arm, job_id=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, optimizer_steps=len(steps), batch=256, params=counts[arm],
                step_seconds=steps, steady_step_seconds=statistics.median(steps[3:]), peak_training_bytes=peak,
                sampler=measured, peak_bytes=torch.cuda.max_memory_allocated(), source_sha256=source_hashes(ROOT, study_name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--arm', choices=('linear_shell','swiglu_narrow','swiglu'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--native-probe', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.native_probe:
        print(json.dumps(native_probe()))
    else:
        result = cpu() if args.device == 'cpu' else cuda(args.arm, args.data)
        if args.output:
            from util.midpoint_eval import atomic_json
            atomic_json(args.output, result)
        print('M0', args.device, args.arm or '', result['status'], flush=True)
