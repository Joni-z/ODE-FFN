"""Restricted K1 operators, legacy replay and the bounded width-study CUDA probe."""
import argparse
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import TestCase

import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = 'c21d127ae6be6c2a2791c7159f7335dea2c149e9'
sys.path.insert(0, os.environ.get('M0_NATIVE_SOURCE', str(ROOT)))
from check_celeba_ablation import fingerprint
from denoiser import Denoiser
from util.celeba_ablation import recipe

CASES = [('swiglu', 8), ('isru_d', 1), ('isru_d', 8), ('midpoint', 8),
         ('linear_shell', 8), ('swiglu_narrow', 8)]


def replay_one(arm, order, *, groups=False):
    cfg = recipe(arm)
    cfg.ode_order = order
    torch.manual_seed(0)
    model = Denoiser(cfg)
    row = dict(state_sha256=fingerprint(model.state_dict().items()))
    if groups:
        from util import misc
        group_list = (misc.ffn_param_groups(model, arm, cfg.weight_decay) if hasattr(misc, 'ffn_param_groups')
                      else misc.add_weight_decay(model, cfg.weight_decay))
        names = {id(p): n for n, p in model.named_parameters()}
        row['optimizer_groups'] = [dict(names=[names[id(p)] for p in g['params']],
                                        options={k: v for k, v in g.items() if k != 'params'}) for g in group_list]
    x = torch.randn(1, 3, 128, 128)
    labels = torch.zeros(1, dtype=torch.long)
    for phase in ('initial', 'active'):
        if phase == 'active':
            # The zero-initialized output head masks the FFN gradients at step zero.
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if 'adaLN_modulation' in name or 'final_layer.linear' in name:
                        p.normal_(0, .02)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(91)
        loss = model(x, labels)
        loss.backward()
        grads = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
        assert all(g is not None for _, g in grads) and torch.isfinite(loss)
        if phase == 'active':
            assert all(g.abs().max() > 0 for n, g in grads if '.mlp.' in n)
        row[phase] = dict(loss=loss.item(), gradients_sha256=fingerprint(grads), count=len(grads))
    return row


def replay(base=BASE, cases=CASES, probe=__file__, *, groups=False):
    with tempfile.TemporaryDirectory() as tmp:
        names = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', base], text=True).splitlines()
        for name in names:
            if name.endswith('.py') and ('/' not in name or name.startswith('util/')):
                file = Path(tmp) / name
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(subprocess.check_output(['git', 'show', f'{base}:{name}']))
        out = subprocess.check_output([sys.executable, '-B', probe, '--legacy-probe'],
                                      env=dict(os.environ, M0_NATIVE_SOURCE=tmp), text=True)
    recorded = json.loads(out.splitlines()[-1])
    for arm, order in cases:
        key = f'{arm}-k{order}'
        actual = replay_one(arm, order, groups=groups)
        assert actual == recorded[key], (key, actual, recorded[key])
        print('5 PASS', key, 'initial/active loss and gradient digests', flush=True)
    return recorded


@torch.no_grad()
def restriction(arm, mlp, width):
    from ffn import ISRU_D
    # Test full registered width, materializing K1's dense operators in binary64.
    mlp = copy.deepcopy(mlp).double()
    ref = ISRU_D(768, orders=1, hidden_dim=width).double()
    ref.input_proj.load_state_dict(mlp.input_proj.state_dict())
    ref.output_proj.load_state_dict(mlp.output_proj.state_dict())
    for block, dense in zip((mlp.ode1, mlp.ode2), (ref.ode1, ref.ode2)):
        op = block.proj
        if arm == 'lowrank_flow':
            weight = op[1].weight @ op[0].weight
        elif arm == 'diag_flow':
            weight = torch.diag(op.p)
        else:
            weight = op.weight
        dense.proj.weight.copy_(weight)
    x = torch.randn(2, 4, 768, dtype=torch.float64)
    error = (mlp(x) - ref(x)).abs().max().item()
    assert error <= 1e-12, (arm, error)
    return error


def check_tying():
    from ffn import ISRU_D, SharedFlowFFN
    from util import misc
    # Exercise the real optimizer grouping, EMA update and training checkpoint writer
    # on a small shell. Production dimensions and all 12 blocks are checked separately.
    model = Denoiser.__new__(Denoiser)
    torch.nn.Module.__init__(model)
    model.net = SharedFlowFFN(7, 11).double()
    mlp = model.net
    p = mlp.ode1.proj.weight
    assert p is mlp.ode2.proj.weight
    assert len([k for k in mlp.state_dict() if 'ode' in k]) == 1
    separate = ISRU_D(7, orders=1, hidden_dim=11).double()
    separate.load_state_dict(dict(mlp.state_dict(), **{'ode2.proj.weight': p}))
    x = torch.randn(2, 3, 7, dtype=torch.float64)
    upstream = torch.randn_like(x)
    mlp(x).backward(upstream)
    separate(x).backward(upstream)
    g1, g2 = [layer.proj.weight.grad for layer in (separate.ode1, separate.ode2)]
    assert g1.norm() > 0 and g2.norm() > 0
    torch.testing.assert_close(p.grad, g1 + g2, rtol=1e-13, atol=1e-14)
    opt = torch.optim.AdamW(misc.add_weight_decay(model, 0), lr=.001)
    assert sum(v is p for group in opt.param_groups for v in group['params']) == 1
    model.ema_decay1, model.ema_decay2 = .9999, .9996
    model.ema_params1 = [v.detach().clone() for v in model.parameters()]
    model.ema_params2 = copy.deepcopy(model.ema_params1)
    initial = p.detach().clone()
    opt.step()
    assert not torch.equal(p, initial)
    model.update_ema()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = recipe('shared_flow')
        cfg.output_dir = tmp
        misc.save_model(cfg, model, opt, epoch=0)
        checkpoint = torch.load(Path(tmp) / 'checkpoint-0.pth', weights_only=False)
        for field, decay in [('model', None), ('model_ema1', .9999), ('model_ema2', .9996)]:
            fresh = copy.deepcopy(model)
            fresh.load_state_dict(checkpoint[field], strict=True)
            expected = p if decay is None else initial.mul(decay).add(p, alpha=1 - decay)
            assert torch.equal(fresh.net.ode1.proj.weight, expected)
            assert fresh.net.ode2.proj.weight is fresh.net.ode1.proj.weight
    print('4 PASS one optimizer entry, both gradients, both EMAs, strict checkpoint reload', flush=True)


def cpu():
    from ffn import WIDTHS, replace_ffn
    from main_jit import check_resume_ffn
    from scripts.submit_celeba_ablation import schedule
    from util.ablation_proof import source_hashes
    from util.celeba_ablation import WIDTH
    from util.misc import save_operators
    legacy = replay()
    check_tying()
    baseline = None
    rows = {}
    for arm in ('swiglu', *WIDTH.arms):
        cfg = recipe(arm)
        torch.manual_seed(0)
        model = Denoiser(cfg)
        backbone = fingerprint((n, v) for n, v in model.state_dict().items() if '.mlp.' not in n)
        rng = fingerprint([('cpu', torch.get_rng_state())])
        if arm == 'swiglu':
            baseline = (backbone, rng)
            del model
            continue
        assert (backbone, rng) == baseline
        width = WIDTHS[arm]
        total = sum(p.numel() for p in model.parameters())
        assert total == WIDTH.counts[arm]
        per_block = 4723198 if arm == 'diag_flow' else 4718592
        assert len(model.net.blocks) == 12
        for block in model.net.blocks:
            mlp = block.mlp
            assert sum(p.numel() for p in mlp.parameters()) == per_block
            for linear in (mlp.input_proj, mlp.output_proj):
                assert linear.bias is None and linear.weight.abs().max() <= math.sqrt(6 / (768 + width))
            if arm == 'shared_flow':
                assert mlp.ode1.proj.weight is mlp.ode2.proj.weight
            for layer in (mlp.ode1, mlp.ode2):
                if arm == 'diag_flow':
                    assert layer.proj.p.shape == (width,) and layer.proj.p.abs().max() <= 1 / math.sqrt(width)
                else:
                    factors = list(layer.proj) if arm == 'lowrank_flow' else [layer.proj]
                    for m in factors:
                        assert m.bias is None and m.weight.abs().max() <= 1 / math.sqrt(m.in_features)
        error = restriction(arm, model.net.blocks[0].mlp, width)
        with tempfile.TemporaryDirectory() as tmp:
            cfg.output_dir = tmp
            file = Path(tmp) / 'operators-0000.pt'
            save_operators(cfg, model, 0)
            stamp = file.stat().st_mtime_ns
            expected = {k: v for k, v in model.named_parameters() if '.mlp.ode' in k}
            tensors = torch.load(file, weights_only=True)['operators']
            assert tensors.keys() == expected.keys() and all(torch.equal(v, expected[k]) for k, v in tensors.items())
            save_operators(cfg, model, 0)
            save_operators(cfg, model, 1)
            assert file.stat().st_mtime_ns == stamp and list(Path(tmp).iterdir()) == [file]
        for field, wrong in [('ffn', 'swiglu'), ('ode_hidden_dim', width - 1)]:
            other = copy.copy(cfg)
            setattr(other, field, wrong)
            with TestCase().assertRaises(ValueError):
                check_resume_ffn({'args': other}, cfg)
        check_resume_ffn({'args': cfg}, cfg)
        with TestCase().assertRaises(ValueError):
            replace_ffn(model.net, arm, 1, width - 1)
        rows[arm] = dict(params=total, params_per_block=per_block, max_abs_f64=error,
                         backbone_sha256=backbone, rng_sha256=rng, snapshot_tensors=len(tensors))
        print('1/2/3/6 PASS', arm, total, per_block, 'max_abs', error, flush=True)
        del model, mlp, block, expected, tensors
    jobs = list(schedule(WIDTH))
    assert len(jobs) == len({j[0] for j in jobs}) == 48
    for arm, slug in WIDTH.arms.items():
        rows_arm = [j for j in jobs if j[2] == arm]
        for i in range(8):
            train, fid = rows_arm[2*i:2*i+2]
            assert train[1] == (rows_arm[2*i-2][0] if i else None) and fid[1] == train[0]
            assert train[3:5] == ('train', 20*(i+1)) and fid[3:5] == ('fid', 20*(i+1))
            assert train[5].name == f'20261201-{slug}-s0' and fid[5] == train[5]/'fid'/f'epoch-{fid[4]:04d}'
    print('PASS width schedule: 24 train + 24 FID, dependencies and destinations', flush=True)
    return dict(status='PASS', reference_commit=BASE, legacy=legacy, arms=rows,
                source_sha256=source_hashes(ROOT, 'width'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--arm', choices=('shared_flow', 'lowrank_flow', 'diag_flow'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--legacy-probe', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        print(json.dumps({f'{a}-k{k}': replay_one(a, k) for a, k in CASES}))
    else:
        if args.device == 'cuda':
            from check_celeba_ablation import cuda
            result = cuda(args.arm, args.data, 'width')
        else:
            result = cpu()
        if args.output:
            from util.midpoint_eval import atomic_json
            atomic_json(args.output, result)
        print('WIDTH_M0', args.device, args.arm or '', result['status'], flush=True)
