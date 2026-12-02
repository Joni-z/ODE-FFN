"""Seed-zero, precision, optimizer and legacy checks for Addenda 6 and 7."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from check_celeba_n1 import CASES
from check_celeba_twin import initial_model
from check_celeba_width import ROOT, fingerprint, replay, replay_one

BASE = 'c5fe6e1067fb1f958c2066872625bafd20e9c846'
LEGACY = [*CASES, ('mlp', 8)]


def relative_inf(actual, ref):
    return (actual - ref).abs().max().item() / ref.abs().max().item()


@contextlib.contextmanager
def double_backbone():
    # JiT hardcodes fp32 in three places. Evaluate the same equations at binary64
    # only in this oracle; the ordinary float32 comparison uses the production path.
    from model_jit import TimestepEmbedder
    from util.model_util import RMSNorm

    def attention(q, k, v, dropout_p=0):
        assert dropout_p == 0
        return ((q @ k.transpose(-2, -1)) * (q.size(-1) ** -.5)).softmax(-1) @ v

    def norm(layer, x):
        return layer.weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + layer.variance_epsilon))

    def embedding(t, dim, max_period=10000):
        import math
        half = dim // 2
        assert dim == half * 2
        freq = (-math.log(max_period) * torch.arange(half, dtype=t.dtype) / half).exp()
        angle = t[:, None] * freq
        return torch.cat((angle.cos(), angle.sin()), dim=-1)

    with patch('model_jit.scaled_dot_product_attention', attention), patch.object(RMSNorm, 'forward', norm), \
            patch.object(TimestepEmbedder, 'timestep_embedding', staticmethod(embedding)):
        yield


def group_summary(model, arm):
    from util import lr_sched, misc
    from util.celeba_ablation import recipe
    cfg = recipe(arm)
    cfg.lr = cfg.blr * cfg.batch_size / 256
    groups = misc.ffn_param_groups(model, arm, cfg.weight_decay)
    opt = torch.optim.AdamW(groups, lr=cfg.lr, betas=(.9, .95))
    lr_sched.adjust_learning_rate(opt, cfg.warmup_epochs, cfg)
    names = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    flattened = [id(p) for g in groups for p in g['params']]
    assert len(flattened) == len(names) and set(flattened) == names.keys()
    return [dict(lr=g['lr'], scale=g.get('lr_scale', 1), decay=g['weight_decay'],
                 names=[names[id(p)] for p in g['params']]) for g in opt.param_groups]


@torch.no_grad()
def mlp_checks():
    parent, rng = initial_model('linear_shell')
    model, child_rng = initial_model('mlp_init')
    reference, reference_rng = initial_model('mlp')
    assert torch.equal(rng, child_rng) and torch.equal(rng, reference_rng)
    base_groups = group_summary(model, 'mlp_init')
    assert base_groups == group_summary(reference, 'mlp')
    del reference
    state, reference = model.state_dict(), parent.state_dict()
    shared = [k for k in state if '.mlp.' not in k]
    assert all(torch.equal(state[k], reference[k]) for k in shared)
    child_hash = fingerprint(state.items())
    del state, reference
    arms = {}
    for arm in ('mlp_init', 'mlp_init_2x', 'mlp_init_4x'):
        current, current_rng = (model, child_rng) if arm == 'mlp_init' else initial_model(arm)
        blocks = current.net.blocks
        total = sum(p.numel() for p in current.parameters())
        assert len(blocks) == 12 and total == 95_842_560
        assert all(sum(p.numel() for p in b.mlp.parameters()) == 1_843_200 for b in blocks)
        assert child_hash == fingerprint(current.state_dict().items()) and torch.equal(rng, current_rng)
        groups = group_summary(current, arm)
        scale = {'mlp_init': 1, 'mlp_init_2x': 2, 'mlp_init_4x': 4}[arm]
        targets = {f'net.blocks.{i}.mlp.{p}_proj.weight' for i in range(12) for p in ('input', 'output')}
        for g in groups:
            assert g['decay'] == 0 and g['lr'] == 5e-5 * g['scale']
            assert all(g['scale'] == (scale if n in targets else 1) for n in g['names'])
        arms[arm] = dict(params=total, params_per_block=1_843_200, state_sha256=child_hash,
                         groups=[{**g, 'names': len(g['names'])} for g in groups])
        del current, blocks
    g = torch.Generator().manual_seed(902)
    x = torch.randn(2, 7, 768, generator=g)
    z = torch.randn(2, 3, 128, 128, generator=g)
    t = torch.tensor([.25, .625])
    labels = torch.ones(2, dtype=torch.long)
    model.eval()
    parent.eval()
    active = {}
    for dtype, ctx in [(torch.float32, contextlib.nullcontext()), (torch.float64, double_backbone())]:
        model.to(dtype)
        parent.to(dtype)
        with ctx:
            error = max(relative_inf(b.mlp(x.to(dtype)), a.mlp(x.to(dtype)))
                        for a, b in zip(parent.net.blocks, model.net.blocks, strict=True))
            def velocity(m):
                return (m.net(z.to(dtype), t.to(dtype), labels) - z.to(dtype)) / (1 - t.to(dtype)[:, None, None, None])
            initial = relative_inf(velocity(model), velocity(parent))
            # At initialization JiT's zero head masks every FFN. Open both heads
            # and AdaLN identically to test velocity sensitivity with the FFNs fixed.
            old = {}
            generator = torch.Generator().manual_seed(903)
            for name, p in model.named_parameters():
                if 'adaLN_modulation' in name or 'final_layer.linear' in name:
                    other = parent.get_parameter(name)
                    assert torch.equal(p, other) and torch.count_nonzero(p) == 0
                    p.copy_(torch.randn(p.shape, generator=generator, dtype=torch.float32) * .02)
                    other.copy_(p)
                    old[name] = p
            ref = velocity(parent)
            opened = relative_inf(velocity(model), ref)
            for name, p in old.items():
                p.zero_()
                parent.get_parameter(name).zero_()
            assert initial == 0 and error < 2e-5 and opened < 2e-5
            active[str(dtype)] = dict(ffn_relative_inf_max_12_blocks=error, init_velocity_relative_inf=initial,
                                      opened_velocity_relative_inf=opened)
    # Independent unrounded fp64 oracle separates algebraic equality from storage rounding.
    exact = 0
    for block in parent.net.blocks:
        layer = block.mlp
        identity = torch.eye(1200, dtype=torch.float64)
        win = (identity + layer.ode1.proj.weight) @ layer.input_proj.weight
        wout = layer.output_proj.weight @ (identity + layer.ode2.proj.weight)
        reference = layer(x.double())
        exact = max(exact, relative_inf(F.linear(F.silu(F.linear(x.double(), win)), wout), reference))
    assert exact < 1e-12
    return arms, dict(unrounded_ffn_max_relative_inf_f64=exact, shared_backbone_tensors=len(shared), rng_sha256=fingerprint([('cpu', rng)]),
                      versus_r1=active, n1_grouping_equal=True)


@torch.no_grad()
def n2_check():
    model, rng = initial_model('swiglu_linear')
    native, expected_rng = initial_model('swiglu')
    assert torch.equal(rng, expected_rng)
    state = model.state_dict()
    original = native.state_dict()
    assert all(torch.equal(v, state[k]) for k, v in original.items())
    assert set(state) - set(original) == {f'net.blocks.{i}.mlp.flow.proj.weight' for i in range(12)}
    native_count = len(original)
    del state, original, native
    total = sum(p.numel() for p in model.parameters())
    assert total == 180_737_280 and len(model.net.blocks) == 12
    errors = {}
    x = torch.randn(2, 7, 768, generator=torch.Generator().manual_seed(904))
    for dtype in (torch.float32, torch.float64):
        maximum = 0
        for block in model.net.blocks:
            layer = block.mlp.to(dtype)
            assert sum(p.numel() for p in layer.parameters()) == 8_917_760
            assert layer.flow.proj.weight.shape == (2048, 2048) and layer.flow.proj.bias is None
            collapsed = layer.collapsed()
            assert torch.equal(collapsed.w3.bias, layer.w3.bias)
            assert sum(p.numel() for p in collapsed.parameters()) == 4_723_456
            maximum = max(maximum, (layer(x.to(dtype)) - collapsed(x.to(dtype))).abs().max().item())
        errors[str(dtype)] = maximum
    assert errors['torch.float64'] <= 1e-12 and errors['torch.float32'] < 2e-5
    return dict(params=total, params_per_block=8_917_760, collapse_max_abs=errors,
                native_state_tensors_equal=native_count, rng_sha256=fingerprint([('cpu', rng)]))


def optimizer_steps():
    from ffn import TwoFlowFFN, LinearLayer
    from util import lr_sched, misc
    from util.celeba_ablation import recipe
    # Identical nonzero gradients at both steps isolate the group multiplier.
    # The sum-of-parameters objective gives each parameter the same gradient in each run.
    trajectories = {}
    for arm in ('mlp_init', 'mlp_init_2x', 'mlp_init_4x'):
        torch.manual_seed(0)
        m = nn.Module()
        m.net = nn.Module()
        b = nn.Module()
        b.mlp = TwoFlowFFN(4, 6, LinearLayer)
        b.mlp.ode1 = b.mlp.ode2 = nn.Identity()
        b.other = nn.Linear(4, 4)
        m.net.blocks = nn.ModuleList([b])
        m.double()
        initial = {n: p.detach().clone() for n, p in m.named_parameters()}
        cfg = recipe(arm)
        cfg.lr = cfg.blr
        opt = torch.optim.AdamW(misc.ffn_param_groups(m, arm, 0), lr=cfg.lr, betas=(.9, .95))
        rows = []
        for i in (1, 2):
            lr_sched.adjust_learning_rate(opt, cfg.warmup_epochs + i, cfg)
            opt.zero_grad()
            sum((i * p).sum() for p in m.parameters()).backward()
            opt.step()
            rows.append({n: p.detach().clone() - initial[n] for n, p in m.named_parameters()})
        trajectories[arm] = rows
    for arm, scale in [('mlp_init_2x', 2), ('mlp_init_4x', 4)]:
        for row, control in zip(trajectories[arm], trajectories['mlp_init'], strict=True):
            for n, delta in row.items():
                assert torch.count_nonzero(control[n]) == control[n].numel()
                if '.mlp.' in n:
                    torch.testing.assert_close(delta, scale * control[n], atol=3e-16, rtol=0)
                else:
                    assert torch.equal(delta, control[n])
    return 'two AdamW updates, common gradients, only the two projection deltas scale'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--arm')
    p.add_argument('--data', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--legacy-probe', action='store_true')
    args = p.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        print(json.dumps({f'{a}-k{k}': replay_one(a, k, groups=True) for a, k in LEGACY}))
        return
    from util.ablation_proof import source_hashes
    from util.celeba_ablation import OVERPARAM, recipe
    from util.midpoint_eval import atomic_json
    from main_jit import check_resume_ffn
    if args.device == 'cuda':
        from check_celeba_ablation import cuda
        result = cuda(args.arm, args.data, 'overparam')
    else:
        arms, pairing = mlp_checks()
        arms['swiglu_linear'] = n2_check()
        print('Counts, pairing and collapse PASS', pairing, arms['swiglu_linear'], flush=True)
        steps = optimizer_steps()
        for arm in OVERPARAM.arms:
            for other in set(OVERPARAM.arms) | {a for a, _ in LEGACY}:
                if other != arm:
                    with TestCase().assertRaises(ValueError):
                        check_resume_ffn({'args': recipe(other)}, recipe(arm))
                    with TestCase().assertRaises(ValueError):
                        check_resume_ffn({'args': recipe(arm)}, recipe(other))
            check_resume_ffn({'args': recipe(arm)}, recipe(arm))
        legacy = replay(BASE, LEGACY, __file__, groups=True)
        for row in legacy.values():
            for group in row['optimizer_groups']:
                names = group.pop('names')
                group.update(count=len(names), ordered_names_sha256=hashlib.sha256(json.dumps(names).encode()).hexdigest())
        result = dict(status='PASS', reference_commit=BASE, arms=arms, pairing=pairing, optimizer_probe=steps,
                      mismatched_resume='refused', legacy=legacy, source_sha256=source_hashes(ROOT, 'overparam'))
    if args.output:
        atomic_json(args.output, result)
    print('OVERPARAM_M0', args.device, result['status'], flush=True)


if __name__ == '__main__':
    main()
