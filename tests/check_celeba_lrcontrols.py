"""Reproduce Addendum 8's optimizer-only intervention against its two parent models."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest import TestCase

import torch
from torch import nn

from check_celeba_overparam import LEGACY, group_summary
from check_celeba_twin import initial_model
from check_celeba_width import ROOT, fingerprint, replay, replay_one

BASE = 'c27555bc68d4dd18232a13b0e58849ac402e9ab6'
CASES = [*LEGACY, ('isru', 8), ('mlp_init', 8), ('mlp_init_2x', 8),
         ('mlp_init_4x', 8), ('swiglu_linear', 8)]


def fixed_updates(arm):
    """Use the production FFN classes and a small non-FFN layer in float64."""
    from ffn import ISRU_D, LinearLayer, TwoFlowFFN
    from model_jit import SwiGLUFFN
    from util import lr_sched, misc
    from util.celeba_ablation import recipe
    torch.manual_seed(0)
    block = nn.Module()
    if arm.startswith('swiglu'):
        block.mlp = SwiGLUFFN(4, 9)
    elif arm in ('isru_d', 'isru_d_4x'):
        block.mlp = ISRU_D(4, orders=1, hidden_dim=6)
    else:
        block.mlp = TwoFlowFFN(4, 6, LinearLayer)
    block.other = nn.Linear(4, 4)
    model = nn.Module()
    model.net = nn.Module()
    model.net.blocks = nn.ModuleList([block])
    model.double()
    cfg = recipe(arm)
    cfg.lr = cfg.blr
    opt = torch.optim.AdamW(misc.ffn_param_groups(model, arm, 0), lr=cfg.lr, betas=(.9, .95))
    rows = []
    for step in (1, 2):
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        lr_sched.adjust_learning_rate(opt, cfg.warmup_epochs + step, cfg)
        for p in model.parameters():
            p.grad = torch.full_like(p, float(step))
        opt.step()
        rows.append({n: p.detach() - before[n] for n, p in model.named_parameters()})
    return rows


def paired_check(arm, parent, study):
    from main_jit import check_resume_ffn
    from util.celeba_ablation import LRCONTROLS, recipe
    baseline, rng = initial_model(parent)
    model, child_rng = initial_model(arm)
    assert torch.equal(rng, child_rng)
    states, original = model.state_dict(), baseline.state_dict()
    assert list(states) == list(original)
    assert all(torch.equal(t, original[k]) for k, t in states.items())
    assert all(type(b.mlp) is type(p.mlp) for b, p in zip(model.net.blocks, baseline.net.blocks, strict=True))
    params = sum(p.numel() for p in model.parameters())
    assert params == study.counts[arm]
    groups = group_summary(model, arm)
    expected = (('w12.weight', 'w3.weight', 'w12.bias', 'w3.bias') if parent == 'swiglu'
                else ('input_proj.weight', 'output_proj.weight', 'ode1.proj.weight', 'ode2.proj.weight'))
    scaled = {f'net.blocks.{i}.mlp.{suffix}' for i in range(12) for suffix in expected}
    assert {n for g in groups if g['scale'] == 4 for n in g['names']} == scaled
    for g in groups:
        assert g['decay'] == 0 and g['scale'] in (1, 4) and g['lr'] == 5e-5 * g['scale']
        g['count'] = len(g['names'])
    errors = []
    for child, control in zip(fixed_updates(arm), fixed_updates(parent), strict=True):
        peak = 0.
        for name, update in child.items():
            delta = control[name]
            assert delta.count_nonzero() == delta.numel()
            if '.mlp.' in name:
                torch.testing.assert_close(update, 4 * delta, rtol=0, atol=3e-16)
                peak = max(peak, (update - 4 * delta).abs().max().item())
            else:
                assert torch.equal(update, delta)
        errors.append(peak)
    for other in {a for a, _ in CASES} | LRCONTROLS.arms.keys() | study.arms.keys():
        if arm == other:
            check_resume_ffn({'args': recipe(arm)}, recipe(arm))
        else:
            with TestCase().assertRaises(ValueError):
                check_resume_ffn({'args': recipe(other)}, recipe(arm))
            with TestCase().assertRaises(ValueError):
                check_resume_ffn({'args': recipe(arm)}, recipe(other))
    return dict(parent=parent, params=params, matching_state_tensors=len(states),
                state_sha256=fingerprint(states.items()), rng_sha256=hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
                scaled_tensors=len(scaled), groups_after_warmup=groups, two_step_max_abs_ffn_scale_error=errors,
                non_ffn_updates_bitwise_equal=True, mismatched_resume_refused=True)


def legacy_groups(base, cases, probe):
    legacy = replay(base, cases, probe, groups=True)
    for row in legacy.values():
        for g in row['optimizer_groups']:
            names = g.pop('names')
            g.update(count=len(names), ordered_names_sha256=hashlib.sha256(json.dumps(names).encode()).hexdigest())
    return legacy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--arm', choices=('swiglu_4x', 'linear_shell_4x'))
    p.add_argument('--data', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--legacy-probe', action='store_true')
    args = p.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        print(json.dumps({f'{a}-k{k}': replay_one(a, k, groups=True) for a, k in CASES}))
        return
    if args.device == 'cuda':
        from check_celeba_ablation import cuda
        result = cuda(args.arm, args.data, 'lrcontrols')
    else:
        from ffn import LR_CONTROL_PARENTS
        from util.celeba_ablation import LRCONTROLS
        from util.ablation_proof import source_hashes
        arms = {a: paired_check(a, LR_CONTROL_PARENTS[a], LRCONTROLS) for a in LRCONTROLS.arms}
        legacy = legacy_groups(BASE, CASES, __file__)
        result = dict(status='PASS', reference_commit=BASE, arms=arms, legacy=legacy,
                      source_sha256=source_hashes(ROOT, 'lrcontrols'))
    if args.output:
        from util.midpoint_eval import atomic_json
        atomic_json(args.output, result)
    print('LRCONTROLS_M0', args.device, result['status'], flush=True)


if __name__ == '__main__':
    main()
