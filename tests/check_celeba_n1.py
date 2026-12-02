"""N1 projection and RNG pairing, legacy regression and bounded CUDA preflight."""
import argparse
import json
from pathlib import Path
from unittest import TestCase

import torch
from torch.nn import functional as F

from check_celeba_gate import EXISTING
from check_celeba_twin import initial_model
from check_celeba_width import ROOT, fingerprint, replay, replay_one

BASE = '01acdfd0726b0ec78cd9eaa84dc4b35944f2ed14'
CASES = [*EXISTING, ('swiglu_ode2', 8), ('swiglu_exp', 8)]


@torch.no_grad()
def paired_initialization():
    from main_jit import check_resume_ffn
    from util.celeba_ablation import N1, recipe

    model, rng = initial_model('mlp')
    parent, parent_rng = initial_model('linear_shell')
    params = sum(p.numel() for p in model.parameters())
    assert params == N1.counts['mlp'] == 95_842_560
    blocks = model.net.blocks
    assert len(blocks) == 12
    for block in blocks:
        assert set(block.mlp.state_dict()) == {'input_proj.weight', 'output_proj.weight'}
        assert sum(p.numel() for p in block.mlp.parameters()) == 1_843_200
    assert torch.equal(rng, parent_rng)
    state, r1 = model.state_dict(), parent.state_dict()
    assert set(state) == {name for name in r1 if '.mlp.ode' not in name}
    assert all(torch.equal(value, r1[name]) for name, value in state.items())

    ffn = blocks[0].mlp.double()
    x = torch.randn(2, 5, 768, dtype=torch.float64)
    ref = F.linear(F.silu(F.linear(x, ffn.input_proj.weight)), ffn.output_proj.weight)
    error = (ffn(x) - ref).abs().max().item()
    assert error == 0
    cfg = recipe('mlp')
    check_resume_ffn({'args': cfg}, cfg)
    for other, _ in CASES:
        with TestCase().assertRaises(ValueError):
            check_resume_ffn({'args': recipe(other)}, cfg)
        with TestCase().assertRaises(ValueError):
            check_resume_ffn({'args': cfg}, recipe(other))
    return dict(params=params, params_per_block=1_843_200, blocks=len(blocks),
                identical_r1_projections=2*len(blocks), identical_r1_tensors=len(state),
                seed=0, rng_sha256=fingerprint([('cpu', rng)]), formula_max_abs_f64=error,
                state_sha256=fingerprint(state.items()), resume='PASS')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--arm', choices=('mlp',), default='mlp')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--legacy-probe', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.device == 'cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        print(json.dumps({f'{a}-k{k}': replay_one(a, k) for a, k in CASES}))
        return
    from util.ablation_proof import source_hashes
    from util.midpoint_eval import atomic_json
    if args.device == 'cpu':
        paired = paired_initialization()
        print('N1 pairing PASS', paired, flush=True)
        legacy = replay(BASE, CASES, __file__)
        result = dict(status='PASS', reference_commit=BASE, arms={'mlp': paired}, legacy=legacy,
                      source_sha256=source_hashes(ROOT, 'n1'))
    else:
        from check_celeba_ablation import cuda
        result = cuda(args.arm, args.data, 'n1')
    if args.output:
        atomic_json(args.output, result)
    print('N1_M0', args.device, result['status'], flush=True)


if __name__ == '__main__':
    main()
