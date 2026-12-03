"""Addendum 9 CPU pairing, operator snapshots, legacy replay and bounded CUDA probe."""
import argparse
import copy
import json
import tempfile
from pathlib import Path
from unittest import TestCase

import torch

from check_celeba_ablation import cuda
from check_celeba_lrcontrols import CASES, legacy_groups, paired_check
from check_celeba_twin import initial_model
from check_celeba_width import ROOT, replay_one

BASE = '16f6a22b73a3e855932a06c6e38b90d719b13314'
EXISTING = list(dict.fromkeys([*CASES, ('swiglu_4x', 8), ('linear_shell_4x', 8)]))
ARM = 'isru_d_4x'


def cpu():
    from ffn import replace_ffn
    from main_jit import check_resume_ffn
    from util.ablation_proof import source_hashes
    from util.celeba_ablation import K14X, recipe
    from util.misc import save_operators

    row = paired_check(ARM, 'isru_d', K14X)
    cfg = recipe(ARM)
    parent = vars(recipe('isru_d')).copy()
    assert vars(cfg) == dict(parent, ffn=ARM)
    assert (cfg.seed, cfg.ode_order, cfg.ode_hidden_dim) == (0, 1, 1200)
    model, _ = initial_model(ARM)
    for block in model.net.blocks:
        assert block.mlp.ode1.orders == block.mlp.ode2.orders == 1
    for key, val in [('ode_hidden_dim', 0), ('ode_order', 8)]:
        wrong = copy.copy(cfg)
        setattr(wrong, key, val)
        with TestCase().assertRaises(ValueError):
            replace_ffn(model.net, ARM, wrong.ode_order, wrong.ode_hidden_dim)
        with TestCase().assertRaises(ValueError):
            check_resume_ffn({'args': wrong}, cfg)
    matrices = {n: p for n, p in model.named_parameters() if '.mlp.ode' in n}
    assert len(matrices) == 24 and all(p.shape == (1200, 1200) for p in matrices.values())
    with tempfile.TemporaryDirectory() as tmp:
        cfg.output_dir = tmp
        for epoch in (0, 1):
            save_operators(cfg, model, epoch)
            file = Path(tmp) / 'operators' / f'epoch-{epoch:04d}.pth'
            saved = torch.load(file, weights_only=True)
            assert saved['ode_order'] == 1 and saved['completed_epochs'] == epoch
            assert matrices.keys() == saved['operators'].keys()
            assert all(torch.equal(p, saved['operators'][n]) for n, p in matrices.items())
            del saved
            with torch.no_grad():
                next(iter(matrices.values())).add_(.01)
    del matrices, model, block
    row.update(ode_order=1, hidden_dim=1200, operator_tensors_per_epoch=24, snapshot_epochs_checked=[0, 1])
    return dict(status='PASS', reference_commit=BASE, arms={ARM: row},
                legacy=legacy_groups(BASE, EXISTING, __file__), source_sha256=source_hashes(ROOT, 'k14x'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--arm', choices=(ARM,), default=ARM)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--legacy-probe', action='store_true')
    args = parser.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        print(json.dumps({f'{a}-k{k}': replay_one(a, k, groups=True) for a, k in EXISTING}))
    else:
        result = cpu() if args.device == 'cpu' else cuda(ARM, args.data, 'k14x')
        if args.output:
            from util.midpoint_eval import atomic_json
            atomic_json(args.output, result)
        print('K14X_M0', args.device, result['status'], flush=True)
