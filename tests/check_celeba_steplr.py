"""Addendum 11: N1i-4x's model at projection rates 3x and 12x; pairing, rates, legacy and CUDA probe."""
import argparse
import hashlib
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from unittest import TestCase

import torch
from torch import nn

from check_celeba_ablation import cuda
from check_celeba_k14x import ARM as K14X_ARM, EXISTING as K14X_EXISTING
from check_celeba_overparam import group_summary
from check_celeba_twin import initial_model
from check_celeba_width import ROOT, fingerprint, replay, replay_one

BASE = '4e1e964c2f5321e47173b3d44b5daa69e6cf413d'  # main when Addendum 11 was registered
EXISTING = [*K14X_EXISTING, (K14X_ARM, 1)]
SCALES = {'mlp_init_3x': 3, 'mlp_init_12x': 12}
OLD_STUDIES = ('ablation', 'width', 'twin', 'twin2', 'gate', 'n1', 'overparam', 'lrcontrols', 'k14x')
PROJECTIONS = {f'net.blocks.{i}.mlp.{p}_proj.weight' for i in range(12) for p in ('input', 'output')}


def study_rows(names):
    from util.celeba_ablation import STUDIES
    return {n: dict(ops=str(STUDIES[n].ops), arms=STUDIES[n].arms, counts=STUDIES[n].counts,
                    run_date=STUDIES[n].run_date, screen_gate_gpu_hours=STUDIES[n].screen_gate_gpu_hours,
                    screen_cap_gpu_hours=STUDIES[n].screen_cap_gpu_hours) for n in names}


@torch.no_grad()
def pairing():
    """Both arms build N1i's exact initial state and RNG; only the projection group's rate differs."""
    from main_jit import check_resume_ffn
    from util.celeba_ablation import STEPLR, STUDIES, recipe

    reference, rng = initial_model('mlp_init')
    original = reference.state_dict()
    base_groups = group_summary(reference, 'mlp_init_4x')
    del reference
    arms = {}
    for arm, scale in SCALES.items():
        cfg = recipe(arm)
        assert vars(cfg) == dict(vars(recipe('mlp_init_4x')), ffn=arm)
        assert (cfg.seed, cfg.ode_hidden_dim, cfg.blr, cfg.weight_decay, cfg.epochs) == (0, 1200, 5e-5, 0, 160)
        model, child_rng = initial_model(arm)
        assert torch.equal(rng, child_rng)
        state = model.state_dict()
        assert list(state) == list(original)
        assert all(torch.equal(t, original[k]) for k, t in state.items())
        params = sum(p.numel() for p in model.parameters())
        assert params == STEPLR.counts[arm] == 95_842_560
        assert all(sum(p.numel() for p in b.mlp.parameters()) == 1_843_200 for b in model.net.blocks)
        groups = group_summary(model, arm)
        # Same tensors in the same groups and order as N1i-4x; only the multiplier changes.
        assert [g['names'] for g in groups] == [g['names'] for g in base_groups]
        assert {n for g in groups if g['scale'] == scale for n in g['names']} == PROJECTIONS
        for g in groups:
            assert g['decay'] == 0 and g['scale'] in (1, scale) and g['lr'] == 5e-5 * g['scale']
        arms[arm] = dict(params=params, params_per_block=1_843_200, matching_state_tensors=len(state),
                         state_sha256=fingerprint(state.items()),
                         rng_sha256=hashlib.sha256(rng.numpy().tobytes()).hexdigest(),
                         groups_after_warmup=[dict(lr=g['lr'], scale=g['scale'], decay=g['decay'],
                                                   tensors=len(g['names'])) for g in groups])
        del model, state
    others = {a for s in STUDIES.values() for a in s.arms} | {a for a, _ in EXISTING}
    for arm in SCALES:
        check_resume_ffn({'args': recipe(arm)}, recipe(arm))
        for other in others - {arm}:
            with TestCase().assertRaises(ValueError):
                check_resume_ffn({'args': recipe(other)}, recipe(arm))
            with TestCase().assertRaises(ValueError):
                check_resume_ffn({'args': recipe(arm)}, recipe(other))
    return arms, sorted(others - set(SCALES))


def optimizer_steps():
    """Two AdamW updates with identical fixed gradients on the production FFN classes in float64."""
    from ffn import LinearLayer, TwoFlowFFN
    from util import lr_sched, misc
    from util.celeba_ablation import recipe

    trajectories = {}
    for arm in ('mlp_init', *SCALES):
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
        peak = max(p.abs().max().item() for n, p in m.named_parameters() if '_proj.' in n)
        cfg = recipe(arm)
        cfg.lr = cfg.blr
        opt = torch.optim.AdamW(misc.ffn_param_groups(m, arm, 0), lr=cfg.lr, betas=(.9, .95))
        rows = []
        for step in (1, 2):
            lr_sched.adjust_learning_rate(opt, cfg.warmup_epochs + step, cfg)
            g = torch.Generator().manual_seed(1100 + step)
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g, dtype=p.dtype)
            opt.step()
            rows.append({n: p.detach().clone() - initial[n] for n, p in m.named_parameters()})
            peak = max(peak, *(p.abs().max().item() for n, p in m.named_parameters() if '_proj.' in n))
        trajectories[arm] = rows, peak
    result = {}
    controls, control_peak = trajectories['mlp_init']
    for arm, scale in SCALES.items():
        rows, peak = trajectories[arm]
        # Each update stores p in float64, so a cumulative delta carries at most one rounding
        # of |p| per step; scaling the control's delta multiplies its rounding by the scale.
        bounds = [(scale + 1) * step * torch.finfo(torch.float64).eps * max(peak, control_peak) for step in (1, 2)]
        errors = []
        for row, control, bound in zip(rows, controls, bounds, strict=True):
            error = 0.
            for n, delta in row.items():
                assert torch.count_nonzero(control[n]) == control[n].numel()
                if n.endswith(('input_proj.weight', 'output_proj.weight')):
                    torch.testing.assert_close(delta, scale * control[n], atol=bound, rtol=0)
                    error = max(error, (delta - scale * control[n]).abs().max().item())
                else:
                    assert torch.equal(delta, control[n]), n
            errors.append(error)
        result[arm] = dict(scale=scale, cumulative_projection_max_abs_error=errors, rounding_bound=bounds,
                           projection_update_max_abs=max(row[n].abs().max().item() for row in rows
                                                         for n in row if '_proj.' in n),
                           non_projection_updates_bitwise_equal=True)
    return result


def inventories():
    """Every earlier study keeps its source/eval file set; only files this task edits change digests."""
    from util.ablation_proof import eval_hashes, source_hashes

    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT)

    namespace = {'__name__': 'base_ablation_proof'}
    exec(compile(git('show', f'{BASE}:util/ablation_proof.py'), 'base:util/ablation_proof.py', 'exec'), namespace)
    tracked = set(git('ls-tree', '-r', '--name-only', BASE).decode().splitlines())
    edited = set(git('diff', '--name-only', BASE).decode().splitlines())
    globbed = {str(p.relative_to(ROOT)) for pattern in ('*.py', 'util/*.py') for p in ROOT.glob(pattern)}
    assert globbed == {n for n in tracked if n.endswith('.py') and (n.count('/') == 0 or
                       (n.startswith('util/') and n.count('/') == 1))}, 'root or util Python files changed'
    rows = {}
    for study in OLD_STUDIES:
        row = {}
        for kind, current, base in (('source', source_hashes, namespace['source_hashes']),
                                    ('eval', eval_hashes, namespace['eval_hashes'])):
            now, then = current(ROOT, study), base(ROOT, study)
            assert now.keys() == then.keys(), (study, kind)
            original = {name: sha256(git('show', f'{BASE}:{name}')).hexdigest() for name in then}
            changed = sorted(name for name in now if now[name] != original[name])
            assert set(changed) <= edited, (study, kind, changed)
            row[kind] = dict(files=len(now), inventory_identical=True, unchanged_digests=len(now) - len(changed),
                             changed_digests=changed)
        rows[study] = row
    return rows


def cpu(suite):
    from util.ablation_proof import source_hashes
    from util.celeba_ablation import STEPLR

    arms, refused = pairing()
    print('1 PASS state, RNG, counts and groups', {a: r['groups_after_warmup'] for a, r in arms.items()}, flush=True)
    steps = optimizer_steps()
    print('2 PASS two fixed-gradient AdamW updates', steps, flush=True)
    legacy = replay(BASE, EXISTING, __file__, groups=True)
    studies = legacy.pop('studies')
    assert {n: json.loads(json.dumps(r)) for n, r in study_rows(OLD_STUDIES).items()} == studies
    for row in legacy.values():
        for g in row['optimizer_groups']:
            names = g.pop('names')
            g.update(count=len(names), ordered_names_sha256=hashlib.sha256(json.dumps(names).encode()).hexdigest())
    print('3 PASS', len(legacy), 'existing arm/order pairs and', len(studies), 'study definitions equal', BASE, flush=True)
    inventory = inventories()
    print('4 PASS earlier source/eval inventories', flush=True)
    result = dict(status='PASS', reference_commit=BASE, study=dict(name=STEPLR.name, ops=str(STEPLR.ops),
                                                                  arms=STEPLR.arms, run_date=STEPLR.run_date),
                  arms=arms, optimizer_probe=steps, mismatched_resume_refused=refused,
                  legacy=legacy, legacy_studies_equal=sorted(studies), earlier_inventories=inventory,
                  source_sha256=source_hashes(ROOT, 'steplr'))
    if suite:
        codes = json.loads(suite.read_text())
        expected = {p.stem for p in (ROOT / 'tests').glob('check_*.py')} - {Path(__file__).stem}
        if codes['exit_codes'].keys() != expected or any(codes['exit_codes'].values()):
            raise ValueError(f'CPU suite incomplete or failing: {codes}')
        result['cpu_suite'] = codes
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--arm', choices=tuple(SCALES), default='mlp_init_12x')
    p.add_argument('--data', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--suite', type=Path, help='exit codes of the other tests/check_*.py scripts')
    p.add_argument('--legacy-probe', action='store_true')
    args = p.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        rows = {f'{a}-k{k}': replay_one(a, k, groups=True) for a, k in EXISTING}
        print(json.dumps(dict(rows, studies=study_rows(OLD_STUDIES))))
        return
    result = cpu(args.suite) if args.device == 'cpu' else cuda(args.arm, args.data, 'steplr')
    if args.output:
        from util.midpoint_eval import atomic_json
        atomic_json(args.output, result)
    print('STEPLR_M0', args.device, result['status'], flush=True)


if __name__ == '__main__':
    main()
