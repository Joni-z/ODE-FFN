"""Check the diagonal linear twin against W3, a folded MLP and the pinned JiT checkout."""
import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('M0_NATIVE_SOURCE', str(ROOT)))
from check_celeba_width import CASES, fingerprint, replay, replay_one
from denoiser import Denoiser
from util.celeba_ablation import recipe

BASE = '9d5c7fe95880a6334301e4fcb338e3a5a1e495f9'
EXISTING = [*CASES, ('shared_flow', 1), ('lowrank_flow', 1), ('diag_flow', 1)]


def initial_model(arm):
    torch.manual_seed(0)
    model = Denoiser(recipe(arm))
    return model, torch.get_rng_state().clone()


@torch.no_grad()
def cpu(study, arm, base, cases, probe):
    from ffn import replace_ffn
    from main_jit import check_resume_ffn
    from util.ablation_proof import source_hashes
    from util.celeba_ablation import STUDIES
    from util.misc import save_operators

    if arm == 'diag_linear':
        parent, label, width, total_expected, per_block, tensors = 'diag_flow', 'W3', 3071, 130402536, 4723198, 24
    else:
        parent, label, width, total_expected, per_block, tensors = 'lowrank_flow', 'W2', 2048, 130347264, 4718592, 48
    # Replay the original model and the opened-head probe (including all FFN gradients).
    with torch.enable_grad():
        legacy = replay(base, cases, probe)
    native, rng = initial_model('swiglu')
    backbone = fingerprint((n,p) for n,p in native.state_dict().items() if '.mlp.' not in n)
    del native
    model, twin_rng = initial_model(arm)
    control, _ = initial_model(parent)
    state, reference = model.state_dict(), control.state_dict()
    assert list(state)==list(reference)
    assert all(torch.equal(value, reference[name]) for name,value in state.items())
    assert torch.equal(rng, twin_rng)
    assert fingerprint((n,p) for n,p in state.items() if '.mlp.' not in n)==backbone
    total = sum(p.numel() for p in model.parameters())
    assert total == STUDIES[study].counts[arm] == total_expected
    assert len(model.net.blocks)==12
    assert all(sum(p.numel() for p in block.mlp.parameters())==per_block for block in model.net.blocks)
    print('1/4 PASS', total, f'total; {per_block} per block; {len(state)} {label} tensors, native backbone and RNG identical', flush=True)

    twin = copy.deepcopy(model.net.blocks[0].mlp).double()
    oracle = copy.deepcopy(control.net.blocks[0].mlp).double()
    oracle.load_state_dict(twin.state_dict(), strict=True)
    x = torch.randn(3, 7, 768, dtype=torch.float64)
    actual = twin(x)
    # Exercise the original K1 recurrence with its diagonal response set to one.
    with patch('ffn.torch.rsqrt', side_effect=torch.ones_like) as diagonal:
        restriction = (actual - oracle(x)).abs().max().item()
        assert diagonal.call_count==2
    if arm == 'diag_linear':
        win = (1 + twin.ode1.proj.p[:, None]) * twin.input_proj.weight
        wout = twin.output_proj.weight * (1 + twin.ode2.proj.p)
    else:
        # Materialize both dense residual maps independently of the factorized forward.
        def dense(flow):
            vt, u = flow.proj
            assert vt.weight.shape == (192,width) and u.weight.shape == (width,192)
            return torch.eye(width,dtype=torch.float64) + u.weight @ vt.weight
        win = dense(twin.ode1) @ twin.input_proj.weight
        wout = twin.output_proj.weight @ dense(twin.ode2)
    folded = (actual - F.linear(F.silu(F.linear(x, win)), wout)).abs().max().item()
    assert restriction<=1e-12 and folded<=1e-12, (restriction, folded)
    print(f'2/3 PASS float64 max_abs: {label} with identity response', restriction, 'folded MLP', folded, flush=True)

    cfg = recipe(arm)
    with tempfile.TemporaryDirectory() as tmp:
        cfg.output_dir = tmp
        save_operators(cfg,model,0)
        snapshot = Path(tmp)/'operators-0000.pt'
        saved = torch.load(snapshot,weights_only=True)
        expected = {n:p for n,p in model.named_parameters() if '.mlp.ode' in n}
        assert (saved['ffn'],saved['width'],saved['completed_epochs'])==(arm,width,0)
        assert len(expected)==tensors and expected.keys()==saved['operators'].keys()
        assert all(torch.equal(p,saved['operators'][n]) for n,p in expected.items())
        stamp = snapshot.stat().st_mtime_ns
        save_operators(cfg,model,0)
        save_operators(cfg,model,1)
        assert snapshot.stat().st_mtime_ns==stamp and list(Path(tmp).iterdir())==[snapshot]
    for name, bad in [('ffn',parent),('ode_hidden_dim',width-1)]:
        other = copy.copy(cfg)
        setattr(other,name,bad)
        with TestCase().assertRaises(ValueError):
            check_resume_ffn({'args':other},cfg)
    check_resume_ffn({'args':cfg},cfg)
    for wrong_width in (0,width-1,width+1):
        with TestCase().assertRaises(ValueError):
            replace_ffn(model.net,arm,1,wrong_width)
    print(f'6 PASS width and resume refusals; {tensors} initial operators round-trip',flush=True)
    return dict(status='PASS', reference_commit=base,legacy=legacy,arms={arm:dict(
        params=total,params_per_block=per_block,state_sha256=fingerprint(state.items()),
        rng_sha256=fingerprint([('cpu',twin_rng)]),backbone_sha256=backbone,
        snapshot_tensors=len(expected),folded_mlp_max_abs_f64=folded,
        **{f'identical_{label.lower()}_tensors':len(state),f'{label.lower()}_identity_max_abs_f64':restriction})},
        source_sha256=source_hashes(ROOT,study))


def main(study, arm, base, cases, probe):
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--arm',choices=(arm,))
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--legacy-probe',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device=='cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        print(json.dumps({f'{a}-k{k}':replay_one(a,k) for a,k in cases}))
    else:
        if args.device=='cuda':
            from check_celeba_ablation import cuda
            result = cuda(args.arm,args.data,study)
        else:
            result = cpu(study,arm,base,cases,probe)
        if args.output:
            from util.midpoint_eval import atomic_json
            atomic_json(args.output,result)
        print(study.upper()+'_M0',args.device,result['status'])


if __name__=='__main__':
    main('twin','diag_linear',BASE,EXISTING,__file__)
