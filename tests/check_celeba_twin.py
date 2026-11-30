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
def cpu():
    from ffn import replace_ffn
    from main_jit import check_resume_ffn
    from util.ablation_proof import source_hashes
    from util.celeba_ablation import TWIN
    from util.misc import save_operators

    # Replay the original model and the opened-head probe (including all FFN gradients).
    with torch.enable_grad():
        legacy = replay(BASE, EXISTING, __file__)
    native, rng = initial_model('swiglu')
    backbone = fingerprint((n,p) for n,p in native.state_dict().items() if '.mlp.' not in n)
    del native
    model, twin_rng = initial_model('diag_linear')
    w3, _ = initial_model('diag_flow')
    state, reference = model.state_dict(), w3.state_dict()
    assert list(state)==list(reference)
    assert all(torch.equal(value, reference[name]) for name,value in state.items())
    assert torch.equal(rng, twin_rng)
    assert fingerprint((n,p) for n,p in state.items() if '.mlp.' not in n)==backbone
    total = sum(p.numel() for p in model.parameters())
    assert total == TWIN.counts['diag_linear'] == 130402536
    assert len(model.net.blocks)==12
    assert all(sum(p.numel() for p in block.mlp.parameters())==4723198 for block in model.net.blocks)
    print('1/4 PASS', total, 'total; 4723198 per block; W3 tensors, native backbone and RNG identical', flush=True)

    twin = copy.deepcopy(model.net.blocks[0].mlp).double()
    oracle = copy.deepcopy(w3.net.blocks[0].mlp).double()
    oracle.load_state_dict(twin.state_dict(), strict=True)
    x = torch.randn(3, 7, 768, dtype=torch.float64)
    actual = twin(x)
    # Exercise the original K1 recurrence with its diagonal response set to one.
    with patch('ffn.torch.rsqrt', side_effect=torch.ones_like) as diagonal:
        restriction = (actual - oracle(x)).abs().max().item()
        assert diagonal.call_count==2
    win = (1 + twin.ode1.proj.p[:, None]) * twin.input_proj.weight
    wout = twin.output_proj.weight * (1 + twin.ode2.proj.p)
    folded = (actual - F.linear(F.silu(F.linear(x, win)), wout)).abs().max().item()
    assert restriction<=1e-12 and folded<=1e-12, (restriction, folded)
    print('2/3 PASS float64 max_abs: W3 with identity response', restriction, 'folded MLP', folded, flush=True)

    cfg = recipe('diag_linear')
    with tempfile.TemporaryDirectory() as tmp:
        cfg.output_dir = tmp
        save_operators(cfg,model,0)
        snapshot = Path(tmp)/'operators-0000.pt'
        saved = torch.load(snapshot,weights_only=True)
        expected = {n:p for n,p in model.named_parameters() if '.mlp.ode' in n}
        assert (saved['ffn'],saved['width'],saved['completed_epochs'])==('diag_linear',3071,0)
        assert len(expected)==24 and expected.keys()==saved['operators'].keys()
        assert all(torch.equal(p,saved['operators'][n]) for n,p in expected.items())
        stamp = snapshot.stat().st_mtime_ns
        save_operators(cfg,model,0)
        save_operators(cfg,model,1)
        assert snapshot.stat().st_mtime_ns==stamp and list(Path(tmp).iterdir())==[snapshot]
    for name, bad in [('ffn','diag_flow'),('ode_hidden_dim',3070)]:
        other = copy.copy(cfg)
        setattr(other,name,bad)
        with TestCase().assertRaises(ValueError):
            check_resume_ffn({'args':other},cfg)
    check_resume_ffn({'args':cfg},cfg)
    for width in (0,3070,3072):
        with TestCase().assertRaises(ValueError):
            replace_ffn(model.net,'diag_linear',1,width)
    print('6 PASS width and resume refusals; 24 initial operators round-trip',flush=True)
    return dict(status='PASS', reference_commit=BASE,legacy=legacy,arms={'diag_linear':dict(
        params=total,params_per_block=4723198,state_sha256=fingerprint(state.items()),
        rng_sha256=fingerprint([('cpu',twin_rng)]),backbone_sha256=backbone,
        identical_w3_tensors=len(state),snapshot_tensors=len(expected),
        w3_identity_max_abs_f64=restriction,folded_mlp_max_abs_f64=folded)},
        source_sha256=source_hashes(ROOT,'twin'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--arm',choices=('diag_linear',))
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--legacy-probe',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device=='cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        print(json.dumps({f'{a}-k{k}':replay_one(a,k) for a,k in EXISTING}))
    else:
        if args.device=='cuda':
            from check_celeba_ablation import cuda
            result = cuda(args.arm,args.data,'twin')
        else:
            result = cpu()
        if args.output:
            from util.midpoint_eval import atomic_json
            atomic_json(args.output,result)
        print('TWIN_M0',args.device,result['status'])
