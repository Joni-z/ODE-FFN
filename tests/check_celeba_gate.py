"""Gate formula/identity proofs and hidden-amplitude measurements during the CUDA preflight."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
from unittest import TestCase

import torch
from torch.nn import functional as F

from check_celeba_twin import initial_model
from check_celeba_twin2 import CASES
from check_celeba_width import ROOT, fingerprint, replay, replay_one

BASE = 'cc2c9a5c43c9b3818e1e115b43f01086369d7f3c'
EXISTING = [*CASES, ('lowrank_linear', 1)]


class HiddenProbe:
    """Observe the actual tensor fed to dropout once per block and training forward."""

    def attach(self, blocks):
        self.modules = [b.mlp.ffn_dropout for b in blocks]
        self.handles = []
        for block, module in zip(blocks, self.modules, strict=True):
            device = block.mlp.w12.weight.device
            module.register_buffer('gate_probe_peak', torch.zeros((), device=device), persistent=False)
            module.register_buffer('gate_probe_calls', torch.zeros((), device=device, dtype=torch.int64), persistent=False)
            self.handles.append(module.register_forward_pre_hook(self.observe))
        self.losses = []

    @staticmethod
    def observe(module, args):
        # Identical hook code for all compiled blocks. Only scalar reductions survive the forward.
        peak = args[0].detach().abs().amax()
        module.gate_probe_peak.copy_(torch.maximum(module.gate_probe_peak, peak))
        module.gate_probe_calls.add_(1)

    def record_loss(self, loss):
        value = float(loss.detach())
        self.losses.append(value if math.isfinite(value) else str(value))
        if not math.isfinite(value):
            raise FloatingPointError(f'Nonfinite preflight loss at update {len(self.losses)}: {value}')

    def finish(self):
        for handle in self.handles:
            handle.remove()
        calls = torch.stack([m.gate_probe_calls for m in self.modules]).tolist()
        peak = torch.stack([m.gate_probe_peak for m in self.modules]).amax().item()
        for module in self.modules:
            del module.gate_probe_peak, module.gate_probe_calls
        if calls != [len(self.losses)] * len(calls):
            raise ValueError(f'Expected one hidden observation per block per update, got {calls}')
        return dict(losses=self.losses, every_step_loss_finite=all(isinstance(x,float) for x in self.losses),
                    hidden_observations_per_block=calls, max_abs_hidden=peak if math.isfinite(peak) else str(peak))


@torch.no_grad()
def cpu():
    from main_jit import check_resume_ffn
    from util.ablation_proof import source_hashes
    from util.celeba_ablation import GATE, recipe

    with torch.enable_grad():
        legacy = replay(BASE, EXISTING, __file__)
    native, rng = initial_model('swiglu')
    expected = native.state_dict()
    count = sum(p.numel() for p in native.parameters())
    generator = torch.Generator().manual_seed(230)
    x = torch.randn(2, 7, 768, dtype=torch.float64, generator=generator)
    plain = copy.deepcopy(native.net.blocks[0].mlp).double()
    a, v = plain.w12(x).chunk(2, dim=-1)
    assert torch.equal(plain(x), plain.w3(plain.ffn_dropout(F.silu(a)*v)))
    rows = {}
    for arm in GATE.arms:
        model, after = initial_model(arm)
        state = model.state_dict()
        assert list(state) == list(expected) and all(torch.equal(v, expected[k]) for k,v in state.items())
        assert torch.equal(after,rng)
        assert sum(p.numel() for p in model.parameters()) == count == GATE.counts[arm] == 130405632
        assert all(b.mlp.arm == arm for b in model.net.blocks)
        ffn = copy.deepcopy(model.net.blocks[0].mlp).double()
        a, v = ffn.w12(x).chunk(2, dim=-1)
        g = F.silu(a)
        factor = (g+1).square()/4 if arm=='swiglu_ode2' else torch.exp(g-1)
        reference = ffn.w3(ffn.ffn_dropout(factor*v))
        error = (ffn(x)-reference).abs().max().item()
        assert error <= 1e-12, (arm,error)
        # Exercise dropout in training mode and check the monitor sees h before dropout.
        ffn.ffn_dropout.p = .25
        probe = HiddenProbe()
        probe.attach([type('Block',(),{'mlp':ffn})()])
        torch.manual_seed(11)
        actual = ffn(x)
        probe.record_loss(actual.sum())
        record = probe.finish()
        torch.manual_seed(11)
        torch.testing.assert_close(actual,ffn.w3(F.dropout(factor*v,.25)),atol=1e-12,rtol=0)
        # The CUDA probe stores the maximum at float32 precision (the real h is bfloat16).
        assert record['max_abs_hidden'] == (factor*v).abs().amax().float().item()
        assert record['hidden_observations_per_block']==[1]
        cfg = recipe(arm)
        for other in ('swiglu', *[a for a in GATE.arms if a!=arm]):
            with TestCase().assertRaises(ValueError):
                check_resume_ffn({'args':recipe(other)}, cfg)
            with TestCase().assertRaises(ValueError):
                check_resume_ffn({'args':cfg}, recipe(other))
        check_resume_ffn({'args':cfg}, cfg)
        rows[arm] = dict(params=count, matching_native_tensors=len(state), state_sha256=fingerprint(state.items()),
                         rng_sha256=fingerprint([('cpu',after)]), formula_max_abs_f64=error,
                         dropout_and_hidden_probe='PASS', resume='PASS')
        print(f'{arm} PASS params={count} identical_tensors={len(state)} rng=identical formula_max_abs={error:g}',flush=True)
        del model,state
    return dict(status='PASS',reference_commit=BASE,legacy=legacy,native_k1_bitwise=True,
                arms=rows,source_sha256=source_hashes(ROOT,'gate'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--arm',choices=('swiglu_ode2','swiglu_exp'))
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--legacy-probe',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device=='cpu':
        torch.set_num_threads(1)
        torch._dynamo.config.disable = True
    if args.legacy_probe:
        print(json.dumps({f'{a}-k{k}':replay_one(a,k) for a,k in EXISTING}))
        return
    from util.midpoint_eval import atomic_json
    if args.device=='cuda':
        from check_celeba_ablation import cuda
        from util.ablation_proof import validate_gate_probe
        probe = HiddenProbe()
        try:
            result = cuda(args.arm,args.data,'gate',hidden_probe=probe)
        except FloatingPointError as e:
            if args.output and probe.losses and not isinstance(probe.losses[-1],float):
                atomic_json(args.output,dict(status='FAIL',arm=args.arm,job_id=os.environ['SLURM_JOB_ID'],
                                             gpu=torch.cuda.get_device_name(),error=str(e),**probe.finish()))
            raise
        validate_gate_probe(result)
    else:
        result = cpu()
    if args.output:
        atomic_json(args.output,result)
    print('GATE_M0',args.device,result['status'],flush=True)


if __name__=='__main__':
    main()
