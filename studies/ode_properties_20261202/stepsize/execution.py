"""Render the execution record from verified full-precision reading inputs."""
import json
import sys
from pathlib import Path


def render(dest):
    s=json.loads((dest/'stepsize.json').read_text())
    docs=[]
    add=docs.append
    add('# E7 effective step size on CelebA checkpoints\n')
    add('All measurements use live seed-0 JiT-B/16 weights. The [CSV](stepsize.csv) contains each evaluation-time and pooled FFN change, each measured gradient and each Gaussian draw. The [JSON](stepsize.json) binds the checkpoint and stream hashes, records the inputs to the readings and lists the Slurm allocations. The coordinator applies the [registered readings](protocol.md#e7-revised-3-december-before-any-e7-measurement).\n')
    add('## E7a · gradient and geometry\n')
    add('Each milestone contributes 192 observations (12 blocks, two sides, eight fixed batches). The two component columns are the medians of the W and P gradient L1 norms divided by the effective gradient L1 norm. κ₀ is the median of 20 Gaussian-gradient draws for the same factors. The last two columns summarize those geometry baselines and the per-observation ratios.\n')
    add('| Epoch | W part | P part | κ | κ₀ | κ / κ₀ |')
    add('|---|---:|---:|---:|---:|---:|')
    for r in s['a']:
        add(f"| {r['epoch']} | {r['w_part']:.3f} | {r['p_part']:.3f} | {r['kappa']:.3f} | {r['kappa0']:.3f} | {r['kappa_ratio']:.3f} |")
    a=s['a'][-1]
    sg=s['sign_check']
    add(f"\nAcross the {a['n']:,} trained-gradient rows, G contains {a['g_zero']:,} exact zeros in {a['g_entries']:,} entries. Per-row counts are in the CSV for G and both factor gradients. The float64 two-sided sign-step check used η = 1e−5. Absolute errors were {sg[0]['absolute_error']:.3e} (input) and {sg[1]['absolute_error']:.3e} (output).\n")
    add('## E7c · paired restarts from R1\n')
    add('F keeps R1’s factors. D1, D2 and D4 use the effective projections formed in float64 and stored in float32. All trainable parameters restart with empty AdamW state. The base rate is 5e−5. D2 and D4 scale only the 24 FFN matrices. All four arms take the same 50 batches, then discard the updates. Each u below is the median of 12 blockwise changes on the readout bank. The loss columns average the four held-out recipe batches.\n')
    add('| Epoch | Arm | u₁ | u₈ | u₅₀ | Loss before | Loss after | Decrease |')
    add('|---:|---|---:|---:|---:|---:|---:|---:|')
    u={(r['experiment'],r['model'],r['epoch']):r for r in s['block_medians']}
    for r in s['c']:
        e=r['epoch']
        for m in ('F','D1','D2','D4'):
            x=u['E7c',m,e]
            h=r['held'][m]
            add(f"| {e} | {m} | {x['u1']:.3f} | {x['u8']:.3f} | {x['u50']:.3f} | {h['before']:.3f} | {h['after']:.3f} | {h['decrease']:.3e} |")
    add('\n| Epoch | u₈(F) / u₈(D1) | Equivalent rate multiplier | Loss decrease F / D1 | Initial FFN difference¹ | Initial velocity difference¹ |')
    add('|---:|---:|---|---:|---:|---:|')
    for r in s['c']:
        v=r['equivalent']['multiplier']
        equiv=f'{v:.3f}' if v is not None else r['equivalent']['status']
        add(f"| {r['epoch']} | {r['u8_ratio']:.3f} | {equiv} | {r['loss_decrease_ratio']:.3f} | {r['initial_max_ffn']:.3e} | {r['initial_max_velocity']:.3e} |")
    add('\n¹ Maximum per-image relative L2 difference in strict float32 on the 256 readout images at five times. The FFN column also takes the maximum across blocks. D1, D2 and D4 had identical initial FFN hashes within each epoch.\n')
    if s['equivalent_median'] is not None:
        add(f"The median interpolated multiplier across the four epochs was {s['equivalent_median']:.3f}.\n")
    else:
        add(f"The three tested rates bracketed F at {s['equivalent_count']} of four epochs. The four-epoch median of individually interpolated multipliers is unavailable.\n")
    add('## E7b · restored AdamW updates\n')
    add('Each cell gives median u after one / eight updates. Readouts pool squared norms in float64 across all tokens and all five times within each block. An em dash marks an unavailable measurement.\n')
    add('| Model | Epoch 20 | Epoch 60 | Epoch 100 | Epoch 160 |')
    add('|---|---:|---:|---:|---:|')
    for m in ('native','K1','K8','R1','R4','W1','W2','W3','T','T2','M4','N1','N1i','N1i-2x','N1i-4x'):
        row=[]
        for e in (20,60,100,160):
            x=u.get(('E7b',m,e))
            row.append(f"{x['u1']:.3f} / {x['u8']:.3f}" if x else '—')
        add('| '+m+' | '+' | '.join(row)+' |')
    add('\n| Epoch | u₈(R1) / u₈(N1) | u₈(R1) / u₈(N1i) |')
    add('|---:|---:|---:|')
    ratios={(r['epoch'],r['denominator']):r['ratio'] for r in s['b_ratios']}
    for e in sorted({i for i,_ in ratios}):
        add('| '+str(e)+' | '+' | '.join(f'{ratios[e,m]:.3f}' if (e,m) in ratios else '—' for m in ('N1','N1i'))+' |')
    absent=', '.join(f"{r['model']} {r['epoch']}" for r in s['inventory']['absent'])
    add(f"\nAvailable numbered checkpoints were inventoried before production. Missing model–epoch pairs were {absent}.\n")
    add('## Verification and compute\n')
    z=s['one_step']
    add(f"At N1i-2x epoch 60, the first fixed batch produced identical loss ({z['candidate_loss']:.9f}), CUDA RNG state, and {z['exact']}/{z['compared']} model, AdamW and EMA tensors using the measurement update and the repository’s train_one_epoch. The restored group rates were 5e−5, 5e−5 and 1e−4. Each restored optimizer used the recorded AdamW age of 635 updates per completed epoch.\n")
    add('The readout bank uses the first 256 Part B images at t = 0.1, 0.3, 0.5, 0.7 and 0.9 with their recorded noise. FFN inputs and reference outputs were captured before any update. The 50 training batches are disjoint from the readout and the four held-out loss batches. E7a and E7b share the first eight training batches with E7c. Native recipe RNG draws were replayed from the recorded per-batch CUDA states. The JSON records indices and SHA256 digests for images, sampled times, scaled noise and labels.\n')
    add('All readouts and collapsed-model gradients use strict float32. Factor products and reductions use float64. Updates and held-out loss evaluation use recipe bf16 autocast. Each live model and both shadow EMAs were discarded.\n')
    b=s['budget']
    hours=sum(int(x['ElapsedRaw']) for x in s['accounting'])/3600
    jobs=', '.join(x['JobIDRaw'] for x in s['accounting'])
    add(f"All jobs used one NVIDIA H200 each under `torch_pr_637_tandon_advanced`. Including both probes, the projected cost was {b['projection_hours']:.3f} GPU-hours, the combined wall limit including elapsed probe time was {b['wall_cap_hours']:.3f}, and Slurm charged {hours:.3f}. Jobs were {jobs}.\n")
    add(f"Raw rows, stream manifests, job outputs and source are under `{s['raw_root']}/` on Torch. The [verifier](../../../studies/ode_properties_20261202/stepsize/verify.py) recomputes the published rows and reading inputs from those records.")
    with (dest/'stepsize-execution.md').open('x') as f:
        f.write('\n'.join(docs)+'\n')


if __name__=='__main__':
    render(Path(sys.argv[1]))
