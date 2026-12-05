"""Emit a self-contained Slurm sampling script on stdout; only submission allocates a GPU."""
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(path):
    with Path(path).open('rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 << 20), b''):
            digest.update(chunk)
        return digest.hexdigest()


def sample(row, dest):
    # Run once per frozen runtime so Python cannot reuse another arm's FFN module.
    import numpy as np
    import torch
    from PIL import Image

    code = Path(row['runtime'])
    for name, expected in row['source_sha256'].items():
        assert sha(code / name) == expected, name
    sys.path.insert(0, str(code))
    from denoiser import Denoiser

    ckpt = Path(row['checkpoint'])
    assert sha(ckpt) == row['checkpoint_sha256']
    state = torch.load(ckpt, map_location='cpu', mmap=True, weights_only=False)
    args = state['args']
    assert state['epoch'] + 1 == 160 and args.seed == 0 and args.ema_decay1 == .9999
    assert (args.sampling_method, args.num_sampling_steps, args.class_num, args.img_size) == ('heun', 50, 1, 128)
    assert args.cfg == 0 and args.noise_scale == .5 and args.ffn == row['arm']
    model = Denoiser(args)
    model.load_state_dict(state['model_ema1'], strict=True)
    model.cuda().eval()
    labels = torch.zeros(8, device='cuda', dtype=torch.long)
    torch.manual_seed(0)
    rng = torch.cuda.get_rng_state()
    initial = args.noise_scale * torch.randn(8, 3, args.img_size, args.img_size, device='cuda')
    noise_hash = hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()
    torch.cuda.set_rng_state(rng)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        pixels = model.generate(labels)
    assert torch.isfinite(pixels).all()
    images = ((pixels.float() + 1) / 2).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    strip = dest / (row['model'] + '.png')
    Image.fromarray(np.concatenate(images, axis=1)).save(strip)
    row.update(noise_sha256=noise_hash, strip_sha256=sha(strip), strip=strip.name,
               gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    return row


def batch():
    root = Path(__file__).resolve().parents[1]
    scratch = Path('/scratch/zz5070/ODE_FFN')
    ops = scratch / 'operations'
    rows = []
    for model, arm, study, label in [('native', 'swiglu', 'k1-4x-20261203', 'E0'),
                                     ('K1-4x', 'isru_d_4x', 'k1-4x-20261203', 'results'),
                                     ('R1-4x', 'linear_shell_4x', 'lr-controls-20261203', 'results'),
                                     ('N1', 'mlp', 'n1-20261202', 'results')]:
        folder = root / 'docs' / ('celeba128-' + study)
        results = json.loads((folder / 'results.json').read_text())
        evidence = folder / (label + '.json')
        record = json.loads(evidence.read_text())['arms'][arm]
        if label == 'results':
            record = record['fid']['160']
        runtime = ops / ('celeba-' + study) / ('committed-' + results['source_commit'])
        rows.append(dict(model=model, arm=arm, runtime=str(runtime), evidence=str(evidence.relative_to(root)),
                         checkpoint=record['checkpoint'], checkpoint_sha256=record['checkpoint_sha256'],
                         source_sha256={n: record['source_sha256'][n] for n in ('denoiser.py','model_jit.py','ffn.py')}))
    marker = 'END_FROZEN_' + 'SAMPLER_SOURCE'
    print(f'''#!/bin/bash
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --job-name=report4-examples
#SBATCH --gres=gpu:1
#SBATCH --partition=a100_tandon
#SBATCH --time=00:12:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --no-requeue
#SBATCH --output={ops}/report4-examples-%j.out
set -eu
dest={ops}/report4-examples-$SLURM_JOB_ID
mkdir "$dest"
source "{rows[0]['runtime']}/scripts/activate_torch.sh"
export PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1
cat >"$dest/sample.py" <<'{marker}'
{Path(__file__).read_text().rstrip()}
{marker}
cat >"$dest/inputs.json" <<'INPUTS'
{json.dumps(rows)}
INPUTS
for idx in 0 1 2 3; do python -B "$dest/sample.py" "$dest" "$idx"; done
python -B "$dest/sample.py" "$dest" receipt''')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        batch()
    else:
        dest, action = Path(sys.argv[1]), sys.argv[2]
        rows = json.loads((dest / 'inputs.json').read_text())
        if action == 'receipt':
            outputs = [json.loads((dest / (r['model'] + '.json')).read_text()) for r in rows]
            assert len({r['noise_sha256'] for r in outputs}) == 1
            result = dict(job_id=os.environ['SLURM_JOB_ID'], seed=0, samples_per_model=8, epoch=160,
                          ema_key='model_ema1', ema_decay=.9999, sampler='Denoiser.generate', heun_steps=50,
                          arithmetic='CUDA bf16 autocast, eager', rows=outputs)
            (dest / 'celeba-examples.json').write_text(json.dumps(result, indent=2) + '\n')
        else:
            out = sample(rows[int(action)], dest)
            (dest / (out['model'] + '.json')).write_text(json.dumps(out))
