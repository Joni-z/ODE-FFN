# CelebA128 step-rate controls: N1i-3x and N1i-12x

Addendum 11 trains N1i-4x's plain MLP at two other projection rates. One update of R1's linear factors moves the output about three times as far as a plain projection update, so R1 behaves like the plain MLP at 3 times the base rate and R1-4x like it at 12 times. [Addendum 11](../../refine-logs/EXPERIMENT_PLAN.md#addendum-11-8-december-the-plain-mlp-at-the-factored-models-effective-rates)

| Arm | FFN | Total parameters | Projection LR after warmup | Every other parameter |
|---|---|---:|---:|---:|
| N1i-3x | `mlp_init_3x` | 95,842,560 | 1.5e-4 | 5e-5 |
| N1i-12x | `mlp_init_12x` | 95,842,560 | 6e-4 | 5e-5 |

Both arms are N1i-4x except for the multiplier: seed 0, width 1200, R1's effective initial projections (formed in float64 and stored in float32), batch 256, five warmup epochs, constant base rate 5e-5, zero weight decay, EMA 0.9999, and FID50k with the single-branch Heun50 sampler every 20 epochs. The multiplier applies to the 24 projection matrices only. Both arms run straight to epoch 160 with no screen. The cap is 14 GPU-h of actual allocation for both.

| Contrast | Role | Reference |
|---|---|---|
| D = N1i-12x − R1-4x | primary | [R1-4x](../celeba128-lr-controls-20261203/results.csv) |
| E = N1i-3x − R1 | secondary | [R1](../celeba128-ablation-20261130/results.csv) |
| N1i-12x − N1i-4x, N1i-3x − N1i-4x | descriptive | [N1i-4x](../celeba128-overparam-20261203/results.csv) |

The verdict uses the plan's rule: a margin of 1.000 FID at 160, with the same sign at 120 and 140. Cancel an arm only on non-finite loss or an execution failure, with no rerun under changed settings.

## Reproduce M0

From this checkout in the local JiT environment, with one CPU thread per script:

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1
python -B tests/check_celeba_steplr_results.py
python -B tests/check_celeba_steplr.py --output docs/celeba128-steplr-20261208/cpu.json --suite <exit codes of the other tests/check_*.py>
~~~

On Torch, the source directory holds exactly the 40 files of `source_hashes(ROOT, 'steplr')` and is verified against `../staged.sha256`:

~~~sh
cd /scratch/zz5070/ODE_FFN/operations/celeba-steplr-20261208/src
sha256sum -c --quiet ../staged.sha256
export ODE_FFN_CODE="$PWD" SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
for arm in mlp_init_3x mlp_init_12x; do
  sbatch --parsable --constraint=h200 --time=30 --job-name="m0sl-$arm" slurm/celeba_steplr.slurm preflight "$arm"
done
for arm in swiglu isru_d; do
  sbatch --parsable --time=50 --job-name="m0sl-e0-$arm" slurm/celeba_steplr.slurm e0 "$arm" 160
done
~~~

Collect locally after the allocations complete:

~~~sh
python -B scripts/collect_celeba_ablation.py --study steplr preflight
python -B scripts/collect_celeba_ablation.py --study steplr e0
python -B scripts/submit_celeba_ablation.py --study steplr --dry-run
~~~

## M0 measurements

All 25 CPU check scripts passed. Both arms reproduce `mlp_init`'s 159-tensor initial state and post-construction RNG exactly. After warmup, 90 and 44 tensors train at 5e-5 and the 24 projections at 1.5e-4 or 6e-4, all without weight decay; the grouping is N1i-4x's. Two float64 AdamW updates with identical fixed gradients left every non-projection update bitwise equal. The projection updates were 3 or 12 times the control's within 2.220e-16 and 1.110e-15, under the float64 storage-rounding bounds 1.328e-15 and 4.320e-15. All 22 earlier arm/order pairs and all nine earlier study definitions equal `main` at `4e1e964` (initial state, losses and gradient digests, optimizer groups). Every earlier study keeps its source and evaluator file inventory. Only the files edited here change digest. [CPU proof](cpu.json)

| Arm | H200 preflight job | GPU-seconds | Steady update (s) | Heun50 batch (s) | Peak training GiB | Loss, updates 1-8 |
|---|---:|---:|---:|---:|---:|---|
| N1i-3x | 25939879 | 156 | 0.040 | 1.273 | 10.542 | 1.120, 0.979, 1.065, 1.071, 0.851, 1.004, 0.926, 0.862 |
| N1i-12x | 25939880 | 101 | 0.040 | 1.264 | 10.547 | 1.120, 0.979, 1.065, 1.070, 0.850, 0.999, 0.916, 0.841 |

The preflight runs eight batch-256 updates at the post-warmup rates, so N1i-12x's projections train at 6e-4 from the first update. Every loss is finite. The first three losses agree because JiT's zero-initialized head and AdaLN hold the FFN gradients at zero in the first update. [Losses and rates](readiness.json)

Each arm's H200 step and Heun50 batch times are within 1.1 % of N1i-4x's preflight (ratios 1.010 and 1.008 for N1i-3x, 1.000 and 1.001 for N1i-12x), inside the 10 % tolerance. Both arms therefore reuse N1i-4x's stage seconds, so each stage gets the same Slurm limits as N1i-4x's launch: 74 minutes for training and 29 for FID50k. The inherited estimate is 9.061 GPU-h per arm to epoch 160. N1i-4x's 16 actual allocations to epoch 160 used 3.813 GPU-h, which projects **7.627 GPU-h** for both arms against the 14 GPU-h cap. [Timing](timing.json)

| Historical epoch-160 EMA | E0 job | GPU | FID50k | Difference from full-precision reference | GPU-seconds |
|---|---:|---|---:|---:|---:|
| Native SwiGLU | 25939881 | H200 | 24.305 | +1.058e-3 | 564 |
| Dense K1 | 25939882 | H200 | 27.836 | +4.704e-2 | 565 |

E0 was rerun, not reused. The steplr evaluator inventory differs from the overparam study's E0 in its wrapper and in eight file digests. Both receipts match the historical checkpoint SHA-256 values, seed, EMA, image count, batch, sampler and data reference of the overparam and K1-4x E0, and are within the 0.300 tolerance. [E0 receipts](E0.json)

All four M0 allocations completed with exit `0:0` on `torch_pr_637_tandon_advanced`: **1,386 GPU-seconds (0.385 GPU-h)**.

## Coordinator launch

After merging, freeze the merged commit on Torch and launch from that clean checkout. The preview lists 16 training stages and 16 FID50k stages, epochs 20 to 160 for each arm.

~~~sh
ops=/scratch/zz5070/ODE_FFN/operations/celeba-steplr-20261208
commit=<merged commit>
git clone -q https://github.com/Joni-z/ODE-FFN.git "$ops/committed-$commit"
cd "$ops/committed-$commit" && git checkout -q "$commit"
source scripts/activate_torch.sh
export SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
python -B scripts/submit_celeba_ablation.py --study steplr --dry-run
python -B scripts/submit_celeba_ablation.py --study steplr --submit
~~~

Then set `COMMITS['steplr']` in `scripts/collect_celeba_ablation.py` to the launch commit. `status` prints the allocated GPU-h against the 14 GPU-h cap and, at every milestone, D or E and the contrast with N1i-4x. Once 120, 140 and 160 exist, it also prints the verdict. `results` writes `results.json` and `results.csv` here.

~~~sh
python -B scripts/collect_celeba_ablation.py --study steplr status
python -B scripts/collect_celeba_ablation.py --study steplr results
~~~
