# CelebA128 overparameterization screens

Four seed-0 arms use N1's CelebA128 recipe with batch 256, constant base learning rate 5e-5 after five warmup epochs, zero weight decay, and a detached FID50k every 20 epochs. The initial launch covers epochs 20 through 100. [Addenda 6 and 7](../../refine-logs/EXPERIMENT_PLAN.md#addendum-7-3-december-why-does-the-linear-operator-help-controls-for-n1-and-n2)

| Arm | FFN | Parameters per block | Total model parameters | Projection LR after warmup |
|---|---|---:|---:|---:|
| N1i | `mlp_init` | 1,843,200 | 95,842,560 | 5e-5 |
| N1i-2x | `mlp_init_2x` | 1,843,200 | 95,842,560 | 1e-4 |
| N1i-4x | `mlp_init_4x` | 1,843,200 | 95,842,560 | 2e-4 |
| N2 | `swiglu_linear` | 8,917,760 | 180,737,280 | 5e-5 |

Each MLP starts from R1's effective projection matrices, formed in float64 and stored in float32. The multiplier applies to the 24 FFN matrices only. N2 adds a bias-free 2048 × 2048 residual linear map to native SwiGLU. Folding this map into the output projection restores the native inference parameter count of 4,723,456 per block. All totals include the 49,152 frozen position entries.

An MLP qualifies for continuation if its FID is at most 1.000 above R1 at **both** 80 and 100. N2 qualifies if it is at least 1.000 below native at 100. Status uses the full-precision historical FIDs and shows the allocated screen and continuation GPU-hours from Slurm. The four-screen empirical launch gate is 15 GPU-hours. The actual screen allocation cap is 18 GPU-hours. The inherited projection sets individual job time limits and the 15 GPU-hour limit per arm through epoch 160.

## Reproduce M0

From this worktree in the JiT environment, with at most two CPU threads:

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1
python -B tests/check_celeba_overparam.py --output docs/celeba128-overparam-20261203/cpu.json
python -B tests/check_celeba_overparam_results.py
~~~

For the CUDA probes and E0, use the Torch source directory verified against `../staged.sha256`. The H200 constraint pairs the four speed probes with the historical N1 and G2 H200 probes.

~~~sh
cd /scratch/zz5070/ODE_FFN/operations/celeba-overparam-20261203/src
export ODE_FFN_CODE="$PWD" SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
for arm in mlp_init mlp_init_2x mlp_init_4x swiglu_linear; do
  sbatch --parsable --constraint=h200 --time=30 --job-name="m0op-$arm" slurm/celeba_overparam.slurm preflight "$arm"
done
for arm in swiglu isru_d; do
  sbatch --parsable --time=50 --job-name="m0op-e0-$arm" slurm/celeba_overparam.slurm e0 "$arm" 160
done
~~~

Collect from the local JiT environment after accounting shows the allocations completed:

~~~sh
python -B scripts/collect_celeba_ablation.py --study overparam preflight
python -B scripts/collect_celeba_ablation.py --study overparam e0
python -B scripts/submit_celeba_ablation.py --study overparam --dry-run
~~~

## Coordinator launch

On Torch, use a clean checkout of the reviewed source with the M0 evidence. Preview lists 20 training stages and 20 FIDs. Register the commit in the collector after submitting.

~~~sh
export SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
python -B scripts/submit_celeba_ablation.py --study overparam --submit
~~~

To inspect decisions and hours, use the checkout containing the registered commit:

~~~sh
python -B scripts/collect_celeba_ablation.py --study overparam status
python -B scripts/collect_celeba_ablation.py --study overparam results
~~~

After reviewing an arm's epoch-80 and epoch-100 receipts, the coordinator can add that arm's remaining stages from the original launch checkout. For example, the preview below lists only epochs 120, 140 and 160 for N1i-2x, with the first stage depending on the original epoch-100 job. Replace the arm with the one selected for continuation.

~~~sh
python -B scripts/submit_celeba_ablation.py --study overparam --continue-arm mlp_init_2x --dry-run
python -B scripts/submit_celeba_ablation.py --study overparam --continue-arm mlp_init_2x --submit
~~~

## M0 measurements

All 19 CPU check scripts passed. The R1/N1i FFN comparison over 12 blocks gave maximum relative infinity errors of 2.161e-6 in float32 and 4.347e-8 with the stored weights promoted to float64. The unrounded float64 product gave 4.439e-15. N2's maximum absolute collapse errors were 2.980e-6 in float32 and 5.218e-15 in float64. [Full CPU checks](cpu.json)

| Arm | H200 preflight job | GPU-seconds | Steady update (s) | Heun50 batch (s) | Peak training GiB | Empirical screen GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| N1i | 25438867 | 166 | 0.041 | 1.253 | 10.543 | 3.261 |
| N1i-2x | 25438868 | 81 | 0.041 | 1.258 | 10.547 | 3.240 |
| N1i-4x | 25438869 | 73 | 0.040 | 1.263 | 10.547 | 3.206 |
| N2 | 25438870 | 114 | 0.061 | 1.971 | 15.088 | 4.518 |

All 32 batch-256 updates had finite losses. For each arm, the projection multiplies the control’s completed epoch-100 training seconds by the ratio of H200 training step times. It separately multiplies the control’s FID seconds by the ratio of H200 Heun50 batch times. The control allocations include the original jobs’ mixture of GPU types and staging overhead. [Per-update losses and source hashes](readiness.json)

- The MLPs use N1 preflight 25415483 and the ten allocations 25419016–25419025. Five training stages used 7,824 seconds and five FIDs used 3,814 seconds.
- N2 uses G2 preflight 25334247 and the ten allocations 25335815–25335824. Five training stages used 8,330 seconds and five FIDs used 4,861 seconds.
- The four empirical projections total **14.225 GPU-h**, below the registered 15 GPU-h gate. The inherited screen projection is **23.036 GPU-h**. Its per-arm epoch-160 values range from 9.061 to 9.456 GPU-h and still set the Slurm limits. Actual use depends on the allocated GPUs. [Full-precision timing and calibration jobs](timing.json)

| Historical epoch-160 EMA | E0 job | GPU | FID50k | Difference from full-precision reference | GPU-seconds |
|---|---:|---|---:|---:|---:|
| Native SwiGLU | 25438871 | H100 80 GB | 24.303 | −1.003e-4 | 545 |
| Dense K1 | 25438872 | L40S | 27.789 | −1.862e-6 | 1,336 |

Both E0 checks passed the 0.300 tolerance with matching historical checkpoint hashes and evaluation settings. All six M0 allocations completed with exit `0:0` and used **2,315 GPU-seconds (0.643 GPU-h)**. Training remains at the pre-submission review stage. [E0 receipts](E0.json)

## Screen at epoch 100 (3 December)

All 40 jobs completed with no failure, 12.184 GPU-h. FID50k, read with the collector's `status` phase.

| Epoch | native | R1 | N1 | N1i | N1i-2x | N1i-4x | N2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | | 358.063 | 362.117 | 364.012 | 342.293 | 370.958 | 347.451 |
| 40 | | 229.584 | 284.204 | 281.099 | 213.739 | 210.093 | 248.612 |
| 60 | | 84.843 | 84.037 | 111.213 | 88.570 | 77.967 | 82.581 |
| 80 | | 51.322 | 56.288 | 61.800 | 52.353 | 49.251 | 51.041 |
| 100 | 35.918 | 37.119 | 41.852 | 45.266 | 36.841 | **35.624** | 35.365 |

| Arm | Registered screen | Decision |
|---|---|---|
| N1i | +10.478 at 80, +8.146 at 100 against R1 | stop |
| N1i-2x | +1.031 at 80, −0.278 at 100 | stop. It misses the limit of +1.0 at epoch 80 by 0.031, and the rule is applied as registered |
| N1i-4x | −2.071 at 80, −1.495 at 100 | continue to 160 |
| N2 | −0.553 against native at 100 | stop (the limit is −1.0) |

- **Initialization does not explain R1's advantage.** N1i starts from R1's exact initial function and is worse than N1.
- **The learning rate can.** With the same start and a 4 times larger FFN learning rate, the plain MLP is ahead of R1 at 80 and 100. The registered reading waits for epoch 160.
- N2 is not worse than native SwiGLU and does not reach the screen limit.

**Continuation of N1i-4x.** Submitted on 3 December as jobs 25480854, 25480901 to 25480904 and 25480906, from the frozen checkout at `4be8ddf`. The first stage was submitted without its dependency on 25441214: that job had completed (0:0) and Slurm had already purged it, so the dependency was refused. The command is otherwise the recorded one. The ledger before the change is `training/launch.before-continuation.json`.

## N1i-4x at epoch 160 (3 December)

All 46 jobs completed, 13.431 GPU-h in total (cap 18). [Full precision](results.json) · [table](results.csv)

| Epoch | native | R1 | N1 | **N1i-4x** | N1i-4x − R1 | N1i-4x − N1 | N1i-4x − native |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 35.918 | 37.119 | 41.852 | 35.624 | −1.495 | −6.228 | −0.294 |
| 120 | 29.476 | 31.806 | 36.452 | 30.275 | −1.530 | −6.177 | +0.799 |
| 140 | 25.986 | 29.029 | 32.664 | 27.657 | −1.373 | −5.007 | +1.671 |
| 160 | 24.304 | 27.038 | 30.852 | **25.721** | −1.317 | −5.131 | +1.417 |

- **Registered verdict against R1: a difference, N1i-4x better.** The plain MLP without the operator does not only close R1's advantage, it reverses it when its FFN learning rate is 4 times larger.
- **Reading of Addendum 7.** R1's advantage over N1 was an effective learning rate, for the factors tested. Initialization is excluded: N1i, with R1's exact initial function and the recipe's rate, was worse than N1 at epoch 100.
- **Against native SwiGLU** (130,405,632 parameters, rate 5e-5) N1i-4x (95,842,560 parameters) is a difference, worse by 1.417 at 160. Native was not given the larger rate. Addendum 8 (S4) tests that.
- One seed, and one factor grid (1, 2, 4) on the two FFN projections.

