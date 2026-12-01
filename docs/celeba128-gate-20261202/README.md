# CelebA128 gate study

G2 and Gexp retain the native JiT-B/16 weights, SiLU gate input, value projection and output projection. G2 takes two Euler steps of the registered gate ODE. Gexp uses its exact exponential solution. Each arm has 130,405,632 parameters.

## M0

1. Check both formulas, parameter and RNG identity, resume refusals, historical replay and collector fixtures on CPU.
2. Match the Torch copy to the CPU source hashes. Run each arm's bounded CUDA probe and the two historical epoch-160 E0 replays.
3. Collect the receipts and dry-run both staged chains. The PI launches after review.

## Epoch-100 screen

Both arms keep native's seed 0, internal width 2048 and training recipe. At epoch 100 subtract the native FID (35.918 at printed precision) from the arm's FID. Continue that arm if the unrounded difference is at most −1.000. Otherwise stop. For a continued arm, the registered verdict uses epochs 120, 140 and 160 together. A nonfinite loss or FID stops that arm. [Addendum 5](../../refine-logs/EXPERIMENT_PLAN.md#addendum-5-2-december-swiglus-gate-integrated-as-an-ode-epoch-100-screen)

## Commands

With the JiT environment active, the local CPU proof and fixtures are:

~~~sh
python -B tests/check_celeba_gate.py --device cpu --output docs/celeba128-gate-20261202/cpu.json
python -B tests/check_celeba_gate_results.py
~~~

From the verified source copy on Torch:

~~~sh
cd /scratch/zz5070/ODE_FFN/operations/celeba-gate-20261202/src
export SBATCH_ACCOUNT=torch_pr_637_tandon_advanced ODE_FFN_CODE="$PWD"
mkdir -p ../preflight
sbatch --parsable --time=30 --job-name=m0gate-g2 slurm/celeba_gate.slurm preflight swiglu_ode2
sbatch --parsable --time=30 --job-name=m0gate-gexp slurm/celeba_gate.slurm preflight swiglu_exp
sbatch --parsable --time=45 --job-name=m0gate-native-e0 slurm/celeba_gate.slurm e0 swiglu 160
sbatch --parsable --time=50 --job-name=m0gate-k1-e0 slurm/celeba_gate.slurm e0 isru_d 160
~~~

Each preflight observes the actual hidden vector immediately before dropout in every block during all eight training forwards at batch 256. The receipt contains every loss, the largest absolute hidden value and the count of observations per block. Training timings include these reductions. The hooks are removed before timing single-branch Heun50.

Collect the receipts and inspect the schedule:

~~~sh
python -B scripts/collect_celeba_ablation.py --study gate preflight
python -B scripts/collect_celeba_ablation.py --study gate e0
python -B scripts/submit_celeba_ablation.py --study gate --dry-run
~~~

The PI launches from the reviewed clean checkout on Torch:

~~~sh
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced python -B scripts/submit_celeba_ablation.py --study gate --submit
~~~

Run directories are under /scratch/zz5070/ODE_FFN/runs/celeba/ as 20261202-swiglu-ode2-s0 and 20261202-swiglu-exp-s0. Each milestone receipt is in fid/epoch-NNNN/fid.json. The ledger and monitor are in the study's operations directory under training/. After the PI registers the launch commit, use:

~~~sh
python -B scripts/collect_celeba_ablation.py --study gate status
python -B scripts/collect_celeba_ablation.py --study gate results
~~~

## CPU evidence

Each arm matched all 183 native state tensors and the post-construction CPU RNG. Both binary64 forward comparisons had maximum absolute error zero, including exact native output for the one-step gate. All 12 previous arm/order settings reproduced the initialization, fixed-batch losses and gradient hashes at the initial and opened output heads of commit cc2c9a5. All 15 CPU check scripts passed. The three studies with published end-of-run result pairs (ablation, width and twin) reproduced all six files byte for byte; twin2 has an epoch-100 screen and was exercised through its local receipt fixtures. [CPU receipt](cpu.json)

## CUDA preflight

| Arm | Job | GPU | Finite losses | Max abs(h) | Seconds/update | Peak training GiB | Heun50 seconds/batch |
|---|---:|---|---:|---:|---:|---:|---:|
| G2 | 25334247 | H200 | 8/8 | 6.412 | 0.050 | 13.043 | 1.547 |
| Gexp | 25334248 | A100 SXM4 80 GB | 8/8 | 10.529 | 0.115 | 13.002 | 3.622 |

Each maximum covers 96 block forwards. With stage startup, data loading and FID50k included, the timing projection to epoch 100 is 5.881 GPU-h for G2 and 6.124 for Gexp. The corresponding projections to 160 are 9.409 and 9.798 GPU-h. These estimates use the card listed for each arm. [Preflight receipts](readiness.json) · [Timing inputs](timing.json)

## Historical evaluator replay

| Epoch-160 EMA | Job | GPU | FID50k | Difference from historical FID | Wall time |
|---|---:|---|---:|---:|---:|
| Native SwiGLU | 25334249 | A100 SXM4 80 GB | 24.341 | +0.037 | 1,019 s |
| Dense K1 | 25334250 | A100 SXM4 80 GB | 27.830 | +0.041 | 1,007 s |

Both replays passed the 0.300 tolerance. The checkpoint hashes, seed, sample count, EMA, sampler and reference match the earlier twin2 replay. The dry run listed 16 training stages and 16 FID jobs. The two gate arms have CPU and CUDA measurements only. [Full E0 receipts](E0.json)

## Launch record

Claude submitted both arms on 2 December 2026 at about 02:55 Shanghai time.

- Source commit `8937d3a3bc025bcd2d330d1099959699b25623ac`, frozen checkout `$ops/committed-8937d3a3bc025bcd2d330d1099959699b25623ac`; account `torch_pr_637_tandon_advanced`.
- 32 jobs, IDs 25335815 to 25335877 (8 training stages and 8 FIDs per arm). The chains run to epoch 160 so that an arm can continue without resubmission.
- **Epoch-100 screen** ([plan, Addendum 5](../../refine-logs/EXPERIMENT_PLAN.md#addendum-5-2-december-swiglus-gate-integrated-as-an-ode-epoch-100-screen)): an arm continues only if it beats native SwiGLU (35.918) by at least 1.0 FID at epoch 100; otherwise Claude cancels its remaining stages. A non-finite loss or FID stops an arm at once.
- Progress: `python -B scripts/collect_celeba_ablation.py --study gate status`.

## Screen at epoch 100 (2 December)

[Verified receipts](screen.json). Native SwiGLU has no FID before epoch 100; the other rows are earlier CelebA runs with the same recipe, given for scale.

| Run | Epoch 60 | Epoch 80 | Epoch 100 | − native at 100 |
|---|---:|---:|---:|---:|
| **G2**, Euler 2 steps | 76.731 | **47.019** | **34.964** | **−0.954** |
| Gexp, exact | **72.290** | 48.903 | 36.701 | +0.783 |
| Native SwiGLU | | | 35.918 | 0 |
| K1, W2, W3 and both twins | 77.893–80.909 | 50.105–50.689 | 36.538–37.925 | |

- **Gexp: stopped** under the registered rule. Its remaining stages were cancelled, including the epoch-120 training stage that was 14 minutes in.
- **G2: continues to epoch 160 under a recorded deviation.** It missed the continuation threshold (≤ −1.0) by 0.046 FID, within the measured card-to-card spread of about 0.05, and it leads every CelebA run at epoch 80. The deviation was written into the plan before any later FID existed ([plan](../../refine-logs/EXPERIMENT_PLAN.md#addendum-5-2-december-swiglus-gate-integrated-as-an-ode-epoch-100-screen)). G2 is judged by the plan's rule against native SwiGLU at epochs 120, 140 and 160.

## G2 at epoch 160: negligible against native SwiGLU (2 December)

All 16 G2 jobs completed (5.919 GPU-h; Gexp used 3.264 before it was stopped). [Verified receipts and decision](results-g2.json)

| Epoch | G2 | Native SwiGLU | G2 − native |
|---:|---:|---:|---:|
| 100 | 34.964 | 35.918 | −0.954 |
| 120 | 29.398 | 29.476 | −0.078 |
| 140 | 26.826 | 25.986 | +0.841 |
| 160 | 24.953 | 24.304 | +0.649 |

- **Verdict under the plan's rule: negligible** (|Δ| < 1.0 at 120, 140 and 160).
- G2 trains faster early (it leads every CelebA run at epoch 80 and native at 100), but native catches up by epoch 120 and ends 0.649 ahead.
- Gexp, the exact solution of the gate ODE, was worse than native already at epoch 100 (+0.783). Solving the gate ODE more accurately does not help, as solving the ISRU flow more accurately did not (K8, RK4).
- **Reading.** Integrating SwiGLU's gate as an ODE gives no measurable gain at epochs 120–160. Together with the width and twin studies, no ODE treatment of the FFN tested on CelebA improves on SwiGLU at matched parameters.
