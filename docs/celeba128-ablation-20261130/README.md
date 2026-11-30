# CelebA128 shell and width controls

R1 isolates the ISRU response. It uses the wide K1 shell and initial weights, with each internal map reduced to `y + Py`. R4 isolates width within native SwiGLU. It uses JiT’s gated FFN at inner width 1200. Both models use the existing native and K1 trajectories as references. [Experiment plan](../../refine-logs/EXPERIMENT_PLAN.md)

| Arm | CLI | Total parameters | Run directory under `/scratch/zz5070/ODE_FFN/runs/celeba/` |
|---|---|---:|---|
| R1 | `--ffn linear_shell --ode_hidden_dim 1200` | 130,402,560 | `20261201-linear-w1200-s0/` |
| R4 | `--ffn swiglu_narrow --ode_hidden_dim 1200` | 106,939,776 | `20261201-swiglu-w1200-s0/` |

## Results at epoch 160

Both arms finished all eight training stages and all eight FID50k evaluations. All 32 Slurm jobs completed with exit code 0. The collector checks each receipt before using it:
- the evaluation source hashes match commit `9bb73f5`;
- the job IDs match the launch ledger;
- every run used seed 0, EMA 0.9999, 50,000 images, batch 256 and single-branch Heun50;
- every run logged epochs 1–160 exactly once.

The native and K1 columns are the earlier [matched 160-epoch runs](../celeba128-wide-20261114/continuation-160/matched-results.md). [Full-precision scores, checkpoint hashes, job records and decision](results.json) · [table for epochs 20–160](results.csv)

| Epoch | Native SwiGLU | K1 | R1 | R4 | R1 − K1 | A = R4 − native | D = K1 − native | A/D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 (screen only) | 35.918 | 37.925 | 37.119 | 39.840 | −0.805 | 3.922 | 2.007 | 1.954 |
| 120 | 29.476 | 32.502 | 31.806 | 32.911 | −0.696 | 3.435 | 3.026 | 1.135 |
| 140 | 25.986 | 29.629 | 29.029 | 29.869 | −0.600 | 3.883 | 3.643 | 1.066 |
| 160 | 24.304 | 27.789 | 27.038 | 28.001 | −0.751 | 3.698 | 3.485 | 1.061 |

The [plan's decision rule](../../refine-logs/EXPERIMENT_PLAN.md#decision-rule-fixed-before-any-new-result) uses a margin of 1.0 FID and judges each contrast on epochs 120, 140 and 160 together.

- **Q1 is negligible.** |R1 − K1| < 1.0 at all three milestones. Inside the width-1200 shell, replacing the ISRU response with the linear map (I + P)y does not move FID by the margin. R1 is lower than K1 at every milestone, so removing the response does not hurt. In the plan's reading, the ODE response contributes nothing measurable inside this shell, and the gap to native SwiGLU belongs to the shell.
- **Q2 is a difference, and A ≥ D/2 at epoch 160.** Narrowing native SwiGLU to inner width 1200 raises FID by A = 3.698 at epoch 160. A is positive at 120 and 140 as well. The whole K1 gap is D = 3.485, so A/D = 1.061: narrowing SwiGLU alone reproduces the full gap, not just half of it.
- **Descriptive only (not pre-registered):** at epoch 160, R1 is 0.964 below R4.

Limitations:
- One training seed. Epochs are matched; neither run is converged.
- **Mixed GPU types.**
  - Slurm placed stages on whichever eligible card was free: A100, H100, H200 or L40S. The GPU used for each FID is in its receipt.
  - In E0 the same evaluator on another card moved FID by at most 0.005. The later width-study E0 found 0.044 for the K1 checkpoint (L40S against H200), so about 0.05 is the better estimate. Both are far below the margin.
  - Training on different cards is not bitwise reproducible, as with any rerun.
- **R1's P is saved only at the eight milestone checkpoints** ([review note](../../handoffs/20261130-celeba-ablation-m0/REVIEW.md#notes)). Its P trajectory has not been extracted yet.

GPU time:
- R1 used 5.085 GPU-h: 3.121 for training and 1.964 for FID.
- R4 used 4.290 GPU-h: 2.899 and 1.391.
- Both are below the projection.

Reproduce the collection on Mac mini with SSH access to Torch:

```bash
python -B scripts/collect_celeba_ablation.py results
```

## Evidence before launch

The CPU replay uses the baseline continuation’s recorded source, `17b61a56af1174120e06cd01e25266625c277ce4`. The initial tensors, fixed-batch loss, and gradients for all 182 trainable parameter tensors match. R1 matches the entire K1 initial state, and R4 reproduces the native Xavier/zero-bias initialization rule at the narrower width. [CPU checks](cpu.json)

Eight optimizer steps per model on an A100 used batch 256. Each throughput measurement sampled a batch of 256 with single-branch Heun50. Training memory is peak allocated memory.

| Arm | Seconds/update | Seconds/sampling batch | Peak training GiB | Estimated GPU-h, 160 epochs and eight FIDs |
|---|---:|---:|---:|---:|
| Native | 0.111 | 3.593 | 12.999 | 9.850 |
| R1 | 0.112 | 3.691 | 12.427 | 9.892 |
| R4 | 0.097 | 3.114 | 11.321 | 9.461 |

The training estimate allows data loading and compute to overlap, using the slower of the measured compute rate and the four-worker CelebA data probe. The FID estimate includes 196 sampling batches plus per-FID overhead inferred from full detached evaluation allocations on the same GPU type. Each Slurm request adds 50% to its phase estimate and rounds up to a whole minute. [Raw CUDA checks and source hashes](readiness.json) · [Rates, calibration job IDs and time limits](timing.json)

E0 uses the same evaluator as every new milestone. The baseline and K1 replays read their historical epoch-160 EMA 0.9999 weights. Each uses seed 0, batch 256, the historical GPU type, and the official CelebA training reference. The scorer writes its results under `operations/celeba-ablation-20261130/e0/<ffn>/`. Acceptance requires both full-precision FID50k values to fall within 0.3 of the historical values.

Both replays passed. [Full-precision scores, checkpoint hashes and Slurm records](E0.json)

| Epoch-160 EMA | Original FID50k | Replay FID50k | GPU | Job | Allocation time |
|---|---:|---:|---|---:|---:|
| Native SwiGLU | 24.304 | 24.303 | NVIDIA H100 80GB HBM3 | 25088754 | 9m 25s |
| Wide K1 | 27.789 | 27.784 | NVIDIA L40S | 25088755 | 22m 21s |

## Staged launch on Torch

After review and merge, create a clean, detached checkout at the reviewed commit. Run these commands on the Torch login node in the project’s CUDA environment. Verify the printed commit is the one Claude reviewed.

```bash
base=/scratch/zz5070/ODE_FFN
ops="$base/operations/celeba-ablation-20261130"
git -C "$base/ODE-FFN" fetch origin main
revision=$(git -C "$base/ODE-FFN" rev-parse FETCH_HEAD)
printf '%s\n' "$revision"
git -C "$base/ODE-FFN" worktree add --detach "$ops/committed-$revision" "$revision"
cd "$ops/committed-$revision"
source scripts/activate_torch.sh
python -B scripts/submit_celeba_ablation.py --dry-run
```

Claude’s launch command for the reviewed checkout:

```bash
python -B scripts/submit_celeba_ablation.py --submit
```

The two arms are independent. For each arm, training starts from scratch and advances by 20 epochs per allocation. At each milestone, one dependency releases both the next training stage and the current FID job. The evaluator reads `checkpoint-NNNN.pth`. The trainer replaces `checkpoint-last.pth` atomically, so later saves preserve the numbered checkpoint. The recipe uses 635 updates/epoch, AdamW at 0.00005, five warmup epochs, two EMAs and a constant post-warmup learning rate.

Each run’s FID and checkpoint SHA256 are in `fid/epoch-NNNN/fid.json`. The submission ledger and queue monitor are in `$ops/training/launch.json` and `$ops/training/monitor.json`. Repeating the launch command reuses recorded job IDs. If a submission was interrupted before its ID could be recorded, reconcile the pending command with Slurm before resuming.

## Reproduce the M0 checks

Run from the source root with the JiT dependencies installed. `JIT_AUTHOR` points to the author checkout pinned in `UPSTREAM.json`. The historical native replay also needs the baseline commit available in Git.

```bash
d=docs/celeba128-ablation-20261130
python -B tests/check_celeba_ablation.py --device cpu --output "$d/cpu.json"
python -B tests/check_celeba_ablation_schedule.py
export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1
python -B tests/check_wide_ffn.py --device cpu --output "$d/regression-wide.json"
python -B tests/check_periodic_eval.py --output "$d/regression-periodic.json"
python -B tests/check_upstream.py --upstream "$JIT_AUTHOR"
python -B tests/check_midpoint_transfer.py
python -B tests/check_unconditional_sampler.py
```

The CPU control and existing regression tests ran on the Mac mini. The Torch M0 source copy was `/scratch/zz5070/ODE_FFN/operations/celeba-ablation-20261130/src`. GPU timing jobs 25088794 (native), 25088795 (R1), and 25088796 (R4) each used one GPU and eight optimizer steps. E0 jobs 25088754 (baseline) and 25088755 (K1) read the historical checkpoints. The collection commands are `python -B scripts/collect_celeba_ablation.py preflight` and `python -B scripts/collect_celeba_ablation.py e0`.
