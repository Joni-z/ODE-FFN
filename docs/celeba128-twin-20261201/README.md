# CelebA128 · W3 with the ISRU response removed

The twin (`--ffn diag_linear --ode_hidden_dim 3071`) tests whether W3 benefits from its ISRU response at image scale. It retains both of W3’s learned diagonal vectors, the input and output projections, and the SiLU between flows. Each flow computes `y + p * y`. At any parameter values the two factors `1 + p` can be folded into the adjacent projections, giving an ordinary ungated SiLU MLP of width 3071. During training the vectors remain separate parameters.

## CPU proof

From the repository root, with the project Python environment active:

```sh
python -B tests/check_celeba_twin.py --device cpu --output docs/celeba128-twin-20261201/cpu.json
python -B tests/check_celeba_twin_results.py
python -B scripts/submit_celeba_ablation.py --study twin --dry-run
```

All 183 initial tensors matched W3. With the identity response, W3 and T produced identical float64 outputs. Folding the scalings into an ungated MLP changed the output by at most 4.219e-15. The [CPU receipt](cpu.json) also records the parameter counts (4,723,198 per block and 130,402,536 total) and the nine historical model/configuration replays. Local collector fixtures reproduced both earlier studies’ published CSV and JSON files byte for byte.

## Schedule and outputs

The dry run previews eight 20-epoch stages from scratch at seed 0. Each stage depends on the preceding training stage and has its own dependent FID50k evaluation (EMA 0.9999, single-branch Heun50, batch 256). Before the PI launches from a reviewed commit, match the source to the CPU and CUDA receipts, check the 15 GPU-hour cap for 160 epochs, and verify E0 for native SwiGLU and K1.

The planned run directory is `/scratch/zz5070/ODE_FFN/runs/celeba/20261201-diag-linear-w3071-s0/`. It holds `operators-0000.pt` before the first update, `checkpoint-NNNN.pth` at each milestone, and `fid/epoch-NNNN/fid.json` for each score. The ledger and monitor belong under `/scratch/zz5070/ODE_FFN/operations/celeba-twin-20261201/training/`.

After launch, the PI registers the launch commit in the collector. The commands below then read the ledger and receipts:

```sh
python -B scripts/collect_celeba_ablation.py --study twin status
python -B scripts/collect_celeba_ablation.py --study twin results
```

Collection writes `results.csv` and `results.json` here. J compares T with [W3](../celeba128-width-20261130/results.csv) at each available milestone. G compares T with [native SwiGLU](../celeba128-wide-20261114/continuation-160/matched-FID.csv) at epochs 100, 120, 140 and 160. The first screen compares J at epochs 80 and 100. Stop if both absolute gaps are below 1.0 FID. Continue to 160 if the epoch-100 gap is at least 1.0 in magnitude and has the same sign at 80. Otherwise, screen again at 120 using epochs 100 and 120. If training reaches 160, both final verdicts use the registered 1.0-FID margin at epochs 120, 140 and 160. The launcher schedules all eight milestones; the PI monitors the screen and cancels the remaining stages on an early stop.

## Torch preflight and historical replay

Verify the source copy against the CPU receipt, time eight updates of the twin, then check the two historical epoch-160 checkpoints against their recorded FIDs. Each GPU check has its own allocation.

The Torch source copy matched all 26 files in the local CPU receipt (receipt SHA256 `99e9bdb7c43f78fd9eb4f48f81e103f1210de81feaa88b8b7302194b4f87a75d`). These are the commands submitted on the login node. The wrapper allows any of its registered GPU types.

```bash
set -eu
ops=/scratch/zz5070/ODE_FFN/operations/celeba-twin-20261201
cd "$ops/src"
export ODE_FFN_CODE="$PWD"
export SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
sbatch --parsable --time=30 --job-name=m0t-diag-linear slurm/celeba_twin.slurm preflight diag_linear
sbatch --parsable --time=45 --job-name=m0t-e0-native slurm/celeba_twin.slurm e0 swiglu 160
sbatch --parsable --time=50 --job-name=m0t-e0-k1 slurm/celeba_twin.slurm e0 isru_d 160
```

| Job | Measurement | Slurm ID |
|---|---|---:|
| Preflight | Twin, batch 256, eight optimizer updates, Heun50 | 25214373 |
| E0 | Native SwiGLU, epoch 160, FID50k | 25214374 |
| E0 | Dense K1, epoch 160, FID50k | 25214378 |

From the Mac mini worktree, collect the receipts after each phase finishes:

```bash
python -B scripts/collect_celeba_ablation.py --study twin preflight
python -B scripts/collect_celeba_ablation.py --study twin e0
```

After review, run the following from the clean checked-out launch commit **on Torch**, with the JiT environment active. The second command is for the PI. The epoch-100 screen requires the PI to check both FID receipts while downstream stages are queued or running.

```bash
python -B scripts/submit_celeba_ablation.py --study twin --dry-run
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced python -B scripts/submit_celeba_ablation.py --study twin --submit
```

### Measured cost on L40S

The preflight completed in 432 seconds. Eight optimizer updates at batch 256 gave a median steady update time of 0.173 s and a peak of 13.016 GiB. Single-branch Heun50 took 5.715 s per batch of 256. The collector projects **11.766 GPU-h** for 160 epochs with eight FIDs, below the 15 GPU-h cap. Using five of those eight stage pairs gives **7.354 GPU-h** for the epoch-100 screen. Both projections include stage setup and FID overhead. [Readiness](readiness.json) · [Timing inputs](timing.json)

### E0 at epoch 160

Both replays used one L40S and finished with Slurm exit code `0:0`. The checkpoint SHA256, seed 0, EMA 0.9999, Heun50 sampler, batch 256, 50,000 images and CelebA reference match the historical evaluations. Both absolute differences fall within the 0.300 FID tolerance. [Full-precision receipts](E0.json)

| Historical checkpoint | Recorded FID | Replay FID | Replay − recorded | Wall time |
|---|---:|---:|---:|---:|
| Native SwiGLU | 24.304 | 24.356 | +0.052 | 22 min 58 s |
| Dense K1 | 27.789 | 27.784 | −0.005 | 23 min 14 s |

Slurm accounting confirmed the advanced account for all three jobs. They waited 72, 71 and 70 seconds for the preflight, native and K1 allocations respectively. Raw receipts are under `$ops/preflight/diag_linear.json` and `$ops/e0/{swiglu,isru_d}/fid.json`. The training launcher was dry-run only in M0.

### Launch record

Claude submitted the run on 1 December 2026 at about 02:20 Shanghai time, under the user's 1 December authorization ([AGENTS.md](../../AGENTS.md)).

- Source commit `65dab59c608215b0dc6026606cd57a9b8f63a812`, checked out at `$ops/committed-65dab59c608215b0dc6026606cd57a9b8f63a812`. The launcher's gate passed there.
- Account `torch_pr_637_tandon_advanced`. 16 jobs, IDs 25217246 to 25217278: eight training stages and eight FID50k evaluations. Submitter output: `$ops/submit-20261201.log`.
- **The run is an epoch-100 screen** ([plan, Addendum 2](../../refine-logs/EXPERIMENT_PLAN.md#addendum-2-1-december-w3s-response-removed-twin-epoch-100-screen)). The chain is submitted to 160 so that it can continue without resubmission. If |T − W3| < 1.0 at both epoch 80 and epoch 100, Claude cancels the remaining stages.
- Progress: `python -B scripts/collect_celeba_ablation.py --study twin status`.

## Screen result (1 December): stopped

The registered rule stops the run when T − W3 is below 1.0 FID in absolute value at both epoch 80 and epoch 100. It was: **+0.026 at 80 and −0.755 at 100**. [Verified receipts and decision](screen.json)

| Epoch | Twin T | W3 | T − W3 | Native SwiGLU | T − native | W3 − native |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 80.909 | 77.893 | +3.016 | | | |
| 80 | 50.561 | 50.535 | +0.026 | | | |
| 100 | 35.783 | 36.538 | −0.755 | 35.918 | −0.134 | +0.620 |

- **Reading.** Removing W3's ISRU response makes no visible difference by epoch 100. At width 3071, as at width 1200 (R1), the response contributes nothing measurable, and the best ODE block on CelebA behaves as an ungated SiLU MLP of its width.
- **What the screen cannot say.** At epoch 100 the twin is level with SwiGLU (−0.134). W3 was also within the margin of SwiGLU at 100 (+0.620) and fell behind only later (+1.020 at 160). Whether SwiGLU's gate accounts for that later gap is not answered.
- **Jobs.** Epochs 20 to 100 completed with FIDs. The epoch-120 training stage was 28 minutes in when the screen fired and was left to finish, so its checkpoint exists without an FID. The other five jobs (FID 120; training and FID 140 and 160) were cancelled while pending. Epochs 20 to 60 are reported for completeness; FIDs above 50 are not compared.

## Continuation to epoch 160 (Addendum 3, 1 December)

Registered before any FID after epoch 100 existed ([plan, Addendum 3](../../refine-logs/EXPERIMENT_PLAN.md#addendum-3-1-december-continue-the-twin-to-epoch-160-to-test-swiglus-gate)). It tests whether SwiGLU's gate explains the gap W3 shows at epoch 160, with G = T − native judged on epochs 120, 140 and 160.

- The five jobs cancelled at the screen were resubmitted on 1 December at about 05:39 Shanghai time from the frozen checkout at `65dab59`, with the commands recorded in the ledger and the account `tandon_advanced`: FID 120 → 25246452, training 140 → 25246453, FID 140 → 25246454, training 160 → 25246456, FID 160 → 25246458.
- The epoch-120 training stage (25217269) had completed, so FID 120 and training 140 have no dependency.
- The ledger now lists the new IDs. The cancelled IDs stay in its `superseded` list with their reason, and the ledger before the change is kept as `training/launch.before-addendum3.json`. The collector's `status` and `results` phases read the updated ledger unchanged.

## Results at epoch 160 (Addendum 3)

All 16 ledger jobs completed with exit 0 (6.065 GPU-h in total). [Results](results.json) · [table](results.csv)

| Epoch | Twin T | W3 | Native SwiGLU | T − W3 | T − native |
|---:|---:|---:|---:|---:|---:|
| 100 | 35.783 | 36.538 | 35.918 | −0.755 | −0.134 |
| 120 | 30.301 | 30.430 | 29.476 | −0.129 | +0.825 |
| 140 | 27.583 | 27.193 | 25.986 | +0.390 | +1.597 |
| 160 | 25.502 | 25.323 | 24.304 | +0.179 | +1.199 |

Under the plan's rule (margin 1.0 FID on epochs 120, 140 and 160):

- **G = T − native is a difference** (+1.199 at 160, positive at 120 and 140). By the reading registered in Addendum 3, the remaining gap belongs to SwiGLU's gate: an ungated MLP of matched parameters trails SwiGLU.
- **J = T − W3 is negligible** (below 1.0 at all three epochs). Removing W3's ISRU response changes nothing measurable through epoch 160, as R1 showed at width 1200.

Together with R1, R4 and W1–W3: at matched parameters, the ODE block's deficit on CelebA comes from its narrower width and the missing gate, and its ISRU response contributes nothing measurable at width 1200 or 3071.
