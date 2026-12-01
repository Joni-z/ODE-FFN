# CelebA128 · W2 with the ISRU response removed

T2 retains W2’s rank-192 input and output factors in each flow, its width of 2048, its parameter count and its initial tensors. Replacing the ISRU response with the identity gives an ungated SiLU MLP with both linear residual maps folded into the adjacent projections.

## Screen and launch

At epochs 80 and 100 compare T2 with W2 on the same milestones (W2 FID 50.689 and 37.107). Stop the chain if both absolute differences are below 1.0. Continue to 160 if the difference at 100 is at least 1.0 in magnitude and has the same sign as at 80. Otherwise apply the same test at 100 and 120. If the run continues, J2 compares T2 with W2 and G2 compares T2 with native SwiGLU at 120, 140 and 160. [Registered rule](../../refine-logs/EXPERIMENT_PLAN.md#addendum-4-1-december-w2s-response-removed-twin-epoch-100-screen)

The PI launches from the reviewed, clean commit on Torch with the JiT environment active. The full schedule contains eight 20-epoch training stages at seed 0 and eight FID50k allocations. The PI checks the screen when both FIDs arrive and stops downstream work if the rule calls for it.

```sh
python -B scripts/submit_celeba_ablation.py --study twin2 --dry-run
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced python -B scripts/submit_celeba_ablation.py --study twin2 --submit
```

The run directory is `/scratch/zz5070/ODE_FFN/runs/celeba/20261201-lowrank-linear-w2048-r192-s0/`. It holds 48 initial factor tensors in `operators-0000.pt`, full milestone files `checkpoint-NNNN.pth`, and EMA 0.9999 evaluations in `fid/epoch-NNNN/fid.json`. The ledger and monitor use `/scratch/zz5070/ODE_FFN/operations/celeba-twin2-20261201/training/`. After the PI registers the launch commit, use these commands from the local checkout:

```sh
python -B scripts/collect_celeba_ablation.py --study twin2 status
python -B scripts/collect_celeba_ablation.py --study twin2 results
```

## M0 checks

1. Run the CPU equivalence, initialization, historical replay and collector checks.
2. Verify the source copy against the CPU proof before the CUDA preflight and the two historical FID replays.
3. Collect the raw receipts with the study’s preflight and E0 phases, then check the launcher's dry run.

The [CPU proof](cpu.json) records all 207 initial state tensors equal to W2's, 4,718,592 parameters per block, 130,347,264 in total, and equal native backbone and RNG fingerprints. At float64 the W2 identity-response error was zero and the maximum error after folding both linear maps into the SiLU MLP was `1.510e-14`. Eleven existing arm/order configurations reproduced the initial tensors, losses and gradients of commit `255fe2bdc07aaae1504320310eaf8fd84a24e911`. The local collector fixtures regenerated all six published JSON/CSV files for the ablation, width and first twin studies byte for byte.

From the project environment on the Mac mini:

```sh
python -B tests/check_celeba_twin2.py --device cpu --output docs/celeba128-twin2-20261201/cpu.json
python -B tests/check_celeba_twin2_results.py
python -B tests/check_celeba_twin_results.py
```

On Torch, the source copy matched all 28 hashes in the CPU receipt before submission. The following commands submitted only the preflight and the two E0 measurements:

```sh
cd /scratch/zz5070/ODE_FFN/operations/celeba-twin2-20261201/src
export ODE_FFN_CODE="$PWD" SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
mkdir -p ../preflight
sbatch --parsable --time=30 --job-name=m0t2-lowrank slurm/celeba_twin2.slurm preflight lowrank_linear
sbatch --parsable --time=45 --job-name=m0t2-native-e0 slurm/celeba_twin2.slurm e0 swiglu 160
sbatch --parsable --time=50 --job-name=m0t2-k1-e0 slurm/celeba_twin2.slurm e0 isru_d 160
```

Raw receipts are under `/scratch/zz5070/ODE_FFN/operations/celeba-twin2-20261201/`: `preflight/lowrank_linear.json` and `e0/{swiglu,isru_d}/fid.json`. Collect them from the Mac mini checkout:

```sh
python -B scripts/collect_celeba_ablation.py --study twin2 preflight
python -B scripts/collect_celeba_ablation.py --study twin2 e0
```

The first preflight (25259773) finished the eight-step probe but failed to write its receipt because the destination directory was missing. After creating the directory, the same source and command were used for 25260755. Only that retry supplies the preflight timings.

## Measured readiness

| Job | GPU | Measurement | Wall time |
|---|---|---|---:|
| 25260755 | A100 SXM4 80 GB | T2 preflight, 8 optimizer updates at batch 256 | 220 s |
| 25259774 | H200 | Native epoch-160 FID 24.305, difference from its historical record +0.001 | 562 s |
| 25259775 | A100 SXM4 80 GB | K1 epoch-160 FID 27.830, difference from its historical record +0.041 | 1,048 s |

Both E0 runs used the historical checkpoint bytes, seed 0, EMA 0.9999 and single-branch Heun50 for 50,000 images. Both passed the 0.300 FID tolerance. [Full E0 receipts](E0.json)

At batch 256, the measured T2 update took 0.121 s and training peaked at 14.201 GiB. Heun50 took 4.055 s per batch. Including data loading, stage startup and FID overhead, the A100 projection is **6.315 GPU-h through epoch 100** with five FIDs, or **10.104 GPU-h through epoch 160** with eight. The dry run printed eight training allocations and eight FID allocations. Formal training awaits PI review. [CUDA proof](readiness.json) · [Timing inputs](timing.json)

## Launch record

Claude submitted the run on 1 December 2026 at about 07:50 Shanghai time, under the user's 1 December authorization.

- Source commit `2911e0dc58211390f4df273448929f8b86922de7`, frozen checkout `$ops/committed-2911e0dc58211390f4df273448929f8b86922de7`; account `torch_pr_637_tandon_advanced`.
- 16 jobs, IDs 25264024 to 25264055. The chain runs to epoch 160 so that it can continue without resubmission.
- **Epoch-100 screen** ([plan, Addendum 4](../../refine-logs/EXPERIMENT_PLAN.md#addendum-4-1-december-w2s-response-removed-twin-epoch-100-screen)): if |T2 − W2| < 1.0 at both epoch 80 and epoch 100, Claude cancels the remaining stages.
- Progress: `python -B scripts/collect_celeba_ablation.py --study twin2 status`.

## Screen result (1 December): stopped

The registered rule stops the run when T2 − W2 is below 1.0 FID in absolute value at both epoch 80 and epoch 100. It was: **−0.092 at 80 and −0.346 at 100**. [Verified receipts and decision](screen.json)

| Epoch | Twin T2 | W2 | T2 − W2 | Native SwiGLU | T2 − native | W2 − native |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 82.549 | 79.247 | +3.302 | | | |
| 80 | 50.597 | 50.689 | −0.092 | | | |
| 100 | 36.761 | 37.107 | −0.346 | 35.918 | +0.844 | +1.189 |

- **Reading.** Removing W2's ISRU response makes no visible difference by epoch 100. The response contributes nothing measurable at width 2048 with a rank-192 coupling operator, as at width 1200 (dense, R1) and width 3071 (diagonal, the W3 twin).
- **Jobs.** Epochs 20 to 100 completed with FIDs. The epoch-120 training stage was 28 minutes in when the screen fired and was left to finish. The other five jobs (FID 120; training and FID 140 and 160) were cancelled while pending. FIDs above 50 are not compared.
