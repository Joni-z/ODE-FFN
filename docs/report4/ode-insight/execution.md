# Part 1 execution

Part 1 is complete. [Operator statistics](operators.csv) cover seven initializations and all 54 trained milestones. [Flow measurements](flow.csv) cover 15 model/epoch combinations, with an explicit unavailable row for the W2 twin at epoch 160. [Solver comparisons](consistency.csv) include 780 FFN/velocity rows and both FID10k scores. [The manifest](results.json) binds the measurements to their inputs, model identities, source hashes and Slurm records. It includes 90 sets of inputs to the registered readings.

The [Part C precision control](consistency-fp32.csv) adds FP32 solver measurements for K1 and W3 and a same-card BF16 versus FP32 one-step comparison for each. The accepted BF16 table is unchanged.

The [four-step-trained midpoint control](midpoint-consistency.csv) reports FP32 FFN and velocity changes from the stored four-step model and four paired BF16 FID10k measurements. The final section lists the inputs to the registered readings and GPU time.

## Paired FID10k, 2 December 2026

The epoch-160 dense K1 EMA scored 29.174 with the stored one-step flow and 358.237 with eight hidden Euler substeps per flow (difference +329.063). Both jobs used the same A100-SXM4-80GB GPU type, CUDA BF16 eager mode, 10,000 samples, Heun50, seed 0 and the deterministic CelebA train reference. Both recorded the same initial CUDA RNG digest and checkpoint digest. On the 2,048 fixed training inputs over five times, the eight-step network's relative velocity change was 37.478%. For W3, eight Euler substeps changed velocity by 0.699% on the same inputs. At K=1, the maximum absolute difference across every example, FFN and velocity was exactly zero for both K1 and W3.

## Round 2 checkpoint, 2 December 2026

**The first pass stopped at the compiled K=1 reproduction check.** Part A is complete: 1,356 float64 operator rows for 54 trained milestones and seven initialization sets. At that stop, the 2,048-image B and C evaluations and both FID10k scores were outstanding. The bank allocation was still pending when the check failed.

Probe 25379433 reproduced native velocity bitwise on a 32-example CUDA/BF16 eager batch for both K1 and W3. On the evaluation path with compiled JiT blocks, job 25379672 compared the K1 epoch-160 EMA to explicit one-step Euler using the same noisy tensor and labels (eight examples, t=0.5, BF16 autocast, seed 0); the maximum absolute velocity difference was 0.03125. The K1 checkpoint matched the E0 SHA256. The log also reports that Dynamo reached its recompilation limit of eight with a BF16/Float input guard at JiTBlock.forward. The log does not establish causality. A local float64 comparison of the two one-step implementations passed exactly.

The study dispatcher exited at the failure and submitted no full B, C or FID jobs. Already-started Part A analyses finished. User holds on waiting allocations returned a scheduler error, so the outstanding bank and downstream calibration jobs for this study were cancelled. All round-2 allocations reached a terminal state. See [operator measurements](operators.csv) and the round-2 record in the operations directory at `at-stop/results.json`. Numerical readings are reserved for the PI.

## Measurement plan (rounds 1–3)

1. Inventory numbered checkpoints and seed-zero initial operators, verifying archived digests and checkpoint identity before scoring.
2. Time a one-GPU probe covering operator decomposition, fixed-input inference and generation. Check the explicit one-step solve against native K1 and W3.
3. Measure the approved A, B and C cells. Use the same 2,048 CelebA train images, flip decisions and Gaussian noise at every time and model. W2 and its twin additionally share an epoch-120 comparison. The twin's epoch-160 record is unavailable because the registered screen ended that trajectory at 120.
4. Check completeness, job accounting, source and input hashes, then collect one table per part. Interpretation belongs to the PI.

## Inputs and conventions

The initial K1 and R1 projections reconstructed on Torch with seed 0 matched all 24 matrices of K1's saved epoch-zero operator snapshot. The complete reconstructed FFN fingerprint was 6b157ee41d69030e3c76a8f9e8e4e2baa3e38d3e437139637cfb8ffbf69b96bb for both, matching the historical wide-run CPU receipt. The Mac mini's separate CPU proof records a different absolute fingerprint for both arms and confirms equality within its own runtime. A uses the actual Torch snapshot as the common reference. W1–W3 and their twins use their own saved initial tensors. Later points use model_ema1 (EMA 0.9999), with the numbered checkpoint digest compared to the archived receipt wherever one exists.

A counts W1's shared operator once per block. Entropy rank uses the distribution of singular values. The positive-real fraction is reported with both the evaluated eigenvalue count and the full operator width as denominator. A low-rank operator's nonzero spectrum comes from the inner rank-192 matrix. Full-operator maxima include its structural zero eigenvalues. The diagonal summary uses population standard deviation and linearly interpolated sample quantiles.

B and C use the same official training split, ADM center crop, fixed horizontal flip per image, scaling to [-1, 1], and x_t = t*x + (1-t)*0.5*noise. A seed-zero CPU generator chooses distinct indices and then flip decisions. A separate seed-zero generator draws one standard-normal noise tensor for all times. The input manifest records the ordered filenames, flip decisions and individual JPEG digests. The unconditional label is the model's null-class index. Diagnostic forwards use CUDA BF16 autocast with compilation disabled for hooks. All tokens entering a flow are included, including in-context tokens where present. The per-token update comes from the actual projection output before residual addition. Median absolute activations use exact integer histograms of magnitude bits, with a second pass for FP32. The empirical median and 90th percentile of token ratios use linear interpolation. A pooled row combines tokens across the five times before computing the ratios. The q-minus-y norm evaluates ISRU at the observed inputs even for a linear control; the adjacent applied-response column records zero for that control.

C replaces every flow in the network simultaneously. Each block's FFN output and the final unconditional velocity are compared to those from the stored model on the same noisy images. The relative norm is sqrt(sum of squared differences / sum of squared reference values); pooled rows accumulate both sums over time. The K=1 check compares every captured element, including velocity. Round 3 runs B, C and both FID10k evaluations with JiT compilation disabled. The stored model and explicit Euler step agree elementwise on the eager reference. This avoids mixing fused and eager numerical paths in the solver comparison. Each FID uses single-branch Heun50, seed 0, CUDA BF16 autocast, batch 256, 10,000 generated images and the same deterministic CelebA train reference. The two FID10k values are compared only with each other. Published FID50k used compiled inference and a different sample count.

## Round 2 commands

Local working tree: branch codex/20261202-ode-insight-p1, base c438abd698e6189e04747786e0d09d665d910318. Research source, pinned trainer modules, utility modules and referenced JSON records were staged below the operations directory. All job steps were inference, numerical analysis or calibration.

The local numerical check was run with:

~~~sh
PYTHONPATH=. /Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python -B studies/ode_insight_20261202/check.py
~~~

From /scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/src on Torch:

~~~sh
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced sbatch --parsable --job-name=ins1-probe --time=10 --output=/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/%x-%j.out studies/ode_insight_20261202/job.sh probe
python3 studies/ode_insight_20261202/submit.py operators
python3 studies/ode_insight_20261202/submit.py pilots
python3 -uB studies/ode_insight_20261202/watch.py
PYTHONPATH=. /scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python -B studies/ode_insight_20261202/collect.py --at-stop
~~~

The watcher ran detached. The 10-minute bootstrap allowance was used for the initial short probe. Each subsequent limit rounds 1.5 times its estimated seconds up to the next minute; submit.py records the inputs and exact command in the per-job ledger. Allocations used one GPU and the advanced account. Activation diagnostics and paired timings were planned for A100 cards of the same type as the bootstrap allocation. The compiled probe's original stdout is at /scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/in1-pilot-FID-1-25379672.out.

The local figure used:

~~~sh
python3 -B studies/ode_insight_20261202/figures.py --operators-only
~~~

## Round 2 Slurm accounting

Elapsed seconds are GPU allocation seconds (one GPU per started job), including startup. A cancelled pending job contributes zero seconds. All started jobs below ran on A100 nodes.

| Job | Step | State | Node | GPU seconds |
|---:|---|---|---|---:|
| 25379433 | probe | COMPLETED | ga016 | 46 |
| 25379489 | A-K1 | COMPLETED | ga020 | 320 |
| 25379490 | A-R1 | COMPLETED | ga032 | 347 |
| 25379491 | A-W1 | COMPLETED | ga020 | 307 |
| 25379492 | A-W2 | COMPLETED | ga021 | 68 |
| 25379493 | A-W3 | COMPLETED | ga012 | 67 |
| 25379494 | A-T | COMPLETED | ga014 | 67 |
| 25379495 | A-T2 | COMPLETED | ga020 | 53 |
| 25379496 | bank | CANCELLED | None assigned | 0 |
| 25379667 | pilot-B-K1 | CANCELLED | None assigned | 0 |
| 25379668 | pilot-C-K1 | CANCELLED | None assigned | 0 |
| 25379669 | pilot-B-W3 | CANCELLED | None assigned | 0 |
| 25379670 | pilot-C-W3 | CANCELLED | None assigned | 0 |
| 25379671 | pilot-B-W2 | CANCELLED | None assigned | 0 |
| 25379672 | pilot-FID-1 | FAILED | ga032 | 107 |
| 25379673 | pilot-FID-8 | CANCELLED | ga028 | 89 |

Total: 1,471 GPU seconds (0.409 GPU-hours).

## Round 3 commands and accounting

The fixed bank contains 2,048 distinct images drawn from the 162,770-image official train split. Its SHA256 is `bd460a3a19f83947b1a26d1997a2977999558a1322ea2a9938d16a93129c3fed`. Each of the 17 full fixed-input jobs verified the digest before measuring. W2 and its twin both have their epoch-120 rows explicitly labelled. The W2 twin has no saved epoch 160 because its run ended at epoch 120.

From the assigned Mac mini worktree:

~~~sh
rsync -aR studies/ode_insight_20261202/ torch:/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/src/
~~~

From `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/src/` on Torch:

~~~sh
python3 -B studies/ode_insight_20261202/submit.py bank
python3 -B studies/ode_insight_20261202/submit.py pilots
nohup python3 -uB studies/ode_insight_20261202/watch.py > ../watch-r3.out 2>&1 < /dev/null &
source scripts/activate_torch.sh
PYTHONPATH=. python -B studies/ode_insight_20261202/collect.py
~~~

The dispatcher issued 19 full measurement allocations as their timing receipts arrived. `ledger-r3/` stores each submission command and its time limit. The maximum time was 1.5 times estimated work, rounded up to whole minutes. B and C used a 64-image, one-time-point calibration and FID used two Heun50 batches plus the archived evaluation overhead. The single-GPU account was `torch_pr_637_tandon_advanced`. A shell used to await collection lacked `rg` on the login node. Its failure-message scan was repeated using `grep`. The dispatcher and collector both completed successfully.

Back in the assigned worktree:

~~~sh
rsync -a 'torch:/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/curated/' docs/report4/ode-insight/
python3 -B studies/ode_insight_20261202/figures.py
python3 -B studies/ode_insight_20261202/verify_export.py
~~~

The portable verifier rechecks source and table hashes, join keys, pooled activation totals, all one-step equalities and the FID pair. The Part A table is byte-identical to its round-2 export. All 27 round-3 allocations completed with exit 0:0 on A100. Elapsed seconds below include setup and exclude queue time.

| Job | Measurement | Node | GPU seconds |
|---:|---|---|---:|
| 25381057 | bank | ga034 | 40 |
| 25381058 | pilot-B-K1 | ga034 | 27 |
| 25381059 | pilot-C-K1 | ga034 | 27 |
| 25381060 | pilot-B-W3 | ga038 | 44 |
| 25381061 | pilot-C-W3 | ga008 | 38 |
| 25381062 | pilot-B-W2 | ga016 | 27 |
| 25381063 | pilot-FID-1 | ga003 | 63 |
| 25381064 | pilot-FID-8 | ga025 | 95 |
| 25381165 | FID-1 | ga025 | 579 |
| 25381293 | FID-8 | ga013 | 1516 |
| 25381510 | B-K1-100 | ga008 | 42 |
| 25381512 | B-K1-160 | ga013 | 45 |
| 25381514 | B-W1-100 | ga016 | 46 |
| 25381517 | B-W1-160 | ga008 | 45 |
| 25381519 | B-R1-100 | ga013 | 42 |
| 25381522 | B-R1-160 | ga016 | 42 |
| 25381596 | C-K1-160 | ga001 | 125 |
| 25381645 | B-W3-100 | ga008 | 72 |
| 25381646 | B-W3-160 | ga013 | 73 |
| 25381647 | B-T-100 | ga016 | 69 |
| 25381648 | B-T-160 | ga008 | 68 |
| 25381848 | B-W2-100 | ga016 | 50 |
| 25381849 | B-W2-120 | ga006 | 65 |
| 25381850 | B-W2-160 | ga004 | 79 |
| 25381851 | B-T2-100 | ga027 | 58 |
| 25381852 | B-T2-120 | ga027 | 59 |
| 25381871 | C-W3-160 | ga034 | 228 |

Round 3 used 3,664 GPU seconds (1.018 GPU-hours). Across both ledgers, the study used 5,135 GPU seconds (1.426 GPU-hours).

## Round 4 precision control

1. Reuse the verified input bank, model identities, and native eager forwards from Part C. Time strict FP32 on A100 before requesting full allocations.
2. For each model and time, compare all five FP32 solves to the stored FP32 forward on the same batch. Also compare the original BF16 stored forward directly to that FP32 reference.
3. Join all block and velocity results to the accepted BF16 table, verify exact K=1 equality and pooling, and record the two checkpoints, raw receipts and GPU accounting.

### Allocation change, round 5

Both A100-only requests were still pending. Slurm refused an in-place constraint change. The PI requested resubmission on `a100|h100|h200|l40s|rtx6000|b200`. The old export waiter was stopped before resubmission. `scancel --state=PENDING 25387149 25387151` cancelled only those IDs. Their ledgers were renamed to `round4/K1.cancelled-25387149.job.json` and `round4/W3.cancelled-25387151.job.json`. Slurm recorded zero elapsed seconds for both.

The replacement limits use the measured A100 warm-batch time, 320 batches, observed startup overhead, a factor of 1.6 for a slower GPU, and a 50% scheduling margin. `python3 -B studies/ode_insight_20261202/precision_export.py submit` submitted K1 as 25387584 (13 minutes) and W3 as 25387585 (12 minutes), each with one GPU on `torch_pr_637_tandon_advanced`.

The denominator check compares the squared L2 norm of the BF16 native output in this job with its accepted Part C value on the A100. For an A100 the values must agree exactly. For another card the allowed absolute relative discrepancy is 0.01. The control CSV records both energies, the discrepancy and both card types at every time, block and solver. FP32 one-step equality remains exact. The pure precision comparison uses the BF16 and FP32 stored forwards from the same job and divides by the FP32 output norm.

### Precision-control results

Relative network velocity change, pooled over all 2,048 images at five times, as a percentage of the native norm in the column's precision. Each FP32 solver and its FP32 reference ran in the same allocation. Strict FP32 uses eager execution, FP32 parameters, no autocast, and TF32 disabled for both matrix multiplication and cuDNN. Differences and norm sums were accumulated in FP64.

| Hidden solver | K1 BF16 (A100) | K1 FP32 (H100) | W3 BF16 (A100) | W3 FP32 (L40S) |
|---|---:|---:|---:|---:|
| Euler, 1 | 0.000% | 0.000% | 0.000% | 0.000% |
| Euler, 2 | 21.165% | 21.099% | 0.691% | 0.027% |
| Euler, 4 | 32.203% | 32.177% | 0.697% | 0.040% |
| Euler, 8 | 37.478% | 37.474% | 0.699% | 0.046% |
| RK4, 8 | 43.266% | 43.284% | 0.703% | 0.052% |

At FP32 K=1, every retained FFN output and velocity component equalled the stored FP32 model elementwise for both checkpoints. At fixed K=1 the same-card precision difference, normalized by the FP32 native velocity norm, was **1.073% on H100 for K1** and **1.048% on L40S for W3**. These measurements use both precisions in the same job. The CSV includes all twelve FFNs and the velocity at each time and pooled, for a total of 780 paired solver rows and 156 precision-only rows.

Both replacement jobs ran on a different GPU type from the accepted A100 BF16 reference, so both used the approved 0.01 BF16 denominator tolerance. The largest relative discrepancy among each model's 78 denominators was **0.005040508** for K1 (H100 replay, velocity at t=0.9) and **0.002720192** for W3 (L40S replay, block 0 FFN at t=0.9). The A100 rule remains exact.

| Job | Measurement | GPU | State | GPU seconds |
|---:|---|---|---|---:|
| 25384516 | Timing and small-batch exactness for both models | A100 | Completed | 40 |
| 25387149 | Original K1 request | Unallocated | Cancelled while pending | 0 |
| 25387151 | Original W3 request | Unallocated | Cancelled while pending | 0 |
| 25387584 | Full K1 precision control | H100 80GB HBM3 | Completed | 157 |
| 25387585 | Full W3 precision control | L40S | Completed | 241 |

The control used 438 GPU seconds including the probe (0.122 GPU-hours). No FID was run in rounds 4–5. The original BF16 receipts, the timing receipt, the two new measurement receipts and both generations of ledgers remain under the study operations directory. The manifest records the hashes of the pilot source snapshot and the exporter module imported by the control jobs.

From the Torch operations checkout, the export command was:

~~~sh
python3 -B studies/ode_insight_20261202/precision_export.py collect
~~~

It verified the job receipts, hashes, bank, within-precision exactness and cross-card denominator bounds before exporting. From the assigned Mac mini worktree:

~~~sh
rsync -a 'torch:/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/round4/consistency-fp32.csv' 'torch:/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/round4/results.json' docs/report4/ode-insight/
python3 -B studies/ode_insight_20261202/verify_export.py
~~~

## Amendment 1 measurement plan

1. Bind the epoch-160 midpoint EMA to the paired study's checksum. Verify four explicit midpoint substeps against the stored forward in eager FP32.
2. On one available GPU, time all five FP32 solver variants and batch-256 Heun/Euler sampler steps for the four FID settings. Include evaluator overhead and the probe allocation in the total projection. Release full jobs only if that projection is at most 5 GPU-hours, on the probed GPU type with a 50% time margin.
3. Check the fixed bank, all 12 block outputs and velocity, pooled norms, four FID receipts and Slurm accounting. Export the measurements without applying the protocol's readings.

The epoch-160 checkpoint is `/scratch/zz5070/ODE_FFN/runs/celeba/20261123-midpoint4-detached-s0/checkpoint-0160.pth`. Its SHA256 (`1cb13e06d65ab5f91d7a9dc01738ecf1fe829f5198d15106a816548fae5d5d05`) agrees with `docs/report4/celeba128-midpoint/paired-results.json`. All six allocations independently checked those bytes and loaded `model_ema1` (decay 0.9999) from the checkpoint. Each of the 24 trained flows has four midpoint substeps.

The fixed-input job used the same 2,048 images, noise, five time values and batch size 32 as the Part B bank. In eager FP32 with TF32 disabled, an independent midpoint implementation recomputed both stage derivatives. Every variant used the same native four-step forward as its reference, including the twelve FFN outputs and final unconditional velocity. The table gives results by time and pooled using the sums of squared output errors and reference norms in FP64. The paired sampling jobs used the original eager single-branch Heun50 evaluator, BF16 autocast, batch 256, seed 0, the same initial CUDA RNG state as the K1 FID pair and the full deterministic CelebA train reference.

Run commands, from the isolated `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/amendment1/src/` checkout:

~~~sh
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced sbatch --parsable --time=4 --job-name=in6-probe --output=../%x-%j.out studies/ode_insight_20261202/midpoint_job.sh probe
python3 -B studies/ode_insight_20261202/midpoint_export.py plan
python3 -B studies/ode_insight_20261202/midpoint_export.py collect
~~~

The probe accepted all six GPU types and ran on an H100 80GB HBM3. At batch 256 it measured two warm outer Heun steps and two final Euler steps for each hidden step count. Each FID estimate used 40 batches of 49 Heun steps plus one Euler step and 308.161 seconds of fixed overhead. That allowance is 1.6 times the larger observed non-generation cost of the two earlier K1 FID10k jobs. The FP32 estimate used the slower of two warm full-comparison batches and included startup. The total projection, including the 42-second probe, was 1.772 GPU-hours. The five wall-time limits were set to 1.5 times projected work and rounded up in minutes. All four FIDs used the probe's GPU type.

## Amendment 1 results

Relative velocity change uses the pooled FP32 norm across 2,048 images and all five times. For four midpoint steps the maximum absolute difference was exactly zero for every FFN output and for the velocity. FID10k uses BF16, seed 0 and the same NVIDIA H100 80GB HBM3 GPU type for all four scores.

| Hidden solver | Steps | Relative velocity change | FID10k |
|---|---:|---:|---:|
| Midpoint | 2 | 3.588% | 34.836 |
| Midpoint | 4 | 0.000% | 28.788 |
| Midpoint | 8 | 0.628% | 28.333 |
| Midpoint | 16 | 0.781% | 28.233 |
| RK4 | 8 | 0.832% | — |

The pooled four-to-sixteen-step velocity change was 0.781%. The sixteen-step FID10k minus the four-step FID10k was -0.555, computed before rounding.

Slurm recorded 5,755 GPU seconds (1.599 GPU-hours) across six single-GPU allocations. All exited 0:0 on account `torch_pr_637_tandon_advanced`. Raw receipts and logs are in `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/amendment1/`.

| Job | Measurement | Node | Limit (min) | GPU seconds |
|---:|---|---|---:|---:|
| 25389009 | Timing probe | gh004 | 4 | 42 |
| 25389136 | FP32 FFNs and velocity | gh004 | 7 | 241 |
| 25389137 | FID-2 (FID10k) | gh004 | 19 | 571 |
| 25389138 | FID-4 (FID10k) | gh004 | 26 | 849 |
| 25389139 | FID-8 (FID10k) | gh004 | 40 | 1524 |
| 25389140 | FID-16 (FID10k) | gh015 | 68 | 2528 |

Collection and verification in the assigned Mac mini worktree:

~~~sh
rsync -a 'torch:/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/amendment1/midpoint-consistency.csv' 'torch:/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/amendment1/results.json' docs/report4/ode-insight/
python3 -B studies/ode_insight_20261202/verify_export.py
~~~
