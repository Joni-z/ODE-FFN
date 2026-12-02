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

## Amendment 2: M4 hidden flow and the six generative flows

All measurements are complete. [M4 hidden flows and operators](m4-flow.csv), [paired FID10k](generative-fid.csv), and [samplewise trajectories](generative-trajectory.csv) give the full-precision results.

### Measurement plan

1. Verify the six epoch-160 checkpoint hashes and all available M4 milestones. Validate the instrumented forward against the stored EMA before timing.
2. Measure the cost of M4 operators, hidden paths and round trips, the six samplers and six trajectory estimators. Gate all full allocations on the combined 8 GPU-hour budget.
3. Check M4 and K1 at 50 outer steps on one GPU type before releasing the remaining FIDs. Reuse the same seed, evaluator and training reference for all 24 cells.
4. Export raw-derived tables and independently recompute each pooled statistic and within-model FID difference. Record elapsed GPU time and any missing milestone.

### Part 2 measurement definitions

The SHA256 inventory checked 13 distinct full checkpoints before the probe. All eight M4 milestones (20 through 160) exist. M4's first four come from the original run and its last four from the detached continuation. The reference for operator change is the original run's saved seed-0 epoch-zero operator snapshot. At each later epoch the spectra are calculated from EMA 0.9999 in float64 using the Part A implementation.

For hidden step j, let y_j and y_(j+1) be the actual stored-precision midpoint endpoints and m_j the half-stage. For each token we measure displacement relative to its input norm, displacement over the sum of the four endpoint chord lengths, and integrated divergence, (1/4) Σ_j Σ_i P_ii (1 + 1.2 m_ji²)^(-3/2). Norms, divergence and sums of squares are accumulated in float64. ISRU use is measured at the flow input as in Part B. For each block, flow and time the table gives the token medians and 90th percentiles; the pooled row combines tokens from all five times. The float64 forward/backward round trip uses steps +1/K then −1/K and reports ‖y_return − y_initial‖₂ / ‖y_initial‖₂. NumPy PCG64 seed 20261202 assigns two tokens to every (block, flow, time) stratum and a third to 16 randomly chosen strata. Positions are drawn without replacement within a stratum from all 2,048 images and the tokens actually entering that block, including context tokens. Each selected position is reused at K = 4, 16 and 64.

All six generative trajectories start from the same 512 CPU-generated standard-normal images scaled by 0.5 (seed 0). On the 50-step native time grid we use the predictor velocity v_i = v(x_i,t_i) at each accepted state i = 0,…,49. The last outer step is Euler. For each sample, straightness is ‖x_50 − x_0‖₂ / Σ_i ‖x_(i+1) − x_i‖₂. Turning is the arithmetic mean in radians of the 49 angles acos(clip(⟨v_i,v_(i+1)⟩/(‖v_i‖₂‖v_(i+1)‖₂),−1,1)). The Jacobian statistic is sqrt((1/50) Σ_i ‖J_v(x_i,t_i)ᵀ ε_i‖₂²), one independent Rademacher vector per sample and time. This estimates the root-mean-square Frobenius norm along that trajectory. Eight-image batches use separate CUDA generators seeded with 20261202 plus the starting sample index. All models reuse the same probes. The velocity used for input differentiation is the single-branch BF16 forward, with no parameter gradients. Angles, lengths and squared VJP norms use float64. The table includes each sample and the arithmetic means over 512 samples.

The first H100 probe (25394146, 30 GPU seconds) exited in argument parsing before loading a checkpoint: the Torch environment rejected an empty list for the optional FID step argument. The parser now checks the step list only in the FID phase. Its log and ledger were retained and its allocation is included in the cost projection. The replacement probe was 25394608.

The successful H100 probe checked all 50 instrumented outer steps and their differentiable predictor velocities against the stored sampler on eight fixed samples for each of the six models. It also checked all 24 M4 flow outputs, 12 FFNs and the returned velocity against the stored M4 forward on 32 Part B examples. All comparisons were elementwise exact. With the earlier 30-second startup attempt and the 102-second successful probe included, Part 2 was projected at 3.600 GPU-hours. The FID allowance included the same fixed evaluator overhead used in Amendment 1 for each of the 24 scores. The 50-step reproductions ran separately before release of the other FIDs. Limits were set to 150% of each job's projection, rounded up to a whole minute.

Commands from the isolated Torch checkout at `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/part2/src/`:

~~~sh
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced sbatch --parsable --constraint=h100 --time=15 --job-name=p2-probe --output=../%x-%j.out studies/ode_insight_20261202/part2_job.sh probe
python3 -B studies/ode_insight_20261202/part2_queue.py plan
python3 -B studies/ode_insight_20261202/part2_queue.py checks
~~~

K1 job 25395025 generated all 10,000 images and printed FID 29.0787 on H100. Writing its full-precision receipt then failed because the common writer and the FID result both supplied the `compiled` field. The corrected writer checks the value and saves it once. The logs and failed ledger remain in the raw directory. Because the log held only four decimals, K1 was rescored from the same EMA with the same RNG in job 25395734. The extra 369 GPU seconds put the projection at 3.702 GPU-hours, including both unsuccessful allocations.

Both full-precision Heun50 replays passed. M4 scored 28.787870367495742 on H100, against 28.78780032964113 on H100 in Part 1. K1 scored 29.078686407975198 on H100, against 29.174113200534748 on A100-SXM4-80GB. The absolute differences were 0.000070038 and 0.095427, respectively (limit 0.1). After both gates passed, `python3 -B studies/ode_insight_20261202/part2_queue.py rest` released the remaining 22 FIDs in six single-H100 allocations. Each cell resets the CUDA RNG before calling the original evaluator.

### Part 2 measurements

Each FID uses 10,000 images. Differences are computed from full precision before rounding. T denotes the W3 twin.

| Model | FID 5 | FID 10 | FID 20 | FID 50 | D(10) | D(20) |
|---|---:|---:|---:|---:|---:|---:|
| native | 55.194 | 36.612 | 28.241 | 25.558 | 11.054 | 2.683 |
| K1 | 56.899 | 39.839 | 31.208 | 29.079 | 10.760 | 2.130 |
| W3 | 57.602 | 37.966 | 28.716 | 26.486 | 11.480 | 2.230 |
| T | 56.786 | 37.643 | 28.563 | 26.832 | 10.810 | 1.731 |
| G2 | 54.395 | 36.730 | 28.649 | 26.259 | 10.471 | 2.390 |
| M4 | 56.541 | 39.326 | 30.573 | 28.788 | 10.538 | 1.785 |

| Model | Mean straightness | Mean turning (rad) | Mean trajectory RMS Jacobian norm |
|---|---:|---:|---:|
| native | 0.994 | 0.025 | 1247.207 |
| K1 | 0.994 | 0.026 | 1245.263 |
| W3 | 0.994 | 0.025 | 1247.235 |
| T | 0.994 | 0.025 | 1247.371 |
| G2 | 0.994 | 0.025 | 1247.294 |
| M4 | 0.994 | 0.026 | 1245.619 |

Across 24 M4 flows, the time-pooled token medians of displacement range from 0.604 to 1.486; 24 reach 0.1. Across the 256 selected positions, median round-trip errors were 0.00428704, 6.73234e-05 and 1.05237e-06 at 4, 16 and 64 substeps.

### Part 2 Slurm accounting

| Job | Measurement | Node | State | GPU seconds |
|---:|---|---|---|---:|
| 25394146 | Probe argument parsing | gh015 | FAILED (2:0) | 30 |
| 25394608 | Timing and exactness probe | gh015 | COMPLETED (0:0) | 102 |
| 25395023 | trajectory-native | gh015 | COMPLETED (0:0) | 145 |
| 25395024 | trajectory-K1 | gh007 | COMPLETED (0:0) | 185 |
| 25395025 | K1 Heun50 receipt write | gh007 | FAILED (1:0) | 369 |
| 25395026 | trajectory-W3 | gh012 | COMPLETED (0:0) | 182 |
| 25395027 | trajectory-T | gh008 | COMPLETED (0:0) | 179 |
| 25395028 | trajectory-G2 | gh003 | COMPLETED (0:0) | 160 |
| 25395029 | trajectory-M4 | gh007 | COMPLETED (0:0) | 337 |
| 25395030 | fid-M4-50 | gh004 | COMPLETED (0:0) | 862 |
| 25395031 | operators | gh008 | COMPLETED (0:0) | 175 |
| 25395032 | hidden | gh008 | COMPLETED (0:0) | 52 |
| 25395734 | fid-K1-50 | gh008 | COMPLETED (0:0) | 367 |
| 25397117 | fid-native-remaining | gh001 | COMPLETED (0:0) | 713 |
| 25397118 | fid-K1-remaining | gh002 | COMPLETED (0:0) | 458 |
| 25397119 | fid-W3-remaining | gh007 | COMPLETED (0:0) | 1145 |
| 25397122 | fid-T-remaining | gh011 | COMPLETED (0:0) | 969 |
| 25397123 | fid-G2-remaining | gh006 | COMPLETED (0:0) | 737 |
| 25397124 | fid-M4-remaining | gh001 | COMPLETED (0:0) | 772 |

Total allocated time including the two failed attempts: 7,939 GPU seconds (2.205 GPU-hours). The original probe projection was 3.600 GPU-hours. Including the additional K1 evaluation it was 3.702. All allocations requested one H100 on `torch_pr_637_tandon_advanced`. Full-precision receipts, per-token arrays, per-sample trajectory arrays and Slurm logs are under `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/part2/`.

The raw check was run from the isolated Torch checkout:

~~~sh
source scripts/activate_torch.sh
python -B studies/ode_insight_20261202/part2_export.py
python -B studies/ode_insight_20261202/verify_export.py --part2-raw .. --part2-tables ../curated
~~~

The three tables and manifest were then copied to the assigned worktree and the complete portable verifier was run.

~~~sh
rsync -a 'torch:/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/part2/curated/' docs/report4/ode-insight/
python3 -B studies/ode_insight_20261202/verify_export.py
~~~

The first portable verification rejected the historical Part 1 protocol checksum because the PI had appended Amendment 2. The updated verifier checks the original protocol bytes up to the amendment against the accepted SHA256, and the entire current file against the Part 2 checksum. All three exported tables remained byte-identical after re-export.

## Amendment 3 controls

The fixed Part B bank supplied 2,048 images at each of the five times. All measurements used eager float32 forwards with autocast and TF32 disabled on H100 80 GB GPUs. Hooks read the input and output of each native flow. Every alternative solver ran on that same input, and only the native output continued to the next layer. All seven model/epoch combinations reproduced 24 native flow outputs, 12 FFN outputs and the final velocity exactly on the first 32 images at t = 0.1 before calibration. Each full cell repeated its identity check. The four seed-zero reconstructions matched all 24 recorded operators per model. K1 and M4 had identical seed-zero operator tensors. Epoch-160 weights used the checkpoint-verified EMA 0.9999.

[controls.csv](controls.csv) gives the values used by the three readings. The `model` rows give the median of the 24 `flow` values. `input_epoch` identifies the native model that supplied the input. `p_epoch` identifies the operator evaluated on that input.

- **Control 1.** Each time row stores the squared difference and squared reference norm summed over every token and coordinate. Each flow row pools both sums over the five times and takes their ratio's square root. The reference is midpoint 4 for midpoint 16, and Euler 1 for RK4-8. The four common-initial-P input sets are labeled separately.
- **Control 2.** Each flow row gives the median across all tokens and times and its two central order statistics. K1, R1 and W3 use the norm of the actual projected update divided by the input norm. M4 uses endpoint displacement divided by the input norm at both epochs, with epoch 160 remeasured in float32 to match epoch 0.
- **Control 3.** NumPy PCG64 with seed 20261202 selects 256 positions in each flow, 51 or 52 at each time, with the same positions for all six model/epoch combinations. Each token row gives the sign and natural logarithm of the absolute determinant. Flow and model rows include the count and fraction of negative signs. For K1, the Jacobian is I + P diag(q′(y)). R1 has the constant Jacobian I + P. For an M4 step of length h = 1/4, let A(u) = P diag(q′(u)) and m = y + (h/2)Pq(y). Its Jacobian is I + h A(m)(I + (h/2)A(y)). The four step signs multiply and the four log magnitudes add. The state starts at the observed float32 token and all Jacobian calculations, including the midpoint states, use float64. On a random six-dimensional P, central finite differences checked all three complete maps, their signs and their log magnitudes.

The raw arrays, token records, source snapshot, clarified registration and Slurm logs are in `/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/controls/` on Torch. The `controls` entry in [results.json](results.json) records SHA256 digests, per-cell timing and the scheduler accounting. The clarifying registration at `ff453bd` preceded the probe.

The probe projected 0.457 GPU-hours. Slurm recorded 1,340 seconds on one H100 per allocation, totaling 0.372 GPU-hours. Probe job `25411096` and measurement jobs `25411325` through `25411331` all completed with exit code 0. The portable verification runs from the repository root. The raw replay uses the deployed source under the controls directory on Torch.

~~~sh
python3 -B studies/ode_insight_20261202/verify_export.py
~~~

~~~sh
cd /scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/controls
/scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python -B src/studies/ode_insight_20261202/verify_export.py --controls-tables curated --controls-raw .
~~~
