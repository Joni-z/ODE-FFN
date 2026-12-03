STATUS: DONE

## Changes

Input was the clean worktree at `16f6a22b73a3e855932a06c6e38b90d719b13314`. The concurrent update of main to `5335f13` changed only its task plan. All source and evidence paths below are relative to this worktree.

| Files | Change |
|---|---|
| `ffn.py`, `main_jit.py`, `util/misc.py` | Route the fourfold alias through the existing dense K1 constructor and optimizer helper. Enforce width 1200 and order 1, validate the order on resume, and save both dense operators per block after every epoch. |
| `util/celeba_ablation.py`, `util/ablation_proof.py` | Bind the recipe, run and operations directories, source inventory, 4.500 GPU-hour projection gate, 5.000 GPU-hour actual screen cap and controls-study reference. |
| `scripts/submit_celeba_ablation.py`, `scripts/collect_celeba_ablation.py` | Register the epoch-100 screen, receipt-based continuation, K1/R1 contrasts at every milestone, N1i-4x contrast at 100, accounting and the historical K1 snapshot path. The collector's K1-4x launch-commit entry is null. |
| `slurm/celeba_ablation.slurm`, new `slurm/celeba_k14x.slurm` | Route K1-4x through its own operations directory on the advanced account. |
| `tests/check_celeba_ablation.py`, `tests/check_celeba_lrcontrols.py`, `tests/check_celeba_width_results.py` | Reuse the production CUDA probe, paired CPU check and local ledger fixture with the K1 operator path. |
| New `tests/check_celeba_k14x.py`, `tests/check_celeba_k14x_results.py` | Exercise pairing, two-step updates, strict recipe and resume, operator round-trips, legacy parity, schedule, screening, accounting and registration. |
| New `docs/celeba128-k1-4x-20261203/{README.md,cpu.json,n1i-4x-reference.json,readiness.json,timing.json,E0.json}` | Document the M0 evidence and coordinator launch commands. The reference file is a byte-identical copy of the controls study's pinned receipt identity. |
| New `handoffs/20261203-k1-4x-m0/round-1-report.md` | This handoff. Local command logs and verification scripts are in the ignored sibling `run/` directory. |

## Checks

### CPU and launcher

Seed 0 reproduced all 183 K1 state tensors in order and the post-construction RNG. K1-4x has 130,402,560 parameters. At the end of warmup, the two base-rate groups contain 90 and 44 tensors at 5e-5, and all 48 FFN matrices use 2e-4. All groups have zero weight decay. Two fixed-gradient AdamW updates preserved every non-FFN update bitwise. Their maximum absolute errors against four times the corresponding K1 FFN update were 2.220e−16 and 1.110e−16. Initialization and the next epoch each round-tripped 24 dense 1200 × 1200 matrices with the K1 keys and order. All 21 pre-existing arm/order configurations reproduced the pinned revision's initial state, fixed-batch losses and gradient digests with zero and opened heads, and ordered optimizer groups. [CPU proof](../../docs/celeba128-k1-4x-20261203/cpu.json)

The tests ran in the assigned worktree with the local JiT interpreter. The full-suite driver runs `tests/check_*.py` one at a time, skips the two K1 tests already run explicitly on the first pass, supplies a temporary JSON output to the wide-FFN and periodic-evaluation scripts, and supplies the pinned upstream JiT path to the upstream check with optional MPS disabled. The second pass uses an isolated source copy with a non-null K1-4x registration. Both passes use the original Git history for predecessor replays.

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python
d=handoffs/20261203-k1-4x-m0/run
doc=docs/celeba128-k1-4x-20261203
"$P" -B tests/check_celeba_k14x_results.py
"$P" -B -u tests/check_celeba_k14x.py --output "$doc/cpu.json"
bash "$d/check-suite.sh"
bash "$d/simulate-registration.sh"
PYTHONPATH="$PWD" "$P" -B "$d/index-suite.py"
"$P" -B scripts/submit_celeba_ablation.py --study k14x --dry-run
"$P" -B scripts/submit_celeba_ablation.py --study k14x --continue-arm isru_d_4x --dry-run
for phase in status results; do
  "$P" -B scripts/collect_celeba_ablation.py --study k14x "$phase"
done
for study in overparam lrcontrols; do
  "$P" -B scripts/collect_celeba_ablation.py --study "$study" status
done
"$P" -B "$d/read-legacy-results.py"
~~~

| Check | Exit | Observed output |
|---|---:|---|
| All 23 CPU check scripts before and after simulated registration | 0 each | Both passes covered the complete script inventory. The simulated registration was confined to the copy. |
| K1-4x screen and budget fixture | 0 | Exact −1.000 continued. −0.9999 stopped and was refused by the continuation launcher. A missing FID stayed pending. 4.500 GPU-hours passed and 4.50001 was rejected. The mock collector read the dense K1 initialization snapshot. |
| Default and continuation dry runs | 0 each | Five train/FID pairs through epoch 100. Three further pairs at 120/140/160 for the continuation. |
| K1-4x collector status and results | 1 each, expected | Both returned `k14x launch commit is not registered` before remote access. |
| Live `overparam` and `lrcontrols` collector status | 0 each | The original ledgers had 46 and 20 jobs, respectively. Each had zero unknown IDs. |
| Live existing-study results readiness | 0 | Both collectors read their registered ledger and source proof. Both stopped at their expected unfinished-job check. |

### Torch M0

The CPU proof and the remote `sha256sum -c --quiet ../staged.sha256` agreed on all 38 source files. The only Slurm submissions were the three M0 jobs below, on `torch_pr_637_tandon_advanced`. All completed with exit `0:0`. Total compute was **1,202 GPU-seconds (0.334 GPU-hours)**, plus local CPU checks with at most two compute threads.

| Allocation | Job | GPU | Allocated seconds | Measurement |
|---|---:|---|---:|---|
| K1-4x preflight | 25486229 | NVIDIA H200 | 150 | Eight finite batch-256 optimizer steps. First loss 1.120, final loss 0.854. |
| E0 native SwiGLU, epoch 160 | 25486230 | NVIDIA H200 | 533 | FID50k 24.305, Δ +0.001 against the historical reference. |
| E0 dense K1, epoch 160 | 25486231 | NVIDIA H200 | 519 | FID50k 27.835, Δ +0.046 against the historical reference. |

The empirical projection is **4.132 GPU-hours through epoch 100**, including the five FID50k evaluations. The registered gate is 4.500 and the actual allocation cap is 5.000. The inherited epoch-160 estimator gives 9.380 GPU-hours and sets the per-stage time limits. E0 used the historical checkpoint SHA-256 values, EMA, seed, image count, batch size, single-branch Heun50 sampler and data reference. All 21 evaluation source hashes matched. [CUDA](../../docs/celeba128-k1-4x-20261203/readiness.json) · [Timing](../../docs/celeba128-k1-4x-20261203/timing.json) · [E0](../../docs/celeba128-k1-4x-20261203/E0.json)

~~~sh
bash "$d/stage-and-submit.sh"
"$P" -B scripts/collect_celeba_ablation.py --study k14x preflight
"$P" -B scripts/collect_celeba_ablation.py --study k14x e0
"$P" -B "$d/check-receipts.py"
git diff --check
bash -n slurm/celeba_k14x.slurm
bash -n slurm/celeba_ablation.slurm
~~~

Each command exited 0. The [study README](../../docs/celeba128-k1-4x-20261203/README.md) gives the individual Slurm commands. The receipt check independently verified source integrity, both CPU-suite inventories, finite CUDA losses, the empirical cost calculation, both historical checkpoint identities and evaluation settings, and Slurm accounting. It verified the screening reference against the original Torch receipt and exercised the real launch gates while simulating only the reviewed Git checkout. The K1-4x training ledger was absent.

## Questions

None.

## Notes

No deviations from the brief. The after-registration suite used a copy of the source with a placeholder commit. The deliverable retains `COMMITS['k14x'] = None` for the coordinator. The first local live-results harness redirected the historical source lookup along with the output. Restricting its redirection to the output directory fixed that harness, and both live collector phases then validated the original source proofs. Claude owns review, launch and launch-commit registration.
