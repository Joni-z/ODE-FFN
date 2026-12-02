STATUS: DONE

## Changes

All four arms passed M0. The empirical epoch-100 projection is 14.225 GPU-h against the registered 15 GPU-h launch gate. Six Torch jobs completed. The four training chains await coordinator review and submission.

| Worktree files | Change |
|---|---|
| `ffn.py`, `main_jit.py`, `util/misc.py` | Implemented the three collapsed-initialization MLP arms and native SwiGLU with one collapsible residual map. Routed only the 24 scaled matrices into their own AdamW group. |
| `util/celeba_ablation.py`, `util/ablation_proof.py` | Registered the study and source inventory, per-update loss checks and empirical budget gate. |
| `scripts/submit_celeba_ablation.py`, `scripts/collect_celeba_ablation.py`, `scripts/monitor_slurm.py` | Limited the default launch to 100, added a single-arm continuation and its ledger, and implemented stage-specific projections, status, decisions and accounting. |
| `slurm/celeba_ablation.slurm`, new `slurm/celeba_overparam.slurm` | Selected the study’s operations directory and advanced account using N1’s staging and detached evaluation. |
| `tests/check_celeba_ablation.py`, `tests/check_celeba_width.py`, `tests/check_celeba_width_results.py` | Extended the shared CUDA probe, the legacy optimizer replay, and local accounting fixtures. |
| New `tests/check_celeba_overparam.py`, `tests/check_celeba_overparam_results.py` | Checked numerical equivalence, initialization, groups and updates, legacy behavior, both screens, budget rejection, partial receipts and a mixed-horizon ledger. |
| New `docs/celeba128-overparam-20261203/{README.md,cpu.json,readiness.json,timing.json,E0.json}` | Launch commands, CPU checks, GPU receipts, separate empirical/inherited timing calculations and E0 replays. |
| New `handoffs/20261203-overparam-m0/round-1-report.md` | This report. |

## Checks

The MLPs have 1,843,200 parameters per block and 95,842,560 total. N2 has 8,917,760 per block and 180,737,280 total. Each arm preserves the training RNG. N1i matched all 131 non-FFN tensors of R1 and all three MLP arms had identical initial state digests. The N2 native subset matched all 183 native state tensors. In N2, the collapsed native FFN retained the original bias and 4,723,456 parameters per block.

| Probe (maximum over 12 FFNs where applicable) | float32 | float64 |
|---|---:|---:|
| N1i vs R1 FFN, relative infinity norm | 2.161e-6 | 4.347e-8 |
| Initial model velocity, relative infinity norm | 0 | 0 |
| Velocity with identical opened heads and AdaLN, relative infinity norm | 2.475e-7 | 1.323e-9 |
| N2 collapse, absolute error | 2.980e-6 | 5.218e-15 |

Relative infinity error is the maximum absolute difference divided by the maximum absolute reference value. The N1i float64 column uses the registered float32-stored weights promoted to float64. Keeping the products in float64 instead gives FFN error 4.439e-15. The native head and AdaLN are zero at initialization, so the opened-head probe also exercises the FFNs in the model output. For float64 velocity the test evaluates the same attention, RMSNorm and time embedding equations in float64 because upstream explicitly casts these quantities to float32. The float32 probe uses the production model directly. [CPU proof](../../docs/celeba128-overparam-20261203/cpu.json)

After warmup, N1i's two groups contain 90 and 68 tensors at 5e-5, identical to N1's grouping. The scaled arms have 90 and 44 tensors at 5e-5 and 24 projection matrices at 1e-4 or 2e-4. Decay is zero in every group. A two-step CPU AdamW probe with matched, nonzero gradients found the non-FFN updates bit-identical and the cumulative projection updates scaled within 3e-16. All 15 previous arm/order pairs reproduced `c5fe6e1` for full initial state, initial/active loss and gradient digests, and ordered optimizer groups. Mismatched FFN resumes were refused in both directions.

Run from the assigned worktree with the local JiT interpreter. Each check wrote stdout/stderr under the ignored handoff `run/` directory.

~~~sh
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python
d=handoffs/20261203-overparam-m0/run
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
"$P" -B tests/check_celeba_overparam_results.py
"$P" -B tests/check_celeba_overparam.py --output docs/celeba128-overparam-20261203/cpu.json
for test in tests/check_*.py; do
  name=$(basename "$test" .py)
  case "$name" in
    check_celeba_overparam|check_celeba_overparam_results) continue ;;
    check_upstream) "$P" -B -c 'import runpy,sys,torch; from unittest.mock import patch; sys.argv[0]="tests/check_upstream.py";sys.path.insert(0,"tests");patch.object(torch.backends.mps,"is_available",return_value=False).start();runpy.run_path(sys.argv[0],run_name="__main__")' --upstream /Users/mr.z/Projects/ODEFFN/local-archive/workspace/upstream-review-20261101/jit-official ;;
    check_periodic_eval|check_wide_ffn) "$P" -B "$test" --output "$d/$name.json" ;;
    *) "$P" -B "$test" ;;
  esac
done
~~~

| Command | Exit | Output |
|---|---:|---|
| `python -B tests/check_celeba_overparam_results.py` | 0 | Five tests. The mock ledger charged 3.344 GPU-h for 40 jobs, the collector applied both screen rules, and exactly one arm advanced in the extension fixture. |
| `python -B tests/check_celeba_overparam.py --output docs/celeba128-overparam-20261203/cpu.json` | 0 | `OVERPARAM_M0 cpu PASS`. |
| `python -B scripts/submit_celeba_ablation.py --study overparam --dry-run` | 0 | 20 training and 20 FID50k allocations. Last epoch 100 for all four. |
| `python -B scripts/submit_celeba_ablation.py --study overparam --continue-arm mlp_init_2x --dry-run` | 0 | Three training and three FID50k allocations for this arm only. The first depends on its existing epoch-100 train allocation. |
| `python -B scripts/collect_celeba_ablation.py --study overparam status` and `results` | 1 each, expected | Both rejected the unregistered launch commit. |
| `bash -n slurm/celeba_ablation.slurm`, `bash -n slurm/celeba_overparam.slurm`, `git diff --check`, `git diff --cached --quiet` | 0 each | Both wrappers parsed, whitespace check passed, index clean. |
| Torch `cd "$d/src" && sha256sum -c --quiet "$d/staged.sha256"` | 0 | All 34 staged runtime and proof sources matched. Here `d=/scratch/zz5070/ODE_FFN/operations/celeba-overparam-20261203`. |

The 17 remaining scripts in the loop above all exited 0. All 19 exit codes are in `cpu.json`. The separate local submission fixture `python -B handoffs/20261203-overparam-m0/run/check-submit.py` exited 0. Its in-memory Slurm stub saw 40 initial jobs and six jobs extending one arm, with zero duplicates after retrying either command.

**Torch preflight.** `python -B scripts/collect_celeba_ablation.py --study overparam preflight` exited 0. All four H200 preflights completed eight batch-256 updates with finite loss. Elapsed allocations were 166, 81, 73 and 114 seconds for jobs 25438867–25438870. The four epoch-100 empirical estimates were 3.261, 3.240, 3.206 and 4.518 GPU-h, totaling **14.225** against the 15 GPU-h launch gate. N2 exceeds the plan's approximate 4 GPU-h per-arm expectation. The inherited four-screen estimate was 23.036, with per-arm costs to 160 of 9.264, 9.077, 9.061 and 9.456. The per-job limits use the inherited values. N1's H200 speed reference was job 25415483 and G2's was 25334247. Training/FID allocation references were N1 jobs 25419016–25419025 and G2 jobs 25335815–25335824. [Losses](../../docs/celeba128-overparam-20261203/readiness.json) · [Timing calculations](../../docs/celeba128-overparam-20261203/timing.json)

**Torch E0 and accounting.** `python -B scripts/collect_celeba_ablation.py --study overparam e0` and `python -B handoffs/20261203-overparam-m0/run/check-receipts.py` both exited 0. Both E0 receipts matched their historical checkpoint hashes, EMA, sampler, seed, batch, number of images and reference split. They matched all 21 evaluator source hashes. All six jobs completed with exit `0:0` on account `torch_pr_637_tandon_advanced`. Total M0 compute was **2,315 GPU-seconds (0.643 GPU-h)** plus the local CPU checks, each limited to one or two compute threads. [E0 receipts](../../docs/celeba128-overparam-20261203/E0.json) · [Exact Slurm submission commands](../../docs/celeba128-overparam-20261203/README.md#reproduce-m0)

| Epoch-160 EMA | Job | GPU | FID50k | Δ from historical | GPU-seconds |
|---|---:|---|---:|---:|---:|
| Native SwiGLU | 25438871 | H100 80 GB | 24.303 | −1.003e-4 | 545 |
| Dense K1 | 25438872 | L40S | 27.789 | −1.862e-6 | 1,336 |

## Questions

None.

## Notes

At assignment the worktree was clean at `c87afb3`. Main subsequently incorporated the budget clarification at `c5fe6e1` with no runtime change. The only change from the original brief was the coordinator’s registered budget clarification before any preflight was read. It retains the per-stage Slurm estimator and adds the empirical gate for the four screens. N1 and G2 provide the completed allocations; all new preflights request H200 to match both historical speed probes. Source and evidence remain uncommitted in the assigned worktree.

The source transfer contained all 34 inventoried runtime and proof files. One preliminary CPU invocation reached the source-inventory gate while the collector fixture was still being written. A preliminary timing fixture exposed missing elapsed times for the stopped Gexp run. The complete reruns passed with the finished inventory and the completed G2 calibration. The final CPU and CUDA receipts bind the same source.
