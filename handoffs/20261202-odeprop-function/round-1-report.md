STATUS: DONE

## Changes

Twelve new files in the assigned worktree, based on `97c081964c8fac6e692acfd5322847420fa2b6cc`.

- `studies/ode_properties_20261202/function/models.py` loads and identifies the six EMA checkpoints, checks the native forwards and absorbs the two linear maps.
- `studies/ode_properties_20261202/function/probe.py`, `job.sh` and `queue_jobs.py` implement the timing probe, Slurm runtime and budgeted dependency queue.
- `studies/ode_properties_20261202/function/measure.py` runs the full E1 bank and the registered E2 fits, held-out flow residuals and velocity comparisons.
- `studies/ode_properties_20261202/function/fid.py` reuses the JiT sampler and PNG writer, records each CUDA draw, and scores disjoint blocks with torch-fidelity.
- `studies/ode_properties_20261202/function/tables.py` exports the tables and replays them against the raw artifacts. `verify.py` independently reconstructs the medians, FID differences, noise statistics and reading inputs.
- [function.csv](../../docs/report4/ode-properties/function.csv) contains 1,037 rows. [function.json](../../docs/report4/ode-properties/function.json) binds the 48 spectra, checkpoint and raw-file hashes, source, and accounting. [function-execution.md](../../docs/report4/ode-properties/function-execution.md) gives the numeric tables, precision conventions and replay commands.
- `handoffs/20261202-odeprop-function/round-1-report.md` is this handoff.

The raw workspace on Torch is `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/function/`. It contains the probe, identities, budget, per-image and per-flow energies, the fitted maps, FID block receipts, source, scheduler logs and recovery records.

## Checks

All commands below exited 0. The remote commands ran in `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/function/src`, with the project's CUDA Python.

```sh
py=/scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python
fun=studies/ode_properties_20261202/function
"$py" -B "$fun/tables.py" export
"$py" -B "$fun/tables.py" verify
"$py" -B "$fun/verify.py" --tables ../curated --raw ..
```

```text
EXPORT 1037 rows, 18 raw artifacts, 48 spectra
VERIFY 1037 rows, 18 raw artifacts, 48 spectra
PASS 1037 rows; 3 E1 velocity, 2 E2 fit, 2 E6 block tables, 5 FID pairs
```

The same portable verifier passed after copying the two tables to the assigned worktree. The CSV SHA256 is `04a4c8130d753299196fc96c1558c0fd6b639d09c3d6c0d92823c7f084eda4e9`.

```sh
python3 -B studies/ode_properties_20261202/function/verify.py
bash -n studies/ode_properties_20261202/function/job.sh
git status --short --untracked-files=all
```

- **Identity.** All six native models reproduced the 12 FFN outputs and velocity bitwise in strict float32. The five two-flow models also reproduced all 24 flow outputs. Replayed H100 BF16 activation energies differed from the earlier A100 by at most 7.450e-4 relative. The eight native SwiGLU trajectory endpoint distances reproduced exactly.
- **E1.** The largest strict-float32 velocity differences over the complete bank were 2.605e-6 (R1), 2.298e-6 (T) and 2.251e-6 (T2). The paired FID10k changes were −0.044, +0.019 and −0.001.
- **E2.** The two models each supplied 24 fitted flows. Flow 1 retained all 768 directions of the input projection. Flow 2 retained all 1,200 at all three cutoffs. Held-out pooled velocity changes were 9.919% for K1 and 10.937% for M4. Replacement minus original FID10k was +54.693 and +81.346, respectively. The primary and sensitivity fits gave the same held-out residual and velocity changes in both models.
- **E6.** Five disjoint blocks yielded mean ± sample SD of 25.459 ± 0.080 for native SwiGLU and 28.805 ± 0.195 for M4. The first-block differences against the archived FID10k were +1.586e-4 and −6.966e-5, respectively. Both 50k streams had identical digests for all 196 CUDA draws. Every paired 10k run matched the first 40 draws.

## Questions

None.

## Notes

All jobs used one H100 and account `torch_pr_637_tandon_advanced`. Slurm charged **9,283 GPU seconds (2.579 GPU-hours)** against the six-hour limit. The initial estimate was 3.772 GPU-hours. Including the failed allocation and the replacement-only retry, the revised estimate was 3.787.

| Work | Job IDs |
|---|---|
| Identity and timing probe | 25417244 |
| E1 bank, R1 / T / T2 | 25417882 / 25417883 / 25417884 |
| E1 paired FIDs, R1 / T / T2 | 25418186 and 25427675 / 25418187 / 25418188 |
| E2 bank, K1 / M4 | 25427734 / 25427735 |
| E6 blocks, native / M4 | 25427736 / 25427737 |
| E2 paired FIDs, K1 / M4 | 25427738 / 25427739 |
| Earlier dependent jobs cancelled before allocation | 25418216–25418221 |

Before any E2 fit, the coordinator registered the column-space convention, the cutoff sweep and M4 linearization in commit `26c142d458ae51460bf7caecedadee333d701648`. The deployed registration matches that commit byte-for-byte, SHA256 `90594603060a2ac40f08a9b91fa425b909bbd8c24f3ffb1115f91f4fb42cb268`.

The first R1 allocation, 25418186, preserved the native FID before exiting 1:0 after 552 seconds. On its second score, torch-fidelity tried to reload its own cached NumPy reference statistics, which the runtime's default weights-only loader rejected. R1 retry 25427675 regenerated and scored only the missing replacement using the original evaluator's uncached reference configuration. For T and T2, the first-pass reference-statistics cache file was renamed inside each live job's temporary directory before its second score. Torch-fidelity reused the reference features and recomputed the statistics. Later scores used the original uncached configuration. The six cancelled jobs consumed zero GPU seconds. M4's E2 native reference uses the verified first 10,000 samples of its E6 stream. Sampling seed, reference, fit split, models and stopping thresholds followed the registration. The PI owns the interpretation.
