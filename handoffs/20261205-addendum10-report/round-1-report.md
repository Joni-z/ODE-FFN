STATUS: DONE

All five registered contrasts reproduced from the FID receipts. K1-4x minus R1-4x was −0.117, +0.317 and +0.352 at epochs 120, 140 and 160, a negligible contrast. R1-4x beat N1i-4x by 1.487 at epoch 160. Both continued arms were negligible against native SwiGLU. The [updated draft](../../reports/report4/report4.pdf) is ready for coordinator review.

## Changes

Worktree `/Users/mr.z/Projects/ODEFFN-worktrees/20261202-report4-gate`, base `217b6091ea512f0d38f6b1f99c1b126217f409bf`. The following 22 tracked files were modified and this handoff was created.

| Directory | Files |
|---|---|
| `scripts/` | `collect_celeba_ablation.py` |
| `tests/` | `check_celeba_k14x_results.py`, `check_celeba_lrcontrols_results.py` |
| `docs/celeba128-k1-4x-20261203/` | `results.json`, `results.csv`, `README.md` |
| `docs/celeba128-lr-controls-20261203/` | `results.json`, `results.csv`, `README.md` |
| `reports/report4/` | `README.md`, `report4.tex`, `report4.pdf`, `make_artifacts.py`, `report_data.py`, `verify_report.py`, `verification.json` |
| `reports/report4/data/` | `k1-4x.tex`, `celeba-tables.tex`, `claims.json`, `evidence.json` |
| `reports/report4/figures/` | `celeba-fid.pdf`, `celeba-fid.png` |
| `handoffs/20261205-addendum10-report/` | `round-1-report.md` (created) |

The collector checks the complete canonical JSON fingerprint of each frozen screen and amended ledger, including job order, commands and dependencies. Each study’s results contain the six local continuation allocations and a joint budget and contrast table computed from both studies. The CSVs include the training and FID job IDs, GPU types and GPU-hours for each new epoch. All 30 original screen-job records and their FID receipts match the preceding evidence. S4’s entire arm record also matches.

## Checks

Commands ran from the worktree above. `PY` below is the existing JiT interpreter.

```sh
PY=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python
ssh -O check torch
"$PY" -B scripts/collect_celeba_ablation.py --study k14x status
"$PY" -B scripts/collect_celeba_ablation.py --study lrcontrols status
"$PY" -B scripts/collect_celeba_ablation.py --study k14x results
"$PY" -B scripts/collect_celeba_ablation.py --study lrcontrols results
"$PY" -B tests/check_celeba_k14x_results.py
"$PY" -B tests/check_celeba_lrcontrols_results.py
"$PY" -B -m unittest discover -s tests -p 'check_celeba_*_results.py' -v
bash reports/report4/build.sh
python3 -B reports/report4/verify_report.py
pdftoppm -r 110 -png reports/report4/report4.pdf reports/report4/.inspection-6b8dcw3w/page
git diff --check
```

Each listed command exited 0 on its final run. Both named test files passed five tests each. All 34 CelebA collector tests passed, including byte-identical historical ablation, width and twin replays. During development the new offline receipt replay first failed on an escaped fixture newline and then on integer epoch keys compared to serialized JSON keys. The corrected test passes, recomputes changed input measurements, and rejects a missing allocation.

The K1-4x ledger contained 16 jobs and eight FIDs. The LR-controls ledger contained 26 jobs and 13 FIDs, including S4’s ten screen jobs in addition to R1-4x’s 16. Slurm recorded 12 completed, single-GPU continuation jobs on the A100 partition with exit code `0:0`, totaling 16,127 GPU-seconds or 4.480 GPU-h. Before editing the evidence, I subtracted the raw receipts independently and checked every displayed contrast, including the epoch-100 column, against the registered [outcome](../../refine-logs/EXPERIMENT_PLAN.md#addendum-10-5-december-continue-k1-4x-and-r1-4x-to-epoch-160-deviation).

Final verifier output:

```text
3 main + 4 supporting pages; 22 embedded fonts
Main-page vertical fill: 98.6%, 95.3%, 98.1%
34 supporting prose and caption numbers match
538 supporting table cells match; 7 clean-build page renders match
165 of 165 main-text numbers match.
```

I inspected all seven rendered pages, including the ranked table on page 3, both supporting image tables on page 4 and the two curves through epoch 160 on page 5. All table cells, plot legends, axes and captions fit. The temporary inspection images were removed.

## Questions

None.

## Notes

- The revised draft is dated 5 December. Section 2 and the E7 discussion are shorter. The detailed S2/S2b model-selection paragraph moved from Section 5 to page 6 beside Table 5, with its finding retained in Section 5. The screen arithmetic, evidence-index pointer and linear-reparameterization literature context are on page 5.
- The three late K1-4x operator snapshots exist. The existing E3b measurements on Torch end at epoch 100. The registered scanner loads the full numbered EMA checkpoint, runs the fixed input bank and requires an H100 allocation. I skipped the optional late geometry measurements under the no-GPU instruction. Figure 1 states the scope of its K1-4x scan.
- All work is uncommitted in the assigned worktree. Torch access was read-only. Coordinator review remains.
