STATUS: DONE

## Changes

Rewrote [Report4](../../reports/report4/report4.pdf) in the assigned worktree at `197780d`. The manuscript has three main pages followed by four supporting pages. It is ready for independent review and user finalization.

| Files under `reports/report4/` | Change |
|---|---|
| `report4.tex`, `report4.pdf`, `README.md` | Rewrote the manuscript and navigation around the linear training mechanism, the test for a hidden ODE flow and the comparison with native SwiGLU. |
| `data/k1-4x.tex`, `data/references.tex` | Added the replaceable screen paragraph and the short literature list with both textbook-source qualifications. |
| `make_artifacts.py`, `report_data.py` | Revised the generator and added shared readers for recorded scores, training depths, folds and learning-rate grids. |
| `data/celeba-tables.tex`, `data/sharing-table.tex`, `data/compute-table.tex`, `data/solver-controls.tex`, `data/synthetic-tables.tex` | Generated the image scores and contrasts, full S1 and S2b tables, and existing sharing, compute and solver controls. |
| `figures/celeba-fid.pdf`, `figures/celeba-fid.png`, `figures/folded-flows.pdf` | Updated FID trajectories and plotted folded-map counts and median operator norm through each run's last measured milestone. |
| `verify_report.py`, `data/evidence.json`, `data/claims.json`, `verification.json` | Replaced the previous draft's claims and checks with occurrence-level bindings, raw-data recomputations and a clean-build comparison. |

The only other file created was this handoff, `handoffs/20261203-report4-final/round-1-report.md`. No files were deleted. The existing build script, earlier reports, source evidence, project status and planning notes were preserved. Work is uncommitted.

## Checks

All commands ran locally from `/Users/mr.z/Projects/ODEFFN-worktrees/20261202-report4-gate`.

| Command | Exit | Result |
|---|---:|---|
| `bash reports/report4/build.sh` | 0 | Tectonic produced the seven-page PDF. The final log had no overfull box, missing-character or undefined-reference warning. |
| `python3 -B reports/report4/verify_report.py` | 0 | The output is reproduced below. The checker read 50 source files and bound 74 distinct numerical claims. Nine generated files matched the clean build byte for byte. |
| `pdfinfo reports/report4/report4.pdf` | 0 | Title “ODE-FFN: Final Report”, author Zhizhe Zhang, 7 US Letter pages. |
| `pdftoppm -r 107 -png reports/report4/report4.pdf reports/report4/.page-inspection-oxd0vkwz/page` | 0 | Inspected every rendered page at the final PDF revision. The title, equation, table borders, figure labels, reference list and footers fit. The seven temporary PNGs were removed after inspection. |
| `git diff --check` | 0 | No whitespace errors. |
| `git diff --name-only HEAD -- reports/report1 reports/report2 reports/report3 STATUS.md task_plan.md notes.md docs` | 0 | Empty. |
| `shasum -a 256 reports/report4/report4.pdf` | 0 | `d42f7ed5e137647598b0198616d8c07ed3b292739d13ceffc54af58e671e2bbb` |

Verifier output:

```text
3 main + 4 supporting pages; 21 embedded fonts
549 supporting table cells match; 7 clean-build page renders match
97 of 97 main-text numbers match.
```

The following additional check ran with exit 0. It changed the input in memory to test the verifier's response to errors in both source files.

```bash
cd reports/report4 && python3 -B - <<'PY'
from pathlib import Path
from unittest.mock import patch
from verify_report import HERE, main_values, verify_text
values = main_values()
read = Path.read_text
for path, old, new, expected in [
 ('report4.tex', r'\ev{native-160}{24.304}', r'\ev{native-160}{24.305}', 'native-160'),
 ('data/k1-4x.tex', r'\ev{posthoc-gain}{1.006}', r'\ev{posthoc-gain}{1.007}', 'posthoc-gain'),
 ('data/k1-4x.tex', 'It concerns', 'An extra score was 9.999. It concerns', 'Unbound main-text')]:
 def altered(p, *a, **kw):
  original = read(p,*a,**kw)
  return original.replace(old, new, 1) if p == HERE/path else original
 with patch.object(Path, 'read_text', altered):
  try: verify_text(values)
  except ValueError as exc:
   assert expected in str(exc), str(exc)
   print('Rejected:', str(exc))
  else: raise RuntimeError('Verifier accepted mutation')
PY
```

```text
Rejected: native-160: printed 24.305, measured 24.30356788635254
Rejected: posthoc-gain: printed 1.007, measured 1.006292124854184
Rejected: Unbound main-text number(s): ['9.999']
```

## Questions

None.

## Notes

- **Results and limits.** All numerical results requested in the brief were supported at their stated precision. The measured κ ratio was 1.027, supporting agreement with the Gaussian control under the registered rule, which is how the manuscript phrases it. The scan cannot establish global invertibility of M4. The named P3 and P5 textbook sources remain unverified. None of those limits prevents the reported experimental comparisons.
- **K1-4x.** The registered gain over N1i-4x was 0.936 at epoch 100 and missed the 1.000 continuation threshold. The separate 1.006 comparison with R1-4x is explicitly post hoc, from one seed among seven screened arms.
- **Cuts.** Removed the prior width/gate attribution, the general equivalence hypothesis for nonlinear FFNs, the width-3071 response-removal interpretation and the forward work plan. Condensed the older sharing and compute narratives while retaining their tables. Their two older trajectory graphics are omitted from the PDF to make room for the requested image figures. The full derivations and detailed earlier experiment designs remain linked.
- **Compute and deviations.** Local Mac CPU for document generation, verification and rendering. GPU-hours 0. Slurm job IDs none. No training, SSH, commit, push or merge. No deviations from the brief.
