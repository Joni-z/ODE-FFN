STATUS: DONE

## Changes

- Updated `handoffs/20261205-report4-walkthrough/walkthrough.html` (`99,966` bytes / `97.62 KB`, under the 300 KB limit) to match the 5 December 2026 Report4 including Addendum 10:
  - Updated header date (`5 December 2026`), navigation (`Addendum 10 结果`), one-sentence conclusion, four summary pillars, and the registered rule box (adding the explicit `negligible` definition and noting the epoch-100 screen reversals).
  - Updated Sections 1, 3, 4 (Figure 1 scan note, preserving the coordinator's S1 phrasing), 5, and 6, including all "说明了什么" / "没说明什么" boxes and falsification conditions.
  - Updated SVG Chart 1 (learning-rate / effective-step story, adding `K1-4x` `24.586` and `R1-4x` `24.234` at epoch 160) and SVG Chart 3 (Table 1 epoch-160 full ranking, adding `R1-4x` at #1 and `K1-4x` at #3 with inference parameter counts).
  - Updated the supporting-pages overview to match the revised Pages 4–6 layout.
  - Updated the professor Q&A section to 10 items: rewrote the `K1-4x` and `R1`/`R1-4x` vs `N1`/`N1i-4x` answers, updated the deviations and limitations answers, and added Q2 on why continuing `K1-4x`/`R1-4x` and raising the budget cap is not cherry-picking.
  - Replaced "待跑的消融" with a concise "Addendum 10 结果" section marked as incorporated in Report4.
- Created `handoffs/20261205-report4-walkthrough/round-2-report.md` — this report.
- No other files were created, modified, deleted, or committed.

## Checks

1. HTML size, theme-variable compliance, network/viewport audit, SVG XML validation, and stale-phrase scan:
   - Command: `python3 - <<'PY' ... PY` (checking byte size, `\d+vh`, external URLs/tags, Orca `--*` variable redefinitions, `xml.etree.ElementTree.fromstring` on all `<svg>` elements, and scanning for `4 December`, `待跑的消融`, `正在跑的消融`, `尚未写入`, `等待 Torch`, `未知`, `解释`)
   - Exit code: `0`
   - Key output:
     - `FINAL_BYTES=99966 (97.62 KB), SVGS_VALID=3`
     - `VH_HITS: []`, `NET_HITS: []`, `ORCA_VAR_REDEFS: []`
     - Zero stale references to `4 December`, pending Addendum 10, `K1-4x` unknown epoch-160 FID, or learning rate explaining `R1`'s advantage (every remaining occurrence of `未知` refers strictly to the `6` stopped arms; every remaining occurrence of `解释` explicitly states that Report4 no longer claims effective learning rate fully explains `R1`'s advantage or quotes Section 6's challenge condition).
2. Worktree cleanliness check (`git status --short` — run immediately after creating this file).

## Questions

None.

## Notes

### Every New or Changed Number in Round 2 (`walkthrough.html`)

| Printed value | Context in `walkthrough.html` | Source (`claims.json` key or TeX location) |
|---|---|---|
| `5 December 2026` / `2026 年 12 月 5 日` | Report4 header date, Addendum 10 badge, footer | `report4.tex` L30 |
| `24.234` | `R1-4x` epoch-160 FID50k (prose, SVG Chart 1, SVG Chart 3, Q&A, Addendum 10) | `claims.json`: `R1-4x-160` (`report4.tex` L94; `celeba-tables.tex` L24) |
| `24.586` | `K1-4x` epoch-160 FID50k (prose, SVG Chart 1, SVG Chart 3, Q&A, Addendum 10) | `claims.json`: `K1-4x-160` (`report4.tex` L39, L96; `celeba-tables.tex` L19) |
| `−0.117`, `+0.317`, `+0.352` | `K1-4x − R1-4x` at epochs `120`, `140`, `160` (Section 5, SVG Chart 1 & 3, Q3, Addendum 10) | `claims.json`: `K1-4x-minus-R1-4x-120`, `K1-4x-minus-R1-4x-140`, `K1-4x-minus-R1-4x-160` (`k1-4x.tex` L1; `celeba-tables.tex` L42) |
| `−1.205`, `−1.448`, `−1.487` / `1.487` | `R1-4x − N1i-4x` at epochs `120`, `140`, `160` (Sections 1, 3, 5, SVG Chart 1, Q3, Q4, Addendum 10) | `claims.json`: `R1-4x-minus-N1i-4x-120`, `R1-4x-minus-N1i-4x-140`, `R1-4x-minus-N1i-4x-160`, `linear-gain-late` (`report4.tex` L43, L59; `celeba-tables.tex` L39) |
| `−1.135` / `1.135` | `K1-4x − N1i-4x` at epoch `160` (Section 5, Q3, Addendum 10) | `claims.json`: `K1-4x-minus-N1i-4x-160` (`k1-4x.tex` L1; `celeba-tables.tex` L41) |
| `−0.070` | `R1-4x − native` at epoch `160` (Section 5, SVG Chart 3, Q4, Addendum 10) | `claims.json`: `linear-native-late` (`k1-4x.tex` L1) |
| `3.5`, `5.0`, `4.480` | Addendum 10 joint budget cap (original → amended) and actual GPU-hours used (Section 1, Q2, Addendum 10) | `claims.json`: `cap-original`, `cap-amended`, `continuation-hours` (`report4.tex` L41) |
| `6` | Count of stopped arms with unknown epoch-160 results (`N1i, N1i-2x, N2, S4, T2, Gexp`) (Sections 1, 6, SVG Chart 1, Support, Q1, Q10) | `claims.json`: `stopped-arms` (`report4.tex` L113) |
| `95.8`M (now also applied to collapsed `R1` and `R1-4x`) | Inference parameter count in Section 5, SVG Chart 3, Q4, Addendum 10 | `claims.json`: `params-mlp` (`report4.tex` L89; `k1-4x.tex` L1) |
| `10` (Q&A count) | Heading count for the 10 professor Q&As (`1`–`10`) | Structural UI numbering only (not an empirical value) |

*Removed from Round 1:* `4 December 2026`, `35.365` (`N2`), `36.761` (`T2`), `36.701` (`Gexp`), and reference years `2018`/`2019`/`2020` in the tightened supporting-pages bullets (still present in Report4's Table 2 and References). All other unchanged Round-1 numbers remain verified in `report.md`.

---

### Things in the Updated Report4 (5 December 2026) That Looked Wrong or Worth Flagging

No numerical or mathematical discrepancies were found across `report4.tex`, `k1-4x.tex`, `celeba-tables.tex`, `claims.json`, and `EXPERIMENT_PLAN.md` (Addendum 10). Three minor presentation/completeness notes (left untouched per brief):

1. **Table 2 row ordering (`reports/report4/data/celeba-tables.tex` L19, L24):** Rows 6–18 are sorted ascending by epoch-160 FID50k (`24.304` to `30.852`), whereas `K1-4x` (`24.586`) and `R1-4x` (`24.234`) stay at rows 19 and 24 interspersed among the six epoch-100-only (`—`) arms instead of being grouped/sorted with the completed epoch-160 models.
2. **Table 3 omits rows vs. `native` for `K1-4x` and `R1-4x` (`celeba-tables.tex` L29–L43):** Section 1 (`report4.tex` L39) states `K1-4x` vs. `native` was negligible across the late milestones and Section 5 (`k1-4x.tex` L1) states `R1-4x` vs. `native` was negligible (`−0.070` at epoch 160), but Table 3 does not print the epoch-120 and epoch-140 deltas against `native` (which are recorded in `EXPERIMENT_PLAN.md` L473, L475).
3. **Figure 2 (`report4.pdf` p. 5) panel grouping:** `R1-4x` is plotted in the top-right panel ("Nonlinear response") rather than the top-left panel ("Linear factors": `native`, `N1`, `R1`, `N1i-4x`), so comparing `R1-4x` directly against `native` and `R1` visually requires reading across the two top panels.
