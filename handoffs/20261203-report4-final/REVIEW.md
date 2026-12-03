# Review: Report4 as the final report

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_22a60e247893`, round 2 `ctx_05219012c988`) · **Accepted as a draft for the user**

- **Scope.** Only `reports/report4/` and the two handoff reports changed. Reports 1 to 3 are untouched.
- **Read:** the full LaTeX source of the main text, the K1-4x paragraph and the references, and all seven rendered pages of round 1 and five of round 2. `verify_report.py`, `make_artifacts.py` and `report_data.py` were not read line by line.
- **Rerun by the reviewer:** `build.sh` and `verify_report.py` after the last edit.
- **Round 1 asked for:** the setup and the registered rule, the value of κ, the clear verdict on the symmetry question, the missing references, the positioning of P3, the fold figure in the main text. All done in round 2.
- **Edit by the reviewer:** one sentence in Section 2. It said that the advantage "also disappeared" on unscored checkpoints, which is true against the ODE comparators only. The lead over SwiGLU remained.
- **Not done here.** An independent audit of the claims follows. The user finalizes.

## Round 3: the independent audit (3 December)

Codex `ctx_780afff52b0f` · **Accepted with two edits by the reviewer**

- **Read:** the round-3 report, the verifier diff, the text of the main pages and pages 1 to 5 and 7 as images. `make_artifacts.py` was not read line by line.
- **Correction of the coordinator's own instruction.** The round-3 list said that every epoch-100 screen except G2's was enforced. That is wrong. T also stopped at its screen (within 1.000 of W3) and continued to epoch 160 under Addendum 3, registered before its later FIDs. The report now names both G2 and T. It also says that N1i-2x missed at epoch 80.
- **Addition.** Section 5 now states two registered results that were in the evidence but not in the text: R1 against K1 and T against W3 stay within 1.000 at epochs 120, 140 and 160, and T trails native by 1.199.
- **Rerun by the reviewer after these edits:** `build.sh` and `verify_report.py`: 164 of 164 main-text numbers, 10 supporting numbers, 531 table cells, 7 page renders. A deliberately wrong 1.299 was rejected.
- **Not independently audited again.** The audit covered the draft before round 3. The round-3 sentences were checked by the coordinator only.
