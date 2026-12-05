# Round 1 report: final-talk slides

5 Dec 2026 · Worker: Claude (Fable) · STATUS: DONE

## Result

10 slides (title, 7 content, 2 backup) in `presentations/final-talk/talk.pdf`, rendered to `slides/slide-01.png` … `slide-10.png` at 150 dpi (945 × 532 px). I looked at all ten renders: no overflow, no overlapping labels.

| Command (in `presentations/final-talk/`) | Exit | Output |
|---|---|---|
| `./build.sh` (make_data, check, tectonic, pdftoppm) | 0 | 10 pages; one overfull hbox of 0.66 pt on the Q3 slide (not visible) and a harmless missing-character warning in pgfplots' measuring pass on the Q2 slides |
| `python3 check_numbers.py` | 0 | `OK: 43 macros, 89 table cells in 11 tables, 4 image strips match their sources` |

`check_numbers.py` also failed as intended during the work (unused macros, three-decimal literals in `talk.tex`).

## Decisions the brief did not settle

1. **Block diagram.** `ffn.py` runs `W_out(ode2(SiLU(ode1(W_in x))))`, so the diagram shows two solves, `P1` before SiLU and `P2` after it, not one solve after SiLU as the brief sketched. This matches the merge equation on slide 4.
2. **Font size.** A 16:9 beamer page is 160 mm wide. 14 pt there cannot fit 15 bars, so I read "≥ 14 pt" at standard widescreen size (13.33 in): the smallest chart label is 8 pt, which is 17 pt at that size.
3. **Slide 3, fourth row.** The gap column is "first − second" for every row, so the gate row is labelled "T / native" with +1.199.
4. **Slide 6 table.** The projection row reads "met at 20k" (lead +0.024 → −0.003), since that prediction held; the other two rows are "not met" and the overall verdict is "not supported". The broken-symmetry row shows the shared lead on Ring8, W25, W50 at 20k (+0.024, −0.007, +0.013). All four values are the `*_pooled_sw2_minus_shared` columns of `results.csv` for the independent-stage model.
5. **Slide 5.** K1 fold counts are plotted for epochs 0–160 from `geometry.csv`; K1-4x is the single epoch-100 point from `claims.json`. The fold sketch is illustrative, not data.
6. **Titles** were shortened to fit one line; the title slide is unnumbered in the storyline but is `slide-01.png`.
7. **No LaTeX distribution on this machine**, only `tectonic` (XeTeX). `build.sh` prefers `latexmk` like Report 4's; that path is untested here. Theme is a plain custom one (metropolis not used).

## Not done

No speaker notes, PPTX or script (the coordinator writes the script). No external review of the slides. 150 dpi gives small PNGs; `TALK_DPI=300 ./build.sh` gives 1890 × 1063 px if the Google Doc needs sharper images.

## Files

`presentations/final-talk/`: `talk.tex`, `talk.pdf`, `make_data.py`, `check_numbers.py`, `build.sh`, `README.md`, `data/` (numbers.tex, manifest.json, 11 `.dat`), `figures/` (4 PNG copies), `slides/` (10 PNG). Nothing committed.
