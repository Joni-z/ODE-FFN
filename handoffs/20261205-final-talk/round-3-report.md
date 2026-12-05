# Round 3 report: the talk rebuilt on the new storyline

6 Dec 2026 · Worker: Claude (Fable) · STATUS: DONE

## Result

`presentations/final-talk/talk.pptx`: 14 slides. Brief v2 says "10 main" but numbers 11, so there are 11 main slides and 3 backup slides. Speaker notes on the 11 main slides (70 to 99 words each). Charts are 300-dpi standalone LaTeX PNGs; text and the two table slides are editable.

| # | Title | Charts |
|---|---|---|
| 1 | What Does a Hidden ODE Add to an FFN? | none |
| 2 | The ODE-FFN block is a truncated ODE solution | `ode-equations`, `block-diagram` |
| 3 | A fair test: the authors' recipe for every model | `rank` |
| 4 | Axes 1–2: more accuracy and the nonlinearity add nothing | `dumbbell` (with K8/K1), `synthetic` |
| 5 | Axes 3–4: constraints buy width; sharing helps on Ring8 | `constraints`, `volume`, `sharing-bars` |
| 6 | On Ring8, generation error is symmetry breaking | Report 3 sample image, `orbit`, `c8` |
| 7 | Sharing does not create an equivariance bias | three-test table, `rotation` |
| 8 | ODE behaviour is learned, not built in | `fold-counts`, `solver`, `geometry` |
| 9 | The linear factors precondition training | `precondition-eq`, `rate`, `kappa` |
| 10 | Our scheme: train factored, deploy a plain MLP | `scheme-diagram`, `compare` |
| 11 | A hidden ODE adds a trainable shell, not accuracy | none |
| A | Backup A: Limitations | none |
| B | Backup B: Matched-noise CelebA samples look alike | four strips |
| C | Backup C: FID50k at epoch 160, all image models | two tables |

## Checks

| Command (in `presentations/final-talk/`) | Exit | Output |
|---|---|---|
| `./build.sh` | 0 | `wrote 47 macros, 20 tables, 4 image strips`; `charts rendered: 19`; `OK: 47 macros, 204 table cells in 20 tables, 4 image strips match their sources`; `layout OK; wrote talk.pptx: 14 slides, 11 with speaker notes` |
| `make_pptx.py --single-slides`, then Quick Look per slide | 0 | 14 renders, saved as `slides/slide-01.png` … `slide-14.png`; I looked at all of them |

`check_numbers.py` now reads Report 3's `evidence.json`, recomputes the FFN counts from the layer shapes (independent of the torch module count in `make_data.py`), compares plotted values numerically, and scans the charts and `make_deck_spec.py` for three-decimal literals. It failed several times during the work and passes now.

## Numbers that are new

- **FFN counts (computed).** SwiGLU 4,723,456 parameters and 4.72M MACs per token per block; factored R1 4,723,200 training parameters; merged MLP 1.84M MACs, a 60.9% reduction. Inference parameters 95.8M against 130.4M (−26.5%) come from `claims.json` (`params-mlp`, `params-common`).
- **Report 3.** Synthetic bars, sharing bars, C8 rows, optimizer geometry and the error decomposition come from `evidence.json`. "46× lower hidden error" is the ratio of the two Ring8 `rho` values. The Muon/AdamW chart uses the Free ISRU rows (Product16).
- **Rotation error chart** is new, from `results.csv` (`model_asymmetry`, Ring8, 5k to 20k, shared against independent stages).

## Deviations and things left out

1. **Beamer dropped**, as the brief allows: `talk.tex`, `talk.pdf` and the old slide PNGs are deleted. `script.html` and `make_gslides_requests.py` are untouched; `script.html` is the old script.
2. **"Generation trajectories are not straighter either" is not on slide 7.** I found no source for it in the allowed files.
3. **Slide 9 predictions and slide 10 comparison are text lines beside charts**, not tables; only slide 7 and Backup C have tables. Both tables have free space below them.
4. **Slide 10 shows no drawbacks**; slides say "ties" or "matches", never "beats". Limitations are only on Backup A.
5. **Chart label sizes.** Several charts are placed below the round-2 scale to fit three per slide: labels are about 10 pt on slides 5, 6, 8, 9, about 9 pt for the dumbbell on slide 4, and about 7.6 pt for the reused block diagram on slide 2. Slides 2, 6, 10 and 11 have unused space at the bottom that could take larger charts.
6. **Slides 4 and 5 titles wrap to two lines** (56 and 55 characters at 26 pt).
7. **Constraint chart labels** say "widest", "wider" and "narrowed to K1's width" instead of printing widths, which are not in the checked sources.
8. **Backup C** lists the 15 models with an epoch-160 score, not the six runs stopped at epoch 100.
9. **Small integers in the notes** written as words ("eight", "four times", "ten percent", "sixty percent") are not macro-checked; all digits in the notes are.
10. Not opened in PowerPoint or Google Slides; Quick Look renders only, without notes (it hangs on decks with notes). Notes were not re-read from the file this round; the build reports 11.

The venv (`<worktree>/.venv`, ignored) now also holds torch, numpy, einops and timm. Nothing committed.
