STATUS: DONE

## Changes

- Created `presentations/talk-script.md` (11-slide, ~7-minute spoken English script derived strictly from `handoffs/20261207-talk-script/deck-text.md`).
- Created `handoffs/20261207-talk-script/round-1-report.md` (this report).
- Did not edit any other repository files, commit, push, or run training.

## Checks

1. **Word count via `wc -w` (script body only, excluding headings and `Total:` header line)**

   Command:
   ```sh
   grep -v '^#' presentations/talk-script.md | grep -v '^Total:' | wc -w
   ```
   Exit code: `0`
   Output: `910` (target range: `880–950`; `910 / 130 = 7.00` minutes).

   Per-slide breakdown (each slide body piped to `wc -w`, exit code `0`):

   | Slide | Title | Time budget | Words (`wc -w`) | Est. time @ 130 wpm |
   | --- | --- | --- | ---: | ---: |
   | 1 | FFN for Diffusion Model | 0:00–0:15 (0:15) | 38 | 0:18 |
   | 2 | Motivation | 0:15–1:00 (0:45) | 103 | 0:48 |
   | 3 | Taylor order | 1:00–1:35 (0:35) | 70 | 0:32 |
   | 4 | Nonlinearity | 1:35–2:10 (0:35) | 84 | 0:39 |
   | 5 | Operator structure | 2:10–2:45 (0:35) | 72 | 0:33 |
   | 6 | Parameter sharing | 2:45–3:20 (0:35) | 76 | 0:35 |
   | 7 | Effective step | 3:20–4:10 (0:50) | 105 | 0:48 |
   | 8 | Factored MLP | 4:10–5:00 (0:50) | 104 | 0:48 |
   | 9 | Stage sharing | 5:00–5:40 (0:40) | 86 | 0:40 |
   | 10 | Ring8 symmetry | 5:40–6:25 (0:45) | 96 | 0:44 |
   | 11 | Findings | 6:25–7:00 (0:35) | 76 | 0:35 |
   | **Total** | | **7:00** | **910** | **7:00** |

2. **Number verification against `handoffs/20261207-talk-script/deck-text.md`**

   Command: Python token check over `presentations/talk-script.md` body against `handoffs/20261207-talk-script/deck-text.md`.
   Exit code: `0`, `Missing digit tokens: []`.

   List of all numbers used in the script body (all present in `deck-text.md`):
   - **Numeric/digit tokens (all appear on visible slides in `deck-text.md`):**
     - Slide 3: `JiT-B/16` (`16`), `128` (CelebA 128), `FID-50K` (`50K`), `160` (epoch 160), `1`, `2`, `4`, `8` (Taylor orders)
     - Slide 4: `SW2` (`2`)
     - Slide 6: `1200` (hidden width with two matrices), `1536` (hidden width with one matrix)
     - Slide 8: `FID-50K` (`50K`), `24.234` (ours), `24.304` (SwiGLU), `26.5%` (fewer inference parameters), `60.9%` (fewer FFN operations per token)
     - Slide 9: `Ring8` (`8`), `8` (8 Gaussians on a circle)
     - Slide 10: `Ring8` (`8`), `8` (8 rotations), `SW2` (`2`), `0.133`, `0.053` (ISRU-D improvement), `11`, `16` (11 of 16 checks)
     - Slide 11: `Ring8` (`8`), `SW2` (`2`)
   - **Spelled-out quantities (all correspond to visible slide text / notes in `deck-text.md`):**
     - `one` (one Euler step, one side finding, one matrix, one bounded response), `two` (two synthetic tasks, two hidden maps, two separate matrices), `three` (three times larger effective step = `×3`, three findings), `four` (four design choices / ablations, four times the base learning rate = `4×`, four-step ODE / four solver stages, all four models), `eight` (eight responses, eight modes), `quarter` (a quarter fewer inference parameters).

3. **Rule compliance checks**

   - `y prime equals P y` occurs once (Slide 2); no equations beyond the slides.
   - Slide 3 reads out no per-order FID values.
   - Slides 5 and 8 state the FFN learning rates once each, briefly, without justifying or discussing them.
   - Slide 8 says our deployed MLP *matches* SwiGLU (`24.234` vs `24.304`), never uses "beats" or "outperforms", stresses fair comparison (matched training budget and evaluation), states the parameter (`26.5%`) and operation (`60.9%`) advantages, and lists no drawbacks.
   - Slides 9–10 are introduced after the main result ("Beyond the main line..."), state that rotation averaging helps all four models, and state that evidence for a symmetry effect of sharing is mixed (`11 of 16 checks`).
   - Slide 11 delivers the three findings as on the slide, the next step from the notes, and ends with "Thank you."
   - `git status --short` verified only `presentations/talk-script.md` and `handoffs/20261207-talk-script/round-1-report.md` were created by this task.

## Questions

None.

## Notes

- **Slide 1 notes vs. visible deck order:** Slide 1's speaker notes mention following the synthetic-data lead before ending with the plain MLP ("follow the one lead it gave us into synthetic data, and end with the part that turned out to be useful: a way to train a plain MLP..."). In the actual deck, Part 2 (Our block / Factored MLP, Slides 7–8) comes *before* Part 3 (Side finding: sharing / Ring8, Slides 9–10). Per the stop-condition rule ("follow the visible slide text and list the conflict under Notes"), Slide 1's opening roadmap follows the visible slide order.
- **Stage directions:** Omitted entirely so `wc -w` on the script body equals the exact spoken word count (`910` words).
- **Time budgets:** Minor 5-second adjustments on Slides 8 (`0:50` vs `0:45`), 10 (`0:45` vs `0:40`), and 11 (`0:35` vs `0:30`) keep the total at `7:00` and align each slide's allocation with its exact spoken word count at 130 wpm.
