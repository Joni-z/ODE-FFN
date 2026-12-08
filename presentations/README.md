# Final talk

A 7-minute talk with 11 slides, final since 8 December 2026.

| File | Role |
|---|---|
| `talk.pptx` | The final deck. The authoritative copy is the one on the user's MacBook, finished by hand in PowerPoint and committed from there |
| `talk-script.docx` | The spoken script, English first and Chinese after it, with a time budget per slide. The user edits it by hand |
| `talk-script.md` | An earlier plain-text version of the script, older than the Word file |

Do not run `build.sh` to change the final deck, because it would overwrite the hand edits. Change the deck in PowerPoint and propose script changes in the chat.

## Storyline

1. Motivation. A residual block is one Euler step, so the FFN's hidden map is made an ODE flow, solved by a truncated Taylor series.
2. Four ablations on CelebA, one slide each, namely Taylor order, the response q, the structure of P and sharing. None gives an ODE gain.
3. What remains is linear factors around SiLU. They merge into a plain MLP and train with a roughly threefold larger effective step.
4. The merged MLP ties SwiGLU with 26.5% fewer inference parameters.
5. A side finding on sharing and the symmetry of Ring8.

The talk was written before Addendum 11. That run later showed that a plain MLP at 12 times the FFN learning rate ties both the factored model and SwiGLU ([STATUS](../STATUS.md)).

## Generator, kept for reference

`build.sh` regenerated the deck before the hand edits. `make_data.py` writes the numbers and plotted values with their provenance, `check_numbers.py` re-reads the sources, the charts are standalone LaTeX files in `charts/`, `make_deck_spec.py` and `make_short_spec.py` write `deck-spec.json`, `check_layout.py` checks the layout and `make_pptx.js` builds the PowerPoint file with pptxgenjs. It needs `tectonic`, `pdftoppm`, a Python with python-pptx and Pillow, and `npm install` in this folder.

The design history is in [handoffs/20261205-final-talk](../handoffs/20261205-final-talk/), and the earlier README is archived in [docs/history/2026-12-08-pause](../docs/history/2026-12-08-pause/presentations-README.md).
