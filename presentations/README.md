# Final presentation (7 minutes)

The talk on the storyline of [brief v2](../handoffs/20261205-final-talk/BRIEF-v2.md): 11 main slides and 3 backup slides in `talk.pptx`. The beamer deck of rounds 1 and 2 was dropped; `slides/slide-NN.png` are Quick Look renders of the PowerPoint slides.

```sh
./build.sh    # data, charts, deck-spec.json, number check, layout check, talk.pptx
```

It needs `tectonic` (or `latexmk`/`pdflatex`), `pdftoppm`, and a Python with torch, numpy, einops, python-pptx and Pillow. The default is the ignored `../.venv`; set `TALK_PYTHON` for another.

| File | Role |
|---|---|
| `make_data.py` | Writes every number (`data/numbers.tex`), every plotted value (`data/*.dat`) and their provenance (`data/manifest.json`) from the Report 3 and Report 4 sources; counts FFN parameters and MACs on the modules of `ffn.py` and `model_jit.py`. |
| `check_numbers.py` | Re-reads the sources with its own code (FFN counts from the layer shapes) and fails on any difference, on a three-decimal literal in a chart or in `make_deck_spec.py`, and on an undefined or unused number. |

## Editable deck

| File | Role |
|---|---|
| `charts/*.tex`, `charts/preamble.tex` | One standalone source per chart; `talk.tex` inputs the same files. `charts/pdf/` holds the vector output, `charts/png/` the 300 dpi images at their slide size. |
| `make_deck_spec.py`, `deck-spec.json` | The 10 slides as text, tables and images in inches on a 10 x 5.625 in page, with speaker notes written in `make_deck_spec.py` (numbers as `[[key]]` tokens). |
| `check_layout.py` | Checks the spec: page margins, overlaps (an element may sit inside a rounded box), text fit, 11 pt minimum. |
| `make_pptx.js`, `talk.pptx` | pptxgenjs structured deck: theme (Cambria/Calibri, scheme colors), layouts CONTENT, TITLE_DARK and CLOSING_DARK, sections, notes. Needs `npm install` here and `PPTX_SKILL` pointing at the pptx skill (for `scripts/apply_theme.js`). |
| `deck_text.py` | Calibri/Cambria text measurement (Carlito/Caladea or Arial fallback). |

Besides `text`, `table` and `image`, the spec has `round_rect` (a rounded tinted box holding text: takeaways, setup cards, chips). Text elements carry `role` (label, title, lead, takeaway), `font` (heading or body) and `valign`. A `text` element also carries `runs` (bold and colored segments), `space_after`, and `fill` with `pad` for the callout; a `table` carries `row_heights`, `h` and `styles` (per-cell bold and color).

To look at the deck without PowerPoint: `make_pptx.py --single-slides DIR`, then `qlmanage -t -s 1500 -o DIR DIR/slide-NN.pptx` for each file. Quick Look hangs on any deck with speaker notes, so these copies have none.

Sources: `reports/report4/data/claims.json`, `docs/report4/ode-properties/{ladder,geometry}.csv`, `docs/report4/sharing-equivariance/results.csv`, `docs/report4/report4-figures/`. Scores are shown to three decimals; plots use full precision.

`slide-01.png` is the title; `slide-02` to `slide-08` are storyline slides 1 to 7; `slide-09` and `slide-10` are Backup A and B.

Fonts: the page is 160 mm wide, so 8 pt here equals 17 pt on a standard 13.33 in widescreen slide. Body text is 10 to 11 pt and the smallest chart label is 8 pt.

## Google Slides

The deck was also built in Google Slides from `deck-spec.json` with `make_gslides_requests.py` (one Slides API batch per slide; images load from the public GitHub copies under `charts/png/`). In Google Slides, three elements were then moved by hand after a render check: the slide-5 table and its footnote, and the slide-7 ratio chart and text, because Google tables render taller than requested. Speaker notes hold the script of the Google Doc draft.
