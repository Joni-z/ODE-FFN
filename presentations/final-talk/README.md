# Final presentation (7 minutes)

Beamer slides for the final talk: title, seven content slides, two backup slides. The storyline is in [the brief](../../handoffs/20261205-final-talk/BRIEF.md).

| File | Role |
|---|---|
| `talk.tex`, `talk.pdf` | Slides (16:9). Charts are pgfplots/TikZ, tables are booktabs. |
| `make_data.py` | Writes every printed number (`data/numbers.tex`, used as `\N{key}`), every plotted value (`data/*.dat`) and their provenance (`data/manifest.json`) from the Report 4 sources, and copies the four CelebA strips to `figures/`. |
| `check_numbers.py` | Re-reads the sources with its own code and fails if a macro, a table cell or an image copy differs, if `talk.tex` prints a three-decimal literal, or if a macro is undefined or unused. |
| `build.sh` | Data, check, compile, slide PNGs, charts, deck spec and PowerPoint. |

```sh
./build.sh                # data, check, talk.pdf, slides/, charts/, deck-spec.json, talk.pptx
TALK_DPI=150 ./build.sh   # smaller slide PNGs (default 300 dpi)
```

The build uses `tectonic`, else `latexmk`, else `pdflatex`, and needs `pdftoppm`. The PowerPoint step needs python-pptx and Pillow: `python3 -m venv ../../.venv && ../../.venv/bin/pip install python-pptx pillow` (`.venv` is ignored by Git), or set `TALK_PPTX_PYTHON`.

## Editable deck

| File | Role |
|---|---|
| `charts/*.tex`, `charts/preamble.tex` | One standalone source per chart; `talk.tex` inputs the same files. `charts/pdf/` holds the vector output, `charts/png/` the 300 dpi images at their slide size. |
| `make_deck_spec.py`, `deck-spec.json` | The 10 slides as text, tables and images in inches on a 10 x 5.625 in page, with speaker notes from the "Script." paragraphs of `script.html`. |
| `make_pptx.py`, `talk.pptx` | Checks the layout (page bounds, overlaps, text fit, font sizes), then writes the deck. Text and tables are editable; charts are images. |
| `deck_text.py` | Arial text measurement used by both scripts. |

Besides `text`, `table` and `image`, the spec has `rect` (the accent rule). A `text` element also carries `runs` (bold and colored segments), `space_after`, and `fill` with `pad` for the callout; a `table` carries `row_heights`, `h` and `styles` (per-cell bold and color).

To look at the deck without PowerPoint: `make_pptx.py --single-slides DIR`, then `qlmanage -t -s 1500 -o DIR DIR/slide-NN.pptx` for each file. Quick Look hangs on any deck with speaker notes, so these copies have none.

Sources: `reports/report4/data/claims.json`, `docs/report4/ode-properties/{ladder,geometry}.csv`, `docs/report4/sharing-equivariance/results.csv`, `docs/report4/report4-figures/`. Scores are shown to three decimals; plots use full precision.

`slide-01.png` is the title; `slide-02` to `slide-08` are storyline slides 1 to 7; `slide-09` and `slide-10` are Backup A and B.

Fonts: the page is 160 mm wide, so 8 pt here equals 17 pt on a standard 13.33 in widescreen slide. Body text is 10 to 11 pt and the smallest chart label is 8 pt.

## Google Slides

The deck was also built in Google Slides from `deck-spec.json` with `make_gslides_requests.py` (one Slides API batch per slide; images load from the public GitHub copies under `charts/png/`). In Google Slides, three elements were then moved by hand after a render check: the slide-5 table and its footnote, and the slide-7 ratio chart and text, because Google tables render taller than requested. Speaker notes hold the script of the Google Doc draft.
