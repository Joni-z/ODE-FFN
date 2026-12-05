# Final presentation (7 minutes)

Beamer slides for the final talk: title, seven content slides, two backup slides. The storyline is in [the brief](../../handoffs/20261205-final-talk/BRIEF.md).

| File | Role |
|---|---|
| `talk.tex`, `talk.pdf` | Slides (16:9). Charts are pgfplots/TikZ, tables are booktabs. |
| `make_data.py` | Writes every printed number (`data/numbers.tex`, used as `\N{key}`), every plotted value (`data/*.dat`) and their provenance (`data/manifest.json`) from the Report 4 sources, and copies the four CelebA strips to `figures/`. |
| `check_numbers.py` | Re-reads the sources with its own code and fails if a macro, a table cell or an image copy differs, if `talk.tex` prints a three-decimal literal, or if a macro is undefined or unused. |
| `build.sh` | Data, check, compile, then PNGs in `slides/slide-NN.png`. |

```sh
./build.sh                # 150 dpi PNGs (945 x 532 px)
TALK_DPI=300 ./build.sh   # sharper PNGs
```

The build uses `latexmk`, else `tectonic`, else `pdflatex`, and needs `pdftoppm`.

Sources: `reports/report4/data/claims.json`, `docs/report4/ode-properties/{ladder,geometry}.csv`, `docs/report4/sharing-equivariance/results.csv`, `docs/report4/report4-figures/`. Scores are shown to three decimals; plots use full precision.

`slide-01.png` is the title; `slide-02` to `slide-08` are storyline slides 1 to 7; `slide-09` and `slide-10` are Backup A and B.

Fonts: the page is 160 mm wide, so 8 pt here equals 17 pt on a standard 13.33 in widescreen slide. Body text is 10 to 11 pt and the smallest chart label is 8 pt.
