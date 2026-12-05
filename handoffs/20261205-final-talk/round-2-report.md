# Round 2 report: editable PowerPoint deck

5 Dec 2026 · Worker: Claude (Fable) · STATUS: DONE

## Result

`presentations/final-talk/talk.pptx`: the same 10 slides, titles, numbers and order, on a 10 × 5.625 in page. Titles, body text, the callout, the slide-5 number table, the slide-7 test table, conclusion lines and backup bullets are native editable objects. Charts are images. Slides 1 to 8 carry the "Script." paragraphs of `script.html` as speaker notes; the backup slides have none.

| Command (in `presentations/final-talk/`) | Exit | Output |
|---|---|---|
| `./build.sh` | 0 | `OK: 43 macros, 89 table cells in 11 tables, 4 image strips match their sources`; `slides rendered: 10`; `charts rendered: 9`; `wrote deck-spec.json: 10 slides, 60 elements, 8 with notes`; `layout OK; wrote talk.pptx: 10 slides, 8 with speaker notes` |
| `../../.venv/bin/python make_pptx.py --single-slides DIR`, then `qlmanage -t` per file | 0 | 10 PNG renders |

The venv is `<worktree>/.venv` (ignored by Git) with python-pptx 1.0.2 and Pillow.

## Files (all under `presentations/final-talk/`)

- `charts/`: `preamble.tex` and nine standalone sources (`block-diagram`, `rank`, `dumbbell`, `merge-equation`, `rate`, `fold-sketch`, `fold-counts`, `solver`, `ratios`), `charts/pdf/` and `charts/png/` (300 dpi at the placed size, white background).
- `talk.tex` now inputs those sources (package `standalone`); `talk.pdf` and `slides/` rebuilt.
- `make_deck_spec.py` → `deck-spec.json`; `make_pptx.py` → `talk.pptx`; `deck_text.py`; `build.sh`, `check_numbers.py` (now also scans `charts/*.tex`) and `README.md` updated.

## How the layout was checked

1. **Script, in `make_pptx.py`, before writing.** Every element inside the page with a 0.15 in edge; no two elements of a slide overlap; every text box and table row is tall enough for its text wrapped with Arial metrics plus 4 %; fonts at least 10 pt (text) and 12 pt (tables). It failed twice during the work (a wrapped caption on slide 6, the footnote on slide 10) and passes now.
2. **Rendered images.** No LibreOffice here. Keynote would not open the file by script: its first-run "What's New" window blocks, and this session has no accessibility permission to dismiss it. I rendered each slide with macOS Quick Look from single-slide copies and looked at all ten: no overlap, no overflow.
3. **Notes** were read back from `talk.pptx` with python-pptx: 8 slides with text, 2 without.

## Decisions

- **Chart size.** Charts keep their LaTeX size and are placed at 1.5875× (10 in / 160 mm), or 0.87 to 0.95 of that where the slot is smaller. The smallest label (8 pt in LaTeX) is 11.0 pt or more on the slide.
- **Legends moved into the images** (ranking, dumbbell, learning-rate plot), so no text box sits on top of an image. The beamer slides show the same charts.
- **Merge equation** on slide 5 is a tenth image (`merge-equation`); a formula is not editable text in Google Slides.
- **Face strips** are the four existing PNGs in `figures/`, placed as four images with text labels.
- **Spec additions** beyond the three element types: `rect` for the accent rule, and optional `runs`, `space_after`, `fill`, `pad` on text and `row_heights`, `h`, `styles` on tables. `text` always holds the plain string.
- **Sizes.** Titles 26 pt bold, body 14 to 18 pt, tables 12 pt, chart captions 12 pt, two footnotes 11 pt. Font Arial. Colors as beamer (ink 1E2329, gray 363E47, ODE 2D6492, linear 007E78, accent B55B21).
- **No slide numbers** in the pptx; PowerPoint and Google Slides add them natively.

## Left open

- Not opened in PowerPoint or Google Slides. Quick Look hangs on any deck with speaker notes, including a minimal python-pptx one, so the full `talk.pptx` was rendered only as note-free single slides.
- Title wrapping is reserved conservatively: "We test ODE solver steps as the FFN against SwiGLU" and the Backup B title have room for two lines but fit on one in Quick Look, which leaves a gap above the accent rule.
- In Quick Look the Backup A bullet squares sit left of the text margin; the XML uses the standard hanging indent, so check it once in the target app.
- `talk.tex` still has the 0.66 pt overfull hbox on the Q3 slide.
- I launched Keynote and quit it again; its first-run window may reappear on next launch.

Nothing committed.
