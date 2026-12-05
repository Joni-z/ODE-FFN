#!/usr/bin/env bash
# Regenerate the data, verify it against the sources, render the charts and build talk.pptx.
# Needs tectonic (or latexmk/pdflatex), pdftoppm, and a Python with torch, numpy, einops,
# Pillow, node with pptxgenjs, and PPTX_SKILL (default: the worktree's ignored .venv; override with TALK_PYTHON).
set -euo pipefail
cd "$(dirname "$0")"
PY="${TALK_PYTHON:-../.venv/bin/python}"
"$PY" make_data.py
"$PY" make_summary.py
compile() {  # compile one .tex file into the directory given as $2
    if command -v tectonic >/dev/null 2>&1; then
        tectonic -o "$2" "$1"
    elif command -v latexmk >/dev/null 2>&1; then
        (cd "$(dirname "$1")" && latexmk -pdf -interaction=nonstopmode -halt-on-error \
            -outdir="$OLDPWD/$2" "$(basename "$1")")
    else
        (cd "$(dirname "$1")" && pdflatex -interaction=nonstopmode -halt-on-error \
            -output-directory="$OLDPWD/$2" "$(basename "$1")")
    fi
}
# A chart is placed at up to CHART_SCALE times its LaTeX size (10 in slide / 160 mm page),
# so its PNG is rendered at 300 dpi of that size.
CHART_SCALE=1.5875
mkdir -p charts/pdf charts/png
rm -f charts/png/*.png charts/pdf/*.pdf
for tex in charts/*.tex; do
    name="$(basename "$tex" .tex)"
    [ "$name" = preamble ] && continue
    [ -n "${TALK_ONLY:-}" ] && [ "$name" != "$TALK_ONLY" ] && continue
    compile "$tex" charts/pdf
    pdftoppm -r "$("$PY" -c "print(round(300 * $CHART_SCALE))")" -png -singlefile \
        "charts/pdf/$name.pdf" "charts/png/$name"
done
ls charts/png | wc -l | xargs echo "charts rendered:"
"$PY" make_deck_spec.py
"$PY" make_short_spec.py
"$PY" check_numbers.py
"$PY" check_layout.py
# pptxgenjs (npm install in this folder) and the pptx skill's scripts/apply_theme.js (PPTX_SKILL=<skill dir>)
NODE_PATH="$PWD/node_modules" node make_pptx.js
