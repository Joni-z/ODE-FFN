#!/usr/bin/env bash
# Regenerate the data, verify it against the sources, compile the slides and render PNGs.
set -euo pipefail
cd "$(dirname "$0")"
PY="${TALK_PYTHON:-python3}"
"$PY" make_data.py
"$PY" check_numbers.py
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
compile talk.tex .
rm -f slides/slide-*.png
pdftoppm -r "${TALK_DPI:-300}" -png talk.pdf slides/slide
ls slides | wc -l | xargs echo "slides rendered:"

# Standalone charts for the PowerPoint deck. A chart is placed at CHART_SCALE times its LaTeX
# size, so its PNG is rendered at 300 dpi of the placed size.
CHART_SCALE=1.5875  # 10 in slide / 160 mm beamer page
mkdir -p charts/pdf charts/png
rm -f charts/png/*.png
for tex in charts/*.tex; do
    name="$(basename "$tex" .tex)"
    [ "$name" = preamble ] && continue
    compile "$tex" charts/pdf
    pdftoppm -r "$("$PY" -c "print(round(300 * $CHART_SCALE))")" -png -singlefile \
        "charts/pdf/$name.pdf" "charts/png/$name"
done
ls charts/png | wc -l | xargs echo "charts rendered:"

# Editable deck: deck-spec.json and talk.pptx. Needs python-pptx and Pillow (TALK_PPTX_PYTHON).
PPTX_PY="${TALK_PPTX_PYTHON:-../../.venv/bin/python}"
if "$PPTX_PY" -c "import pptx, PIL" >/dev/null 2>&1; then
    "$PPTX_PY" make_deck_spec.py
    "$PPTX_PY" make_pptx.py
else
    echo "skipped talk.pptx: no python-pptx in $PPTX_PY"
fi
