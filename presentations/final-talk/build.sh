#!/usr/bin/env bash
# Regenerate the data, verify it against the sources, compile the slides and render PNGs.
set -euo pipefail
cd "$(dirname "$0")"
PY="${TALK_PYTHON:-python3}"
"$PY" make_data.py
"$PY" check_numbers.py
if command -v latexmk >/dev/null 2>&1; then
    latexmk -pdf -interaction=nonstopmode -halt-on-error talk.tex
elif command -v tectonic >/dev/null 2>&1; then
    tectonic talk.tex
else
    pdflatex -interaction=nonstopmode -halt-on-error talk.tex
    pdflatex -interaction=nonstopmode -halt-on-error talk.tex
fi
rm -f slides/slide-*.png
pdftoppm -r "${TALK_DPI:-150}" -png talk.pdf slides/slide
ls slides | wc -l | xargs echo "slides rendered:"
