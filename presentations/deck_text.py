"""Text measurement shared by make_deck_spec.py and check_layout.py (inches).

The deck uses Calibri (body) and Cambria (headings). Their metrics come from the fonts themselves
or from the metric-compatible Carlito and Caladea that LibreOffice bundles; Arial is the last,
wider and therefore safe, fallback.
"""
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

FONT_DIRS = [Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts"), Path("/Library/Fonts"),
             Path.home() / "Library/Fonts", Path("/Applications/LibreOffice.app/Contents/Resources/fonts/truetype"),
             Path("/usr/share/fonts/truetype/crosextra"), Path("/usr/share/fonts/truetype/msttcorefonts"),
             Path("C:/Windows/Fonts"), Path("/System/Library/Fonts/Supplemental")]
FILES = {("body", False): ["Calibri.ttf", "calibri.ttf", "Carlito-Regular.ttf", "Arial.ttf", "arial.ttf"],
         ("body", True): ["Calibri Bold.ttf", "calibrib.ttf", "Carlito-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"],
         ("heading", False): ["Cambria.ttf", "Caladea-Regular.ttf", "Arial.ttf", "arial.ttf"],
         ("heading", True): ["Cambria Bold.ttf", "cambriab.ttf", "Caladea-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"]}
LINE = 1.22     # line height in units of the font size (Calibri at single spacing; Cambria is 1.17)
SAFETY = 1.03   # renderers differ slightly; measure text 3% wider than the font metrics


@lru_cache(maxsize=None)
def _font(font, bold):
    for name in FILES[(font, bold)]:
        for folder in FONT_DIRS:
            if (folder / name).exists():
                return ImageFont.truetype(str(folder / name), 200)
    raise SystemExit(f"no font file for {font}; add its folder to FONT_DIRS")


def width(text, size, bold=False, font="body"):
    """Width of one unwrapped string in inches."""
    return _font(font, bold).getlength(text) / 200 * size / 72 * SAFETY


def wrap(runs, size, box_width, font="body"):
    """Greedy word wrap of one paragraph given as [(text, bold), ...]; returns the line count."""
    words = []
    for text, bold in runs:
        for i, word in enumerate(text.split(" ")):
            words.append((word, bold, i > 0))  # third item: preceded by a space
    lines, used = 1, 0.0
    for word, bold, spaced in words:
        w = width(word, size, bold, font)
        gap = width(" ", size, bold, font) if spaced and used else 0.0
        if used and used + gap + w > box_width:
            lines, used = lines + 1, w
        else:
            used += gap + w
    return lines


def height(paragraphs, size, box_width, space_after=0.0, font="body"):
    """Height in inches of paragraphs [[(text, bold), ...], ...] wrapped into box_width."""
    lines = sum(wrap(p, size, box_width, font) for p in paragraphs)
    return lines * size * LINE / 72 + space_after / 72 * (len(paragraphs) - 1)
