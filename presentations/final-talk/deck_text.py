"""Text measurement shared by make_deck_spec.py and make_pptx.py (Arial metrics, in inches)."""
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

FONT_DIRS = [Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts"),
             Path("/usr/share/fonts/truetype/msttcorefonts"), Path("C:/Windows/Fonts")]
LINE = 1.2      # line height in units of the font size (single spacing in PowerPoint)
SAFETY = 1.04   # renderers differ slightly; measure text 4% wider than Arial's metrics


@lru_cache(maxsize=None)
def _font(bold):
    names = ["Arial Bold.ttf", "arialbd.ttf", "Arial_Bold.ttf"] if bold else ["Arial.ttf", "arial.ttf"]
    for folder in FONT_DIRS:
        for name in names:
            if (folder / name).exists():
                return ImageFont.truetype(str(folder / name), 200)
    raise SystemExit("Arial not found; install it or add its folder to FONT_DIRS")


def width(text, size, bold=False):
    """Width of one unwrapped string in inches."""
    return _font(bold).getlength(text) / 200 * size / 72 * SAFETY


def wrap(runs, size, box_width):
    """Greedy word wrap of one paragraph given as [(text, bold), ...]; returns the line count."""
    words = []
    for text, bold in runs:
        for i, word in enumerate(text.split(" ")):
            words.append((word, bold, i > 0))  # third item: preceded by a space
    lines, used = 1, 0.0
    for word, bold, spaced in words:
        w = width(word, size, bold)
        gap = width(" ", size, bold) if spaced and used else 0.0
        if used and used + gap + w > box_width:
            lines, used = lines + 1, w
        else:
            used += gap + w
    return lines


def height(paragraphs, size, box_width, space_after=0.0):
    """Height in inches of paragraphs [[(text, bold), ...], ...] wrapped into box_width."""
    lines = sum(wrap(p, size, box_width) for p in paragraphs)
    return lines * size * LINE / 72 + space_after / 72 * (len(paragraphs) - 1)
