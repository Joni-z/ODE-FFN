#!/usr/bin/env python3
"""Check the layout of deck-spec.json (exit 1 on failure); make_pptx.js renders it.

Every element lies inside the page margin, no two elements of a slide overlap (an element may sit
inside a rounded box), every text box and table row is tall enough for its text, and fonts
respect the minimum sizes (11 pt; chart labels are inside the images).
"""
import json
import sys
from itertools import combinations
from pathlib import Path

from deck_text import height

HERE = Path(__file__).resolve().parent
CELL_PAD, EDGE, MIN_SIZE = 0.07, 0.25, 11


def inside(a, b):
    return (b["type"] == "round_rect" and a["x"] >= b["x"] - 1e-6 and a["y"] >= b["y"] - 1e-6
            and a["x"] + a["w"] <= b["x"] + b["w"] + 1e-6 and a["y"] + a["h"] <= b["y"] + b["h"] + 1e-6)


def check(spec):
    errors = []
    page = spec["page"]
    for number, slide in enumerate(spec["slides"], 1):
        where = f"slide {number} ({slide['id']})"
        for e in slide["elements"]:
            label = f"{where} {e['type']} at ({e['x']}, {e['y']})"
            if e["x"] < EDGE or e["y"] < EDGE or e["x"] + e["w"] > page["w"] - EDGE or e["y"] + e["h"] > page["h"] - EDGE:
                errors.append(f"{label} leaves the page area")
            if e["type"] in ("text", "round_rect", "table") and e["size"] < MIN_SIZE:
                errors.append(f"{label} uses {e['size']} pt")
            if e["type"] in ("text", "round_rect"):
                pad = e.get("pad", 0.0)
                runs = [[(r["text"], r.get("bold", e["bold"])) for r in p] for p in e["runs"]]
                need = height(runs, e["size"], e["w"] - 2 * pad - (0.25 if e["bullets"] else 0), e["space_after"],
                              e.get("font", "body")) + 2 * pad
                if need > e["h"] + 1e-6:
                    errors.append(f"{label} needs {need:.2f} in but has {e['h']} in")
            if e["type"] == "table":
                for r, (row, have) in enumerate(zip(e["rows"], e["row_heights"])):
                    for cell, w in zip(row, e["col_widths"]):
                        need = height([[(cell, e["header"] and r == 0)]], e["size"], w - 2 * CELL_PAD) + 0.08
                        if need > have + 1e-6:
                            errors.append(f"{label} row {r} needs {need:.2f} in but has {have} in")
            if e["type"] == "image" and not (HERE / e["path"]).exists():
                errors.append(f"{label} image {e['path']} is missing")
        for a, b in combinations(slide["elements"], 2):
            if inside(a, b) or inside(b, a):
                continue
            if (a["x"] < b["x"] + b["w"] - 1e-6 and b["x"] < a["x"] + a["w"] - 1e-6
                    and a["y"] < b["y"] + b["h"] - 1e-6 and b["y"] < a["y"] + a["h"] - 1e-6):
                errors.append(f"{where}: {a['type']} at ({a['x']}, {a['y']}) overlaps {b['type']} at ({b['x']}, {b['y']})")
    return errors


if __name__ == "__main__":
    errors = check(json.loads((HERE / "deck-spec.json").read_text()))
    print("\n".join("FAIL " + e for e in errors) if errors else "layout OK")
    sys.exit(1 if errors else 0)
