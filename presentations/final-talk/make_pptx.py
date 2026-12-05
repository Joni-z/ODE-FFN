#!/usr/bin/env python3
"""Build talk.pptx from deck-spec.json with python-pptx, after checking the layout.

Layout check (exit 1 on failure): every element lies on the page, no two elements of a slide
overlap, every text box and table row is tall enough for its text in Arial metrics, and fonts
respect the minimum sizes. Text and tables are native, editable objects; charts are images.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from deck_text import height

HERE = Path(__file__).resolve().parent
ALIGN = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}
NO_STYLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"
CELL_PAD, EDGE = 0.06, 0.15
MIN_SIZE = {"text": 10, "table": 12}


def check(spec):
    errors = []
    page = spec["page"]
    for number, slide in enumerate(spec["slides"], 1):
        where = f"slide {number} ({slide['id']})"
        for e in slide["elements"]:
            label = f"{where} {e['type']} at ({e['x']}, {e['y']})"
            if e["x"] < EDGE or e["y"] < EDGE or e["x"] + e["w"] > page["w"] - EDGE or e["y"] + e["h"] > page["h"] - EDGE:
                errors.append(f"{label} leaves the page area")
            if e["type"] in MIN_SIZE and e["size"] < MIN_SIZE[e["type"]]:
                errors.append(f"{label} uses {e['size']} pt")
            if e["type"] == "text":
                pad = e.get("pad", 0.0)
                runs = [[(r["text"], r.get("bold", e["bold"])) for r in p] for p in e["runs"]]
                need = height(runs, e["size"], e["w"] - 2 * pad - (0.25 if e["bullets"] else 0), e["space_after"]) + 2 * pad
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
            if (a["x"] < b["x"] + b["w"] - 1e-6 and b["x"] < a["x"] + a["w"] - 1e-6
                    and a["y"] < b["y"] + b["h"] - 1e-6 and b["y"] < a["y"] + a["h"] - 1e-6):
                errors.append(f"{where}: {a['type']} at ({a['x']}, {a['y']}) overlaps {b['type']} at ({b['x']}, {b['y']})")
    return errors


def style_run(run, font, size, bold, color):
    run.font.name, run.font.size, run.font.bold = font, Pt(size), bold
    run.font.color.rgb = RGBColor.from_string(color)


def add_text(slide, e, font):
    if e.get("fill"):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
        shape.adjustments[0] = 0.06
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(e["fill"])
        shape.line.fill.background()
        shape.shadow.inherit = False
    else:
        shape = slide.shapes.add_textbox(Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    pad = Inches(e.get("pad", 0.0))
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = pad
    for i, runs in enumerate(e["runs"]):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = ALIGN[e["align"]]
        p.line_spacing = 1.0
        p.space_before = Pt(0)
        p.space_after = Pt(e["space_after"] if i < len(e["runs"]) - 1 else 0)
        if e["bullets"]:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.25))), pPr.set("indent", str(-Inches(0.25)))
            color = etree.SubElement(pPr, qn("a:buClr"))
            etree.SubElement(color, qn("a:srgbClr")).set("val", "007E78")
            etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
            etree.SubElement(pPr, qn("a:buChar")).set("char", "■")
        for r in runs:
            style_run(p.add_run(), font, e["size"], r.get("bold", e["bold"]), r.get("color", e["color"]))
            p.runs[-1].text = r["text"]


def border(cell, side, width_pt, color="1E2329"):
    tcPr = cell._tc.get_or_add_tcPr()
    line = etree.SubElement(tcPr, qn(f"a:{side}"), w=str(Pt(width_pt)), cap="flat", cmpd="sng", algn="ctr")
    fill = etree.SubElement(line, qn("a:solidFill"))
    etree.SubElement(fill, qn("a:srgbClr")).set("val", color)
    etree.SubElement(line, qn("a:prstDash")).set("val", "solid")


def add_table(slide, e, font, ink):
    rows, cols = len(e["rows"]), len(e["col_widths"])
    frame = slide.shapes.add_table(rows, cols, Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
    table = frame.table
    tblPr = table._tbl.tblPr
    for flag in ("firstRow", "bandRow"):
        tblPr.set(flag, "0")
    tblPr.find(qn("a:tableStyleId")).text = NO_STYLE
    for c, w in enumerate(e["col_widths"]):
        table.columns[c].width = Inches(w)
    for r, row in enumerate(e["rows"]):
        table.rows[r].height = Inches(e["row_heights"][r])
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(CELL_PAD)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            style = e["styles"].get(f"{r},{c}", {})
            p = cell.text_frame.paragraphs[0]
            p.alignment = ALIGN[e["col_align"][c]]
            style_run(p.add_run(), font, e["size"], style.get("bold", e["header"] and r == 0), style.get("color", ink))
            p.runs[-1].text = value
            # booktabs rules: heavy above the first and below the last row, light below the header
            for side in ("lnL", "lnR"):
                etree.SubElement(cell._tc.get_or_add_tcPr(), qn(f"a:{side}"), w="0").append(etree.Element(qn("a:noFill")))
            if r == 0:
                border(cell, "lnT", 1.25)
            if r == rows - 1:
                border(cell, "lnB", 1.25)
            elif r == 0 and e["header"]:
                border(cell, "lnB", 0.6)
            cell.fill.background()
    for tc in table._tbl.iter(qn("a:tcPr")):  # schema order: lines before the fill
        fills = [child for child in tc if child.tag == qn("a:noFill")]
        for child in fills:
            tc.remove(child)
            tc.append(child)


def build(spec, out):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(spec["page"]["w"]), Inches(spec["page"]["h"])
    blank = prs.slide_layouts[6]
    font, ink = spec["font"], spec["colors"]["ink"]
    for entry in spec["slides"]:
        slide = prs.slides.add_slide(blank)
        for e in entry["elements"]:
            if e["type"] == "text":
                add_text(slide, e, font)
            elif e["type"] == "table":
                add_table(slide, e, font, ink)
            elif e["type"] == "image":
                slide.shapes.add_picture(str(HERE / e["path"]), Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
            elif e["type"] == "rect":
                shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
                shape.fill.solid()
                shape.fill.fore_color.rgb = RGBColor.from_string(e["fill"])
                shape.line.fill.background()
                shape.shadow.inherit = False
            else:
                raise SystemExit(f"unknown element type {e['type']}")
        if entry.get("notes"):
            slide.notes_slide.notes_text_frame.text = entry["notes"]
    prs.save(out)


def main():
    spec = json.loads((HERE / "deck-spec.json").read_text())
    errors = check(spec)
    if errors:
        print("\n".join("FAIL " + e for e in errors))
        return 1
    if len(sys.argv) == 3 and sys.argv[1] == "--single-slides":
        # One deck per slide, without notes, for rendering with macOS Quick Look (see README).
        folder = Path(sys.argv[2])
        folder.mkdir(parents=True, exist_ok=True)
        for number, entry in enumerate(spec["slides"], 1):
            entry = {k: v for k, v in entry.items() if k != "notes"}
            build(dict(spec, slides=[entry]), folder / f"slide-{number:02d}.pptx")
        print(f"wrote {len(spec['slides'])} single-slide decks to {folder}")
        return 0
    build(spec, HERE / "talk.pptx")
    slides = spec["slides"]
    print(f"layout OK; wrote talk.pptx: {len(slides)} slides, {sum('notes' in s for s in slides)} with speaker notes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
