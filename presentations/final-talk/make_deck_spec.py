#!/usr/bin/env python3
"""Write deck-spec.json: the 10 slides as text, tables and chart images on a 10 x 5.625 in page.

Numbers come from data/numbers.tex (written by make_data.py, verified by check_numbers.py),
speaker notes from the "Script." paragraphs of script.html, image sizes from charts/png.
make_pptx.py turns the spec into talk.pptx.
"""
import html
import json
import re
from pathlib import Path

from PIL import Image

from deck_text import height

HERE = Path(__file__).resolve().parent
PAGE_W, PAGE_H, LEFT, WIDTH = 10.0, 5.625, 0.4, 9.2
INK, GRAY, ODE, LINEAR, ACCENT, SOFT = "1E2329", "363E47", "2D6492", "007E78", "B55B21", "E9ECEF"
TITLE, BODY, TABLE, NOTE = 26, 14, 12, 11
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def numbers():
    found = re.findall(r"\\csname talknum@([^\\]+)\\endcsname\{(.*)\}\n", (HERE / "data/numbers.tex").read_text())
    out = {}
    for key, value in found:
        value = re.sub(r"\\times10\^\{(-?\d+)\}", lambda m: " × 10" + m.group(1).translate(SUPERSCRIPT), value)
        out[key] = value.replace("-", "−") if re.fullmatch(r"[+-]\d+\.\d+", value) else value
    return out


def notes():
    paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", (HERE / "script.html").read_text(), flags=re.S)
    plain = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in paragraphs]
    scripts = [re.sub(r"\s+", " ", p[len("Script."):]).strip() for p in plain if p.startswith("Script.")]
    assert len(scripts) == 8, len(scripts)
    return scripts


def para(*runs):
    """A paragraph: plain strings, or (text, style) with style among 'b', a color, 'b' + color."""
    out = []
    for run in runs:
        text, style = (run, "") if isinstance(run, str) else run
        item = {"text": text}
        if style.startswith("b"):
            item["bold"], style = True, style[1:]
        if style:
            item["color"] = style
        out.append(item)
    return out


def text(x, y, w, paragraphs, size=BODY, bold=False, color=INK, align="left", bullets=False,
         space_after=0, fill=None, pad=0.0, h=None):
    paragraphs = [p if isinstance(p, list) else para(p) for p in paragraphs]
    indent = 0.25 if bullets else 0.0
    measured = [[(r["text"], r.get("bold", bold)) for r in p] for p in paragraphs]
    need = height(measured, size, w - 2 * pad - indent, space_after) + 2 * pad
    element = {"type": "text", "x": round(x, 3), "y": round(y, 3), "w": w, "h": round(h if h else need + 0.04, 3),
               "text": "\n".join("".join(r["text"] for r in p) for p in paragraphs),
               "size": size, "bold": bold, "color": color, "align": align, "bullets": bullets,
               "runs": paragraphs, "space_after": space_after}
    if fill:
        element.update(fill=fill, pad=pad)
    return element


def table(x, y, col_widths, rows, col_align, size=TABLE, header=True, styles=None):
    pad = 0.06
    heights = []
    for r, row in enumerate(rows):
        lines = [height([[(cell, header and r == 0)]], size, w - 2 * pad) for cell, w in zip(row, col_widths)]
        heights.append(round(max(lines) + 0.11, 3))
    return {"type": "table", "x": round(x, 3), "y": round(y, 3), "w": round(sum(col_widths), 3), "h": round(sum(heights), 3),
            "rows": rows, "header": header, "col_widths": col_widths, "col_align": col_align,
            "size": size, "row_heights": heights, "styles": styles or {}}


def image(name, x, y, scale=1.0, folder="charts/png"):
    path = f"{folder}/{name}.png"
    px = Image.open(HERE / path).size
    w, h = (px[0] / 300 * scale, px[1] / 300 * scale) if folder == "charts/png" else scale
    return {"type": "image", "x": round(x, 3), "y": round(y, 3), "w": round(w, 3), "h": round(h, 3), "path": path}


def bottom(element):
    return element["y"] + element["h"]


def head(title):
    """Title, accent rule, and the y where the content starts."""
    t = text(LEFT, 0.28, WIDTH, [title], size=TITLE, bold=True)
    rule = {"type": "rect", "x": LEFT, "y": round(bottom(t) + 0.05, 3), "w": 0.75, "h": 0.035, "fill": LINEAR}
    return [t, rule], round(bottom(rule) + 0.17, 3)


def build():
    n, script = numbers(), notes()
    slides = []

    def slide(sid, title, elements, note=None):
        entry = {"id": sid, "title": title, "elements": elements}
        if note:
            entry["notes"] = note
        slides.append(entry)

    # 0 title
    slide("title", "What does a hidden ODE add to an FFN?", [
        text(LEFT, 1.25, WIDTH, ["What does a hidden ODE", "add to an FFN?"], size=40, bold=True),
        {"type": "rect", "x": LEFT, "y": 2.78, "w": 1.0, "h": 0.045, "fill": LINEAR},
        text(LEFT, 3.05, WIDTH, ["ODE-FFN final presentation"], size=20),
        text(LEFT, 4.05, WIDTH, ["Zhizhe Zhang"], size=16),
        text(LEFT, 4.37, WIDTH, ["NYU Shanghai  ·  December 2026"], size=16, color=GRAY),
    ], script[0])

    # 1 idea and test
    title = "We test ODE solver steps as the FFN against SwiGLU"
    els, top = head(title)
    diagram = image("block-diagram", 0.56, top)
    y = bottom(diagram) + 0.25
    els += [diagram,
            text(LEFT, y, 4.9, [
                para(("Setup. ", "b"), f"JiT-B/{n['patch']} flow matching, CelebA {n['image']}. "
                     f"FID{n['fidcount']} every {n['interval']} epochs, seed {n['seed']}."),
                para(("Decision rule. ", "b"), f"A difference needs |gap| ≥ {n['margin']} at epoch {n['final']} "
                     f"with the same sign at {n['ep120']} and {n['ep140']}. Otherwise: a tie.")], space_after=8),
            text(5.75, y, 3.85, [
                para(("Q1  ", "b" + ACCENT), "Does it improve image quality?"),
                para(("Q2  ", "b" + ACCENT), "What does the ODE contribute?"),
                para(("Q3  ", "b" + ACCENT), "Is the trained map an ODE flow?")], size=15, space_after=8)]
    slide("idea", title, els, script[1])

    # 2 Q1
    title = "Q1: No ODE block beats native SwiGLU"
    els, top = head(title)
    chart = image("rank", LEFT, top)
    els += [chart,
            text(7.4, 2.55, 2.2, [
                para("Best ODE: K1-4x ", (n["k14x"], "b")),
                para("native ", (n["native"], "b")),
                para(("A tie.", "b" + ACCENT))], size=16, space_after=5, fill=SOFT, pad=0.14)]
    slide("q1", title, els, script[2])

    # 3 Q2a
    title = "Q2a: The ODE's nonlinearity adds nothing"
    els, top = head(title)
    chart = image("dumbbell", 0.45, top - 0.05, 0.95)
    els += [chart,
            text(LEFT, bottom(chart) + 0.06, WIDTH, [
                f"Removing the nonlinearity changes FID by less than {n['margin']} in all three pairs.",
                "The ungated twin T trails native: the gate is the likely cause (T also differs in width)."],
                align="center")]
    slide("q2a", title, els, script[3])

    # 4 Q2b
    title = "Q2b: The linear factors help training, like a larger step"
    els, top = head(title)
    equation = image("merge-equation", 0.5, top - 0.05, 0.9)
    plot = image("rate", LEFT, bottom(equation) + 0.1, 0.87)
    numbers_table = table(4.35, bottom(equation) + 0.22, [3.75, 1.5], [
        ["Parameters per block, before merging", n["params-original"]],
        ["    after merging", n["params-merged"]],
        ["Largest velocity change from merging", n["max-velocity"]],
        ["Measured step multiplier", n["multiplier"]],
        ["Gradient gain κ, measured", n["kappa-measured"]],
        ["    with random gradients", n["kappa-random"]]], ["left", "right"], header=False)
    els += [equation,
            text(4.55, equation["y"] + 0.17, 5.0, ["the factors merge exactly into a plain MLP"]),
            plot, numbers_table,
            text(4.35, bottom(numbers_table) + 0.1, 5.25, ["N1 and N1i-4x differ in initialization."],
                 size=NOTE, color=GRAY),
            text(LEFT, bottom(plot) + 0.06, WIDTH, [
                para("Same function class, better training: ",
                     ("consistent with a larger effective step, not yet proven.", "b" + ACCENT))])]
    slide("q2b", title, els, script[4])

    # 5 Q3
    title = "Q3: One-step ODE blocks often are not ODE flows"
    els, top = head(title)
    names = [("fold-sketch", "A fold: two inputs, one output"), ("fold-counts", "Folds in the image models"),
             ("solver", "Refining the solver at fixed weights")]
    scale = 0.87
    widths = [Image.open(HERE / f"charts/png/{name}.png").size[0] / 300 * scale for name, _ in names]
    gap = (WIDTH - sum(widths)) / 2
    x, low = LEFT, 0
    for (name, caption), w in zip(names, widths):
        chart = image(name, x, top, scale)
        els.append(chart)
        low = max(low, bottom(chart))
        x += w + gap
    x, captions = LEFT, []
    for (name, caption), w in zip(names, widths):
        captions.append(text(x, low + 0.05, w, [caption], size=TABLE, align="center"))
        x += w + gap
    els += captions
    els.append(text(LEFT, max(map(bottom, captions)) + 0.1, WIDTH, [
        para("Good FID does not need an ODE flow. ", ("Four-step midpoint passes both tests.", "b" + ACCENT))]))
    slide("q3", title, els, script[5])

    # 6 synthetic checks
    title = "Synthetic checks support neither symmetry nor an ODE lead"
    els, top = head(title)
    tests = table(LEFT, top - 0.05, [3.05, 2.85, 1.95, 1.35], [
        ["Test (Ring8)", "If sharing gives equivariance", "Observed", "Verdict"],
        ["Equivariance error in training", f"shared lower at ≥ {n['threshold']} of {n['checkpoints']} checks",
         f"{n['lower']} of {n['checkpoints']}", "not met"],
        [f"C{n['modes']} projection", "projection erases the shared lead",
         f"lead {n['lead-original']} → {n['lead-projected']}", f"met at {n['sharing-end']}"],
        ["Broken symmetry (Ring8, W25, W50)", "lead shrinks steadily",
         f"{n['lead-original']}, {n['lead-w25']}, {n['lead-w50']}", "not met"]],
        ["left", "left", "left", "left"],
        styles={"1,3": {"bold": True, "color": ACCENT}, "3,3": {"bold": True, "color": ACCENT}})
    chart = image("ratios", LEFT, bottom(tests) + 0.15, 0.87)
    els += [tests, chart,
            text(6.05, chart["y"] + 0.1, 3.55, [
                para("Sharing: ", ("not supported.", "b" + ACCENT)),
                f"Tuned rates: below {n['ratio-low']} is an ODE lead, above {n['ratio-high']} an ordinary lead.",
                "Ring8 depends on the selection; Product16 favors ordinary models."], space_after=7)]
    slide("synthetic", title, els, script[6])

    # 7 conclusion
    title = "The ODE adds no quality; its linear factors help training"
    els, top = head(title)
    answers = text(LEFT, top + 0.15, WIDTH, [
        para(("Q1  ", "b" + ACCENT), ("No.", "b"), " No ODE block beats native SwiGLU; the best one ties."),
        para(("Q2  ", "b" + ACCENT), "The nonlinearity adds ", ("nothing", "b"), ". The linear factors ",
             ("help training", "b"), "."),
        para(("Q3  ", "b" + ACCENT), "One-step maps are often ", ("provably not flows", "b"), ", with good FID.")],
        size=18, space_after=10)
    rule = {"type": "rect", "x": LEFT, "y": round(bottom(answers) + 0.3, 3), "w": 0.75, "h": 0.035, "fill": LINEAR}
    heading = text(LEFT, bottom(rule) + 0.1, WIDTH, ["Next test: is the gain only step size?"], size=18, bold=True)
    els += [answers, rule, heading,
            text(LEFT, bottom(heading) + 0.1, WIDTH, [
                para(("H1  ", "b" + ODE), f"A plain MLP at about {n['target']}× the FFN rate should tie R1-4x."),
                para(("H2  ", "b" + ODE), f"Native SwiGLU at {n['scale']}× the rate should not gain.")],
                size=16, space_after=6)]
    slide("conclusion", title, els, script[7])

    # backup A
    title = "Backup A: Limitations and deviations"
    els, top = head(title)
    els.append(text(LEFT, top + 0.2, WIDTH, [
        "One seed per run.",
        f"G2, T, K1-4x and R1-4x continued after stopped epoch-{n['screen']} checks. "
        "Each change was recorded before the later scores were read.",
        f"{n['stopped']} runs stopped at epoch {n['screen']} have no final score.",
        f"Native SwiGLU reached epoch {n['final']} only at the base rate."], size=18, bullets=True, space_after=12))
    slide("backup-a", title, els)

    # backup B
    title = "Backup B: Matched-noise CelebA samples look alike"
    els, top = head(title)
    y = top - 0.05
    for name in ["native", "K1-4x", "R1-4x", "N1"]:
        els += [text(LEFT, y + 0.32, 1.0, [name], align="right"),
                image(name, 1.6, y, (7.2, 0.9), folder="figures")]
        y += 0.93
    els.append(text(LEFT, y + 0.02, WIDTH, [
        f"Epoch {n['final']}, EMA weights, {n['heun']} Heun steps, {n['faces']} samples per model; "
        "each column starts from the same noise."], size=NOTE, color=GRAY, align="center"))
    slide("backup-b", title, els)

    return {"page": {"w": PAGE_W, "h": PAGE_H, "unit": "in"}, "font": "Arial",
            "colors": {"ink": INK, "gray": GRAY, "ode": ODE, "linear": LINEAR, "accent": ACCENT, "soft": SOFT},
            "slides": slides}


if __name__ == "__main__":
    spec = build()
    (HERE / "deck-spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote deck-spec.json: {len(spec['slides'])} slides, "
          f"{sum(len(s['elements']) for s in spec['slides'])} elements, "
          f"{sum('notes' in s for s in spec['slides'])} with notes")
