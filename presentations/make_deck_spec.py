#!/usr/bin/env python3
"""Write deck-spec.json: the 10 slides as text, tables and chart images on a 10 x 5.625 in page.

Numbers come from data/numbers.tex (written by make_data.py, verified by check_numbers.py),
speaker notes from NOTES below, image sizes from charts/png.
make_pptx.js turns the spec into talk.pptx; check_layout.py checks it.
"""
import json
import re
from pathlib import Path

from PIL import Image

from deck_text import height

HERE = Path(__file__).resolve().parent
PAGE_W, PAGE_H, LEFT, WIDTH = 10.0, 5.625, 0.5, 9.0
RIGHT = LEFT + WIDTH
INK, GRAY, ODE, LINEAR, ACCENT, SOFT, WHITE = "1E2329", "363E47", "2D6492", "007E78", "B55B21", "EEF3F7", "FFFFFF"
TITLE, BODY, TABLE, NOTE = 28, 14, 11, 11
TOP, TAKEAWAY_Y, TAKEAWAY_H = 1.5, 4.62, 0.5   # evidence starts at TOP; takeaway box at the bottom
CHART = 0.7                                     # scale of every Part 1 chart (same fonts on every slide)
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def numbers():
    found = re.findall(r"\\csname talknum@([^\\]+)\\endcsname\{(.*)\}\n", (HERE / "data/numbers.tex").read_text())
    out = {}
    for key, value in found:
        value = re.sub(r"\\times10\^\{(-?\d+)\}", lambda m: " × 10" + m.group(1).translate(SUPERSCRIPT), value)
        out[key] = value.replace("-", "−") if re.fullmatch(r"[+-]\d+\.\d+", value) else value
    return out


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
         space_after=0, fill=None, pad=0.0, h=None, font="body", valign="top", **extra):
    paragraphs = [p if isinstance(p, list) else para(p) for p in paragraphs]
    indent = 0.25 if bullets else 0.0
    measured = [[(r["text"], r.get("bold", bold)) for r in p] for p in paragraphs]
    need = height(measured, size, w - 2 * pad - indent, space_after, font) + 2 * pad
    element = {"type": "text", "x": round(x, 3), "y": round(y, 3), "w": round(w, 3), "h": round(h if h else need + 0.04, 3),
               "text": "\n".join("".join(r["text"] for r in p) for p in paragraphs),
               "size": size, "bold": bold, "color": color, "align": align, "bullets": bullets,
               "runs": paragraphs, "space_after": space_after, "font": font, "valign": valign}
    if fill:  # a rounded box holding the text
        element.update(type="round_rect", fill=fill, pad=pad)
    element.update(extra)
    return element


def table(x, y, col_widths, rows, col_align, size=TABLE, header=True, styles=None):
    pad = 0.07
    heights = []
    for r, row in enumerate(rows):
        lines = [height([[(cell, header and r == 0)]], size, w - 2 * pad) for cell, w in zip(row, col_widths)]
        heights.append(round(max(lines) + 0.09, 3))
    return {"type": "table", "x": round(x, 3), "y": round(y, 3), "w": round(sum(col_widths), 3), "h": round(sum(heights), 3),
            "rows": rows, "header": header, "col_widths": col_widths, "col_align": col_align,
            "size": size, "row_heights": heights, "styles": styles or {}}


def image(name, x, y, scale=CHART, folder="charts/png"):
    path = f"{folder}/{name}.png"
    px = Image.open(HERE / path).size
    w, h = (px[0] / 300 * scale, px[1] / 300 * scale) if folder == "charts/png" else scale
    return {"type": "image", "x": round(x, 3), "y": round(y, 3), "w": round(w, 3), "h": round(h, 3), "path": path}


NOTES = {
    "title": "Our project asked one question: what does a hidden ODE add to a transformer's feedforward network? I will take the ODE block apart along four design choices, follow the one lead it gave us into synthetic data, and end with the part that turned out to be useful: a way to train a plain MLP that matches SwiGLU with fewer parameters at inference. Every number comes from our four reports.",
    "idea": "The block starts from a linear ODE whose matrix is a learned P times a diagonal response, frozen at the input. Its solution is a matrix exponential, and the block computes the first K terms of that series. K equals one is a single Euler step; K equals eight is close to the closed form. A second variant re-evaluates the nonlinearity along the path and uses midpoint steps. That gives four design axes: the order of accuracy, the nonlinearity, constraints on the operator, and sharing the operator across steps.",
    "fair": "To keep the test fair, every model uses the authors' official JiT-B/16 recipe unchanged: AdamW, batch [[batch]], EMA, and the [[heun]]-step Heun sampler, on CelebA at [[image]] pixels for [[final]] epochs with seed zero. We measure FID on 50,000 images every [[interval]] epochs with identical evaluation, and the blocks are parameter-matched at about 130 million. A difference counts only if it reaches one FID at epoch [[final]] with the same sign at [[ep120]] and [[ep140]]. The best ODE block, at [[k14x]], ties native SwiGLU at [[native]].",
    "axes12": "First the order and the nonlinearity. On CelebA, eight Taylor terms instead of one change FID by less than our margin. Removing the nonlinearity changes it by less than one FID in all three pairs. The synthetic tasks from Report 3 agree: a fourth-order solver lowers the hidden error [[hidden-ratio]] times but leaves sample quality unchanged, learned Taylor coefficients equal fixed ones, and a matched tanh response equals ISRU. So accuracy and the nonlinear response add nothing. And without the nonlinearity the block is a product of matrices, which merges exactly into an MLP.",
    "axes34": "Next, constraints on the operator and sharing. On CelebA, constraints that free parameters for width help: the diagonal and low-rank operators are wider and score better than the dense one, and a SwiGLU narrowed to the dense block's width drops to the ODE level. So width matters, not the ODE structure. Removing the diagonal of P, which makes the flow volume preserving, costs nothing. On the synthetic tasks, sharing one operator across stages beats independent stages on both tasks and in all eight sample banks. That is our one lead: why does sharing help on symmetric data?",
    "ring8": "Ring8 has an eightfold rotational symmetry. We split the field error into a part that respects the symmetry and a part that breaks it. Late in training the symmetric part keeps falling while the symmetry-breaking part grows. If we average the trained field over the eight rotations, sample quality improves sharply, from [[c8-before]] to [[c8-after]], and mode frequencies become almost exact. This happens for every model, ODE or ordinary. So on this task the generation error is mostly symmetry breaking.",
    "sharing": "So does sharing help because it biases the block toward equivariance? This was the question on Report 3, and we ran the three suggested tests. Sharing had lower rotation error on average, but at only [[lower]] of [[checkpoints]] checkpoints, short of the [[threshold]] we required. Projection erased the shared model's lead, but it improved every model. And breaking the symmetry of the data did not steadily shrink the lead. Under our registered rules the equivariance explanation is not supported.",
    "learned": "Is the trained block still an ODE solver? An ODE flow never maps two inputs to the same output. The one-step Euler block starts to fold during training: [[fold-final]] of its [[flows]] hidden maps by the end, and [[fold-fast]] of [[flows]] at four times the learning rate. When we solve the hidden ODE more accurately at inference, the one-step model gets worse, from [[euler-native]] to [[euler-fine]], while the four-step midpoint model stays within ten percent. The optimizer changes the geometry too: Muon raises the stable rank of updates and the condition number. ODE behaviour is learned, not built in.",
    "factors": "What remains is the linear part. Writing a weight as I plus P times W changes gradient flow: the update is multiplied by structured matrices on both sides, a preconditioner. We measured it. One sign step gains a factor of about 2.6, and random gradients give the same factor, so it comes from shape, not from learning. The measured effective step is about three times larger. The learning-rate study agrees: initialization does not explain the gain, a larger MLP rate closes much of the gap, and at equal nominal rate the factors still lead by [[gain-fast]].",
    "scheme": "This gives a simple scheme. Train the block with linear factors around SiLU, then merge the factors into the input and output matrices and deploy a plain MLP. The comparison with SwiGLU is fair: same recipe, epochs, seed and evaluation, and the same number of training parameters per block. After merging, the model has [[params-ours]] million parameters instead of [[params-common]], the FFN needs about sixty percent fewer multiply-accumulates per token, and FID is [[r14x]] against [[native]], so it matches SwiGLU.",
    "conclusion": "To conclude. On images, the ODE's accuracy, nonlinearity and sharing add nothing measurable. On symmetric data, symmetry breaking dominates the error, and sharing does not fix it. The useful ingredient is a mergeable reparameterization that enlarges the effective training step and yields a plain MLP that matches SwiGLU with about a quarter fewer inference parameters. The next test is a plain MLP at about twelve times the FFN learning rate, which tells us whether step size is the whole story. Thank you.",
}
FFN_TEXT = {"native": "Native SwiGLU", "G2": "SwiGLU gate, two Euler steps", "W3": "Diagonal ISRU operators",
            "T": "W3 without the nonlinearity", "N1i-4x": "Plain MLP from R1's function, 4× rate",
            "W2": "Low-rank ISRU operators", "R1": "Dense linear factors", "M4": "Dense ISRU, four midpoint steps",
            "K1": "Dense ISRU, one Euler step", "R4": "SwiGLU narrowed to K1's width", "K8": "Eighth-order Taylor",
            "W1": "One shared dense ISRU operator", "N1": "Plain MLP", "K1-4x": "K1, 4× FFN rate",
            "R1-4x": "R1, 4× FFN rate"}


NOTES.update({
    "motivation": "Why put an ODE inside a feedforward network? Flow matching already generates images by solving an ODE, and a residual block, y plus f of y, is one Euler step of an ODE. So we made the FFN's hidden map an ODE flow, hoping to borrow solver theory: accuracy, structure and weight sharing. The block solves y prime equals P times q of y, truncated after K Taylor terms or a few midpoint steps. That gives four design axes: order, nonlinearity, operator constraints and sharing. The question is which ingredient actually improves generation.",
    "test": "Part one takes the block apart. Each axis changes one marked part of the block: the solver order, the nonlinearity q, the structure of P, and sharing P. For each axis we run one controlled ablation and hold everything else fixed. On images we use the authors' official JiT-B/16 recipe on CelebA for [[final]] epochs, with parameter-matched blocks and FID on 50,000 images. A gap counts only if it reaches [[margin]] at epoch [[final]] with the same sign at [[ep120]] and [[ep140]]. The synthetic tasks, Ring8 and Product16, give exact references.",
    "axis1": "Axis one: does a more accurate solve help? On CelebA, eight Taylor terms instead of one, or four midpoint steps, change FID by less than our margin: both are ties. On the synthetic tasks, two RK4 steps cut the hidden error [[hidden-ratio]] times against four midpoint steps at the same operator count, yet SW2 is unchanged, and learned Taylor coefficients equal fixed ones. Solving the ODE more accurately changes nothing.",
    "axis2": "Axis two: the nonlinearity q. We replace ISRU by the identity in three pairs on CelebA. All three gaps are below one FID, so all are ties. On the synthetic tasks a tanh matched in slope and saturation equals ISRU. Without q the block is a product of matrices, and that product merges exactly into an MLP. This is the lead for Part three.",
    "axis3": "Axis three: the structure of P at matched parameters. A cheaper operator buys width: the low-rank block at width 2048 and the diagonal block at width 3071 both beat the dense block, and both gaps are real. A SwiGLU narrowed to the dense block's width ties it. So width explains most of the gap, not ODE structure. Removing the diagonal of P, which makes the flow volume-preserving, does not hurt at inference.",
    "axis4": "Axis four: sharing. On the synthetic tasks, one shared stage matrix beats independent stages on Ring8 and Product16, with the same computation and initialization, and it wins all eight sample banks on both tasks. On CelebA, one P shared by both maps is worse than two, by [[gap-w1]], a real gap. Sharing helps only on the synthetic tasks.",
    "bridge": "So the four axes leave us with this: accuracy gives no gain, the nonlinearity can be removed, structure only matters through width, and sharing helps only on synthetic data. Two leads remain. Without q, the block is linear factors that still train better than a plain MLP; that is Part three. And sharing helps on Ring8, whose target is rotation-symmetric; is the benefit symmetry? We test that next, on Ring8, where we know the answer.",
})
NOTES["idea"] = NOTES["motivation"]
P1 = "PART 1 · TAKING THE BLOCK APART"
P2 = "PART 2 · SHARING AND SYMMETRY"
P3 = "PART 3 · THE USEFUL PART"


def bottom(element):
    return element["y"] + element["h"]


def head(label, title, lead):
    """Section label, title (the message) and lead line (the question) of a content slide."""
    return [text(LEFT, 0.3, WIDTH, [label], size=11, bold=True, color=LINEAR, role="label", char_spacing=1.5),
            text(LEFT, 0.56, WIDTH, [title], size=TITLE, bold=True, font="heading", role="title"),
            text(LEFT, 1.1, WIDTH, [lead if isinstance(lead, list) else para(lead)], size=BODY, color=GRAY, role="lead")]


def takeaway(*runs):
    return text(LEFT, TAKEAWAY_Y, WIDTH, [para(*runs)], size=15, fill=SOFT, pad=0.1, h=TAKEAWAY_H, valign="middle",
                role="takeaway")


def caption(x, y, w, words, align="left"):
    return text(x, y, w, [words], size=11, bold=True, color=GRAY, align=align)


def fit(name, x, y, w=None, h=None, folder="charts/png"):
    """An image scaled to fit a w x h box (keeping its aspect), placed at its top-left corner."""
    px = Image.open(HERE / f"{folder}/{name}.png").size
    nat_w, nat_h = (px[0] / 300, px[1] / 300) if folder == "charts/png" else (px[0] / 100, px[1] / 100)
    k = min(w / nat_w if w else 1e9, h / nat_h if h else 1e9)
    return {"type": "image", "x": round(x, 3), "y": round(y, 3), "w": round(nat_w * k, 3), "h": round(nat_h * k, 3),
            "path": f"{folder}/{name}.png"}


def build():
    n = numbers()
    slides = []

    def slide(sid, title, elements, section, layout="content"):
        entry = {"id": sid, "title": title, "section": section, "layout": layout, "elements": elements}
        if sid in NOTES:  # double-bracket tokens are verified numbers from data/numbers.tex
            entry["notes"] = re.sub(r"\[\[([^\]]+)\]\]", lambda m: n[m.group(1)], NOTES[sid])
        slides.append(entry)

    # 1 title (dark)
    slide("title", "What Does a Hidden ODE Add to an FFN?", [
        text(LEFT, 1.35, WIDTH, ["What Does a Hidden ODE", "Add to an FFN?"], size=40, bold=True, color=WHITE,
             font="heading", role="title"),
        text(LEFT, 2.95, WIDTH, ["ODE-FFN · Independent Study"], size=20, color="CADCFC"),
        text(LEFT, 3.95, WIDTH, ["Zhizhe Zhang"], size=16, color=WHITE),
        text(LEFT, 4.3, WIDTH, ["NYU Shanghai  ·  December 2026"], size=16, color="CADCFC")], "Introduction", "dark")

    # 2 motivation
    els = head("INTRODUCTION", "Motivation", "Can ODE solver theory make the feedforward network better?")
    col_w = 4.1
    els.append(text(LEFT, TOP, col_w, ["Why an ODE inside the FFN?"], size=15, bold=True, color=ODE))
    y = TOP + 0.45
    reasons = [para("Flow matching generates images by ", ("solving an ODE", "b"), "."),
               para("A residual block ", ("y + f(y)", "b"), " is one Euler step of an ODE."),
               para(("Idea: ", "b" + ACCENT), "make the FFN's hidden map an ODE flow and borrow solver theory: "
                    "accuracy, structure, weight sharing.")]
    for i, reason in enumerate(reasons, 1):
        els.append(text(LEFT, y, 0.36, [str(i)], size=14, bold=True, color=WHITE, fill=ODE, pad=0.0, h=0.36,
                        align="center", valign="middle"))
        body = text(LEFT + 0.5, y + 0.03, col_w - 0.5, [reason], size=14)
        els.append(body)
        y = max(bottom(body), y + 0.36) + 0.22
    x = LEFT + col_w + 0.4
    w = RIGHT - x
    els.append(text(x, TOP, w, ["Design: a truncated ODE solution"], size=15, bold=True, color=ODE))
    eq = fit("ode-equations", x, TOP + 0.42, w=w)
    diagram = fit("block-diagram", x, bottom(eq) + 0.1, w=w)
    els += [eq, diagram]
    chip_w = (w - 3 * 0.12) / 4
    for i, axis in enumerate(["order / accuracy", "nonlinearity", "operator constraints", "sharing"]):
        els.append(text(x + i * (chip_w + 0.12), bottom(diagram) + 0.15, chip_w, [para((f"{i + 1} ", "b" + ACCENT), axis)],
                        size=11, fill=SOFT, pad=0.06, h=0.5, align="center", valign="middle"))
    els.append(takeaway(("Question: ", "b"), ("which ODE ingredient actually improves generation?", "b" + ACCENT)))
    slide("motivation", "Motivation", els, "Introduction")

    # 3 how we test
    els = head(P1, "How we test the ODE-FFN",
               "Four design axes, each a controlled ablation: what changes, and what stays fixed?")
    diagram = fit("block-axes", LEFT, TOP - 0.05, h=1.8)
    x = bottom(diagram) * 0 + diagram["x"] + diagram["w"] + 0.25
    rows = [["", "Question", "Ablation (what we change)", "Held fixed"],
            ["1", "Does a more accurate solve help?", "K1 vs K8 vs M4 (4 midpoint steps); RK4 vs midpoint",
             "shell, width, init, data"],
            ["2", "Does the ODE nonlinearity matter?", "ISRU vs identity; ISRU vs matched tanh",
             "everything else"],
            ["3", "Which structure of P pays off?", "dense vs low-rank vs diagonal P at the widest width; drop diag(P)",
             "total parameters"],
            ["4", "Does sharing an operator help?", "shared vs independent stage matrices; one P for both maps",
             "compute, init, data"]]
    cols = [0.25, 1.75, RIGHT - x - 0.25 - 1.75 - 1.3, 1.3]
    grid = table(x, TOP - 0.02, [round(c, 3) for c in cols], rows, ["center", "left", "left", "left"],
                 styles={f"{r},0": {"bold": True, "color": ACCENT} for r in range(1, 5)})
    els += [diagram, grid]
    strip_y = max(bottom(diagram), bottom(grid)) + 0.1
    img_w = 5.6
    els.append(text(LEFT, strip_y, img_w, [para(
        ("Image test. ", "b" + ODE), f"The authors' official JiT-B/{n['patch']} recipe from their code (AdamW, batch {n['batch']}, "
        f"EMA {n['ema']}, {n['heun']}-step Heun); CelebA {n['image']}, {n['final']} epochs, seed {n['seed']}; "
        f"matched blocks (about {n['params-common']}M); FID-50K. Real gap: ≥ {n['margin']} at {n['final']}, "
        f"same sign at {n['ep120']} and {n['ep140']}; else a tie.")],
        size=11, fill=SOFT, pad=0.08))
    els.append(text(LEFT + img_w + 0.2, strip_y, WIDTH - img_w - 0.2, [para(
        ("Synthetic test. ", "b" + ODE), f"Ring8 (2D ring of eight Gaussians), Product16; {n['sharing-end']} updates; "
        "sliced Wasserstein distance SW2 (lower is better).")], size=11, fill=SOFT, pad=0.08))
    els.append(takeaway("Each axis is one controlled ablation: ", ("change one ingredient, keep the rest.", "b" + ACCENT)))
    slide("test", "How we test the ODE-FFN", els, "Part 1")

    # 4-7 one slide per axis, identical template
    CARD_W = 2.5
    def axis_slide(sid, number, title, lead, setup, celeba, second, second_caption, take):
        els = head(P1, title, lead)
        lines = []
        for label, body in setup:
            lines += [para((label + ": ", "b" + LINEAR), body)]
        card = text(LEFT, TOP, CARD_W, lines, size=12, fill=SOFT, pad=0.14, space_after=8, h=TAKEAWAY_Y - 0.2 - TOP)
        badge = text(LEFT + CARD_W - 0.5, TAKEAWAY_Y - 0.2 - 0.5, 0.36, [str(number)], size=14, bold=True, color=WHITE, fill=ACCENT,
                     h=0.36, align="center", valign="middle")
        x_a = LEFT + CARD_W + 0.3
        chart_a = image(celeba, x_a, TOP + 0.3)
        chart_b = image(second, 0, TOP + 0.3)
        chart_b["x"] = round(RIGHT - chart_b["w"], 3)
        els += [card, badge,
                caption(x_a, TOP, chart_a["w"], "CelebA · FID-50K at epoch %s" % n["final"]),
                caption(chart_b["x"], TOP, chart_b["w"], second_caption),
                chart_a, chart_b, takeaway(*take)]
        slide(sid, title, els, "Part 1")

    axis_slide("axis1", 1, "Axis 1: order and accuracy", "Does a more accurate ODE solve give a better generator?",
               [("Question", "Does a more accurate solve help?"),
                ("We vary", "K1 vs K8 (order 8) vs M4 (4 midpoint steps); synthetic: midpoint ×4 vs RK4 ×2, "
                            "fixed vs learned Taylor coefficients"),
                ("Held fixed", "shell, width, init"),
                ("Data", f"CelebA {n['image']}; Ring8, Product16. RK4 cuts hidden error {n['hidden-ratio']}×")],
               "axis1-celeba", "axis1-syn", "Synthetic · SW2",
               [("Solving the ODE more accurately ", ""), ("changes nothing.", "b" + ACCENT)])
    axis_slide("axis2", 2, "Axis 2: the nonlinearity q", "Does the block need its nonlinear response q?",
               [("Question", "Does the ODE nonlinearity matter?"),
                ("We vary", "ISRU vs identity in three CelebA pairs; synthetic: ISRU vs tanh matched in slope and saturation"),
                ("Held fixed", "width, steps, initialization, data"),
                ("Data", f"CelebA {n['image']}; Ring8 and Product16")],
               "axis2-celeba", "axis2-syn", "Synthetic · SW2",
               [("Without q the block is a product of matrices ", ""), ("that merges exactly into an MLP.", "b" + ACCENT)])
    axis_slide("axis3", 3, "Axis 3: structure of the operator P", "Which operator structure pays off at matched parameters?",
               [("Question", "Which structure of P pays off?"),
                ("We vary", f"dense P (width 1200), low-rank P (rank {n['w2-rank']}, width 2048), diagonal P (width 3071); "
                            "SwiGLU at width 1200; diag(P) removed"),
                ("Held fixed", f"total parameters (about {n['params-common']}M), recipe"),
                ("Data", f"CelebA {n['image']}")],
               "axis3-celeba", "volume", "CelebA · ΔFID-10K, no diag(P)",
               [("A cheaper operator buys width, and ", ""), ("width explains most of the gap", "b" + ACCENT),
                ("; the volume constraint is free.", "")])
    axis_slide("axis4", 4, "Axis 4: sharing the operator", "Does one shared operator generalize better than independent ones?",
               [("Question", "Does sharing one operator help?"),
                ("We vary", "synthetic: one stage matrix for four midpoint stages vs four; CelebA: one P for both maps vs two"),
                ("Held fixed", "computation, initialization, data"),
                ("Data", f"Ring8, Product16 (shared wins 8 of 8 sample banks); CelebA {n['image']}")],
               "axis4-celeba", "axis4-syn", "Synthetic · SW2",
               [("Sharing helps ", ""), ("only on the synthetic tasks.", "b" + ACCENT)])

    # 8 bridge
    els = head(P1, "What the four axes leave us with", "Which ingredient is worth following, and where?")
    verdicts = [("Accuracy", "no gain"), ("Nonlinearity", "removable"), ("Structure", "only through width"),
                ("Sharing", "helps on synthetic data only")]
    y = TOP
    for i, (axis, verdict) in enumerate(verdicts, 1):
        els += [text(LEFT, y, 0.4, [str(i)], size=14, bold=True, color=WHITE, fill=ODE, h=0.4, align="center", valign="middle"),
                text(LEFT + 0.55, y + 0.05, 3.6, [para((axis + " — ", "b"), (verdict, "b" + (ACCENT if i == 4 else GRAY)))],
                     size=15)]
        y += 0.68
    x = LEFT + 4.45
    w = (RIGHT - x - 0.25) / 2
    for j, (name, body, where) in enumerate([
            ("Lead A", "Without q, the ODE block is linear factors that still train better than a plain MLP.", "→ Part 3"),
            ("Lead B", "Sharing helps on Ring8, whose target is rotation-symmetric: is the benefit symmetry?", "→ Part 2")]):
        els.append(text(x + j * (w + 0.25), TOP, w, [para((name, "b" + ODE)), para(body), para((where, "b" + ACCENT))],
                        size=14, fill=SOFT, pad=0.16, space_after=8, h=2.6))
    els.append(takeaway(("Next: ", "b"), ("study sharing and symmetry where we know the answer, on Ring8.", "b" + ACCENT)))
    slide("bridge", "What the four axes leave us with", els, "Part 1")

    # 9 ring8
    title = "On Ring8, the error is symmetry breaking"
    els = head(P2, title, "Where does the generation error on a symmetric target come from?")
    px = Image.open(HERE / "figures/ring8-samples.png").size
    h = 2.75
    samples = {"type": "image", "x": LEFT, "y": TOP, "w": round(h * px[0] / px[1], 3), "h": h, "path": "figures/ring8-samples.png"}
    a = fit("orbit", samples["x"] + samples["w"] + 0.25, TOP, h=h)
    b = fit("c8", a["x"] + a["w"] + 0.25, TOP, w=RIGHT - (a["x"] + a["w"] + 0.25), h=h)
    els += [samples, a, b, takeaway("Symmetry breaking grows late in training; ",
                                    (f"C{n['modes']} projection repairs every model.", "b" + ACCENT))]
    slide("ring8", title, els, "Part 2")

    # 10 sharing
    title = "Sharing does not create an equivariance bias"
    els = head(P2, title, "Does sharing help because it pulls the block toward equivariance?")
    tests = table(LEFT, TOP, [1.75, 2.0, 1.6], [
        ["Test (Ring8)", "If sharing gives equivariance", "Observed"],
        ["Rotation error in training", f"lower at ≥ {n['threshold']} of {n['checkpoints']} checks",
         f"{n['lower']} of {n['checkpoints']}: not met"],
        [f"C{n['modes']} projection", "projection erases the shared lead",
         f"{n['lead-original']} → {n['lead-projected']}: met at {n['sharing-end']}"],
        ["Broken symmetry (Ring8, W25, W50)", "lead shrinks steadily",
         f"{n['lead-original']}, {n['lead-w25']}, {n['lead-w50']}: not met"]],
        ["left", "left", "left"],
        styles={"1,2": {"bold": True, "color": ACCENT}, "3,2": {"bold": True, "color": ACCENT}})
    chart = fit("rotation", 0, TOP, w=RIGHT - bottom(tests) * 0 - (LEFT + 5.35 + 0.3), h=2.9)
    chart["x"] = round(RIGHT - chart["w"], 3)
    els += [tests, chart, takeaway("Shared is not consistently lower: ", ("the equivariance explanation is not supported.", "b" + ACCENT))]
    slide("sharing", title, els, "Part 2")

    # 11 learned
    title = "ODE behaviour is learned, not built in"
    els = head(P2, title, "Is the trained block still an ODE solver?")
    names = [("fold-counts", "Folds: not an ODE flow"), ("solver", "Refining the solver"), ("geometry", "Muon vs AdamW (Product16)")]
    imgs = [fit(nm, 0, TOP + 0.3, w=2.8, h=2.7) for nm, _ in names]
    gap = (WIDTH - sum(i["w"] for i in imgs)) / 2
    x = LEFT
    for (nm, cap), im in zip(names, imgs):
        im["x"] = round(x, 3)
        els += [caption(x, TOP, im["w"], cap, align="center"), im]
        x += im["w"] + gap
    els.append(takeaway(f"Refined, one-step Euler degrades ({n['euler-native']} → {n['euler-fine']}); ",
                        (f"four midpoint steps stay within {n['within']}%.", "b" + ACCENT)))
    slide("learned", title, els, "Part 2")

    # 12 factors
    title = "The linear factors precondition training"
    els = head(P3, title, "Why do linear factors train better than a plain MLP?")
    eq = fit("precondition-eq", LEFT, TOP - 0.05, h=1.0)
    a = fit("rate", LEFT, bottom(eq) + 0.05, h=TAKEAWAY_Y - 0.15 - bottom(eq) - 0.05)
    b = fit("kappa", a["x"] + a["w"] + 0.25, bottom(eq) + 0.05, h=a["h"])
    x = b["x"] + b["w"] + 0.3
    els += [eq, a, b,
            text(x, TOP + 0.2, round(RIGHT - x, 3), [
                para(("✗ ", "b" + ACCENT), "Initialization explains the gain"),
                para(("✓ ", "b" + LINEAR), "A larger MLP rate closes much of the gap"),
                para(("✓ ", "b" + LINEAR), f"At equal nominal rate the factors still lead ({n['gain-fast']})"),
                para(("κ is the same with random gradients: shape, not learning.", "b"))], space_after=9),
            takeaway("Factoring the weight multiplies each update by a preconditioner: ",
                     ("a larger effective step.", "b" + ACCENT))]
    slide("factors", title, els, "Part 3")

    # 13 scheme
    title = "Our scheme: train factored, deploy a plain MLP"
    els = head(P3, title, "Can the factors be kept for training and removed for inference?")
    diagram = fit("scheme-diagram", LEFT, TOP - 0.05, w=5.6)
    chart = fit("compare", LEFT, bottom(diagram) + 0.12, h=TAKEAWAY_Y - 0.15 - bottom(diagram) - 0.12)
    x = max(diagram["x"] + diagram["w"], chart["x"] + chart["w"]) + 0.3
    w = round(RIGHT - x, 3)
    fair = text(x, TOP, w, [
        para(("Fair comparison", "b" + LINEAR)),
        "Same recipe, epochs, seed and evaluation.",
        f"Training FFN parameters per block: {n['train-params-ours']} (SwiGLU {n['train-params-swiglu']})."],
        size=12, fill=SOFT, pad=0.12, space_after=4)
    els += [diagram, chart, fair,
            text(x, bottom(fair) + 0.25, w, [
                para((f"−{n['params-cut']}% ", "b" + ACCENT), f"inference parameters ({n['params-ours']}M vs {n['params-common']}M)"),
                para((f"−{n['macs-cut']}% ", "b" + ACCENT), "FFN MACs per token"),
                para(("Matches ", "b" + ACCENT), f"SwiGLU: FID {n['r14x']} vs {n['native']}")], space_after=8),
            takeaway("Merge the factors after training: ", ("a plain MLP that matches SwiGLU.", "b" + ACCENT))]
    slide("scheme", title, els, "Part 3")

    # 14 conclusion (dark)
    title = "A hidden ODE adds a trainable shell, not accuracy"
    els = [text(LEFT, 0.55, WIDTH, [title], size=TITLE, bold=True, color=WHITE, font="heading", role="title")]
    answers = text(LEFT, 1.75, WIDTH, [
        para(("1  ", "b" + "E8A87C"), "On images, the ODE's accuracy, nonlinearity and sharing add nothing."),
        para(("2  ", "b" + "E8A87C"), "On symmetric data, symmetry breaking dominates; sharing does not fix it."),
        para(("3  ", "b" + "E8A87C"), "The useful part is a mergeable reparameterization with a larger effective step: "
             "an MLP that ", ("matches SwiGLU", "b"), " with about a quarter fewer inference parameters.")],
        size=17, color=WHITE, space_after=12)
    els += [answers, text(LEFT, bottom(answers) + 0.45, WIDTH, [
        para(("Next: ", "b" + "CADCFC"), f"a plain MLP at about {n['target']}× the FFN rate tests whether step size is the whole story.")],
        size=16, color=WHITE)]
    slide("conclusion", title, els, "Conclusion", "dark")

    # backup A
    title = "Backup A: Limitations"
    els = head("BACKUP", title, "What the evidence does not cover")
    els.append(text(LEFT, TOP + 0.1, WIDTH, [
        "One seed per run.",
        f"Comparisons at a matched {n['final']}-epoch budget; FID has not yet converged.",
        f"Native SwiGLU was trained to epoch {n['final']} only at the base rate.",
        f"G2, T, K1-4x and R1-4x continued after their epoch-{n['screen']} checks under recorded amendments."],
        size=18, bullets=True, space_after=12))
    slide("backup-a", title, els, "Backup")

    # backup B
    title = "Backup B: Matched-noise samples look alike"
    els = head("BACKUP", title, "Do the scores agree with what the samples look like?")
    y = TOP - 0.05
    for name in ["native", "K1-4x", "R1-4x", "N1"]:
        els += [text(LEFT, y + 0.3, 1.0, [name], align="right"),
                image(name, 1.6, y, (6.4, 0.8), folder="figures")]
        y += 0.84
    els.append(text(LEFT, y + 0.0, WIDTH, [
        f"Epoch {n['final']}, EMA weights, {n['heun']} Heun steps, {n['faces']} samples per model; "
        "each column starts from the same noise."], size=NOTE, color=GRAY, align="center"))
    slide("backup-b", title, els, "Backup")

    # backup C: all final image scores, from data/rank.dat
    title = f"Backup C: FID{n['fidcount']} at epoch {n['final']}, all image models"
    els = head("BACKUP", title, "Every image model under the same recipe and evaluation")
    rows = []
    for line in (HERE / "data/rank.dat").read_text().splitlines()[1:]:
        label, score = line.split()[1], line.split()[4]
        model = label.strip("{}").replace("$^{\\star}$", "")
        rows.append([model, FFN_TEXT[model], score])
    for i, part in enumerate((rows[:8], rows[8:])):
        els.append(table(LEFT + 4.6 * i, TOP - 0.05, [0.9, 2.65, 0.85], [["Model", "FFN", "FID"]] + part,
                         ["left", "left", "right"]))
    slide("backup-c", title, els, "Backup")

    # backup D: the ranking chart
    title = "Backup D: The best ODE block ties SwiGLU"
    els = head("BACKUP", title, f"All 15 image models at epoch {n['final']}, ranked")
    chart = fit("rank", LEFT, TOP - 0.05, h=TAKEAWAY_Y - 0.15 - TOP + 0.6)
    els += [chart]
    slide("backup-d", title, els, "Backup")

    return {"page": {"w": PAGE_W, "h": PAGE_H, "unit": "in"}, "fonts": {"heading": "Cambria", "body": "Calibri"},
            "colors": {"ink": INK, "gray": GRAY, "ode": ODE, "linear": LINEAR, "accent": ACCENT, "soft": SOFT},
            "slides": slides}


if __name__ == "__main__":
    spec = build()
    (HERE / "deck-spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote deck-spec.json: {len(spec['slides'])} slides, "
          f"{sum(len(s['elements']) for s in spec['slides'])} elements, "
          f"{sum('notes' in s for s in spec['slides'])} with notes")
