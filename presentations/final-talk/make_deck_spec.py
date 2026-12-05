#!/usr/bin/env python3
"""Write deck-spec.json: the 10 slides as text, tables and chart images on a 10 x 5.625 in page.

Numbers come from data/numbers.tex (written by make_data.py, verified by check_numbers.py),
speaker notes from NOTES below, image sizes from charts/png.
make_pptx.py turns the spec into talk.pptx.
"""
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


def box(x, y, w, paragraphs, **kw):
    return text(x, y, w, paragraphs, fill=SOFT, pad=0.12, **kw)


def build():
    n = numbers()
    slides = []

    def slide(sid, title, elements):
        entry = {"id": sid, "title": title, "elements": elements}
        if sid in NOTES:  # double-bracket tokens are verified numbers from data/numbers.tex
            entry["notes"] = re.sub(r"\[\[([^\]]+)\]\]", lambda m: n[m.group(1)], NOTES[sid])
        slides.append(entry)

    def message(y, runs, **kw):
        return text(LEFT, y, WIDTH, [runs if isinstance(runs, list) else para(runs)], **kw)

    # 1 title
    slide("title", "What Does a Hidden ODE Add to an FFN?", [
        text(LEFT, 1.25, WIDTH, ["What Does a Hidden ODE", "Add to an FFN?"], size=40, bold=True),
        {"type": "rect", "x": LEFT, "y": 2.78, "w": 1.0, "h": 0.045, "fill": LINEAR},
        text(LEFT, 3.05, WIDTH, ["ODE-FFN · Independent Study"], size=20),
        text(LEFT, 4.05, WIDTH, ["Zhizhe Zhang"], size=16),
        text(LEFT, 4.37, WIDTH, ["NYU Shanghai  ·  December 2026"], size=16, color=GRAY)])

    # 2 the block
    title = "The ODE-FFN block is a truncated ODE solution"
    els, top = head(title)
    eq = image("ode-equations", LEFT, top - 0.08, 0.87)
    diagram = image("block-diagram", LEFT, bottom(eq) + 0.02, 0.6)
    els += [eq, diagram,
            box(5.95, diagram["y"] + 0.02, 3.65, [
                para(("Design axes", "b" + ACCENT)),
                "1 order / accuracy    2 nonlinearity", "3 operator constraints    4 sharing"], space_after=3)]
    slide("idea", title, els)

    # 3 fair test
    title = "A fair test: the authors' recipe for every model"
    els, top = head(title)
    chart = image("rank", LEFT, top - 0.05, 0.93)
    x = 6.95
    recipe = text(x, top, 2.65, [
        para(("Official JiT-B/%s recipe" % n["patch"], "b"), ", authors' code: AdamW, batch %s, EMA %s, %s-step Heun."
             % (n["batch"], n["ema"], n["heun"])),
        f"CelebA {n['image']}, {n['final']} epochs, seed {n['seed']}, FID{n['fidcount']} every {n['interval']} epochs.",
        f"Parameter-matched (about {n['params-common']}M), identical evaluation.",
        f"Rule: |gap| ≥ {n['margin']} at {n['final']}, same sign at {n['ep120']} and {n['ep140']}."],
        size=12, space_after=5)
    els += [chart, recipe,
            box(x, bottom(recipe) + 0.12, 2.65, [
                para("Best ODE K1-4x ", (n["k14x"], "b")), para("native ", (n["native"], "b")),
                para(("A tie.", "b" + ACCENT))], size=14, space_after=3)]
    slide("fair", title, els)

    # 4 axes 1-2
    title = "Axes 1–2: accuracy and nonlinearity add nothing"
    els, top = head(title)
    left = image("dumbbell", LEFT, top, 0.87)
    right = image("synthetic", 0, top + 0.2, 0.87)
    right["x"] = round(LEFT + WIDTH - right["w"], 3)
    left["w"], left["h"] = round(left["w"] * 0.8, 3), round(left["h"] * 0.8, 3)
    els += [left, right,
            message(max(bottom(left), bottom(right)) + 0.12,
                    para("Without q the block is a product of matrices: ", ("it merges exactly into an MLP.", "b" + ACCENT)))]
    slide("axes12", title, els)

    # 5 axes 3-4
    title = "Axes 3–4: width matters; sharing helps on Ring8"
    els, top = head(title)
    a = image("constraints", LEFT, top + 0.3, 0.8)
    b = image("volume", bottom(a) * 0 + a["x"] + a["w"] + 0.15, top + 0.3, 0.8)
    c = image("sharing-bars", b["x"] + b["w"] + 0.15, top + 0.3, 0.8)
    low = max(map(bottom, (a, b, c)))
    els += [text(a["x"], top, a["w"], ["CelebA: freeing parameters for width helps"], size=12, bold=True, align="center"),
            text(b["x"], top, b["w"], ["Volume-preserving"], size=12, bold=True, align="center"),
            text(c["x"], top, c["w"], ["Synthetic: sharing"], size=12, bold=True, align="center"),
            a, b, c,
            message(low + 0.12, para("Removing diag(P) costs nothing. Sharing wins all eight sample banks. ",
                                     ("Lead: on symmetric data, sharing helps. Why?", "b" + ACCENT)))]
    slide("axes34", title, els)

    # 6 ring8
    title = "On Ring8, generation error is symmetry breaking"
    els, top = head(title)
    px = Image.open(HERE / "figures/ring8-samples.png").size
    h = 2.3
    samples = {"type": "image", "x": LEFT, "y": top, "w": round(h * px[0] / px[1], 3), "h": h, "path": "figures/ring8-samples.png"}
    a = image("orbit", samples["x"] + samples["w"] + 0.1, top, 0.8)
    b = image("c8", a["x"] + a["w"] + 0.05, top + 0.2, 0.8)
    low = max(map(bottom, (samples, a, b)))
    els += [samples, a, b,
            message(low + 0.15, para("Late in training the symmetry-breaking error grows. ",
                                     (f"C{n['modes']} projection repairs every model, ODE or ordinary.", "b" + ACCENT)))]
    slide("ring8", title, els)

    # 7 sharing
    title = "Sharing does not create an equivariance bias"
    els, top = head(title)
    chart = image("rotation", 0, top + 0.9, 0.8)
    chart["x"] = round(LEFT + WIDTH - chart["w"], 3)
    tests = table(LEFT, top, [1.75, 2.0, 1.55], [
        ["Test (Ring8)", "If sharing gives equivariance", "Observed"],
        ["Rotation error in training", f"lower at ≥ {n['threshold']} of {n['checkpoints']} checks",
         f"{n['lower']} of {n['checkpoints']}: not met"],
        [f"C{n['modes']} projection", "projection erases the shared lead",
         f"{n['lead-original']} → {n['lead-projected']}: met at {n['sharing-end']}"],
        ["Broken symmetry (Ring8, W25, W50)", "lead shrinks steadily",
         f"{n['lead-original']}, {n['lead-w25']}, {n['lead-w50']}: not met"]],
        ["left", "left", "left"],
        styles={"1,2": {"bold": True, "color": ACCENT}, "3,2": {"bold": True, "color": ACCENT}})
    els += [tests, chart,
            text(chart["x"], top + 0.1, chart["w"], [para(("Verdict: not supported.", "b" + ACCENT)),
                 "Shared is not consistently lower."], size=14, space_after=2)]
    slide("sharing", title, els)

    # 8 learned
    title = "ODE behaviour is learned, not built in"
    els, top = head(title)
    names = [("fold-counts", "Folds: not an ODE flow"), ("solver", "Refining the solver"), ("geometry", "Muon vs AdamW (Product16)")]
    scale = 0.8
    widths = [Image.open(HERE / f"charts/png/{name}.png").size[0] / 300 * scale for name, _ in names]
    gap = (WIDTH - sum(widths)) / 2
    x, low = LEFT, 0
    for (name, caption), w in zip(names, widths):
        els.append(text(x, top, w, [caption], size=12, bold=True, align="center"))
        chart = image(name, x, top + 0.3, scale)
        els.append(chart)
        low = max(low, bottom(chart))
        x += w + gap
    els.append(message(low + 0.15, para(
        f"The one-step Euler model folds and degrades when refined ({n['euler-native']} → {n['euler-fine']}); ",
        (f"four-step midpoint stays within {n['within']}%.", "b" + ACCENT))))
    slide("learned", title, els)

    # 9 factors
    title = "The linear factors precondition training"
    els, top = head(title)
    eq = image("precondition-eq", LEFT, top - 0.08, 0.8)
    a = image("rate", LEFT, bottom(eq) + 0.05, 0.75)
    b = image("kappa", a["x"] + a["w"] + 0.15, bottom(eq) + 0.05, 0.75)
    x = b["x"] + b["w"] + 0.2
    els += [eq, a, b,
            text(x, bottom(eq) + 0.2, round(LEFT + WIDTH - x, 3), [
                para(("✗ ", "b" + ACCENT), "Initialization explains the gain"),
                para(("✓ ", "b" + LINEAR), "A larger MLP rate closes much of the gap"),
                para(("✓ ", "b" + LINEAR), f"At equal nominal rate the factors still lead ({n['gain-fast']})"),
                para((f"κ is the same with random gradients: shape, not learning.", "b"))], space_after=7)]
    slide("factors", title, els)

    # 10 scheme
    title = "Our scheme: train factored, deploy a plain MLP"
    els, top = head(title)
    diagram = image("scheme-diagram", LEFT, top, 0.8)
    chart = image("compare", LEFT, bottom(diagram) + 0.15, 0.87)
    x = chart["x"] + chart["w"] + 0.25
    w = round(LEFT + WIDTH - x, 3)
    fair = box(x, top, w, [
        para(("Fair comparison", "b" + LINEAR)),
        "Same recipe, epochs, seed and evaluation.",
        f"Training FFN parameters per block: {n['train-params-ours']} (SwiGLU {n['train-params-swiglu']})."],
        size=12, space_after=4)
    els += [diagram, chart, fair,
            text(x, bottom(fair) + 0.2, w, [
                para((f"−{n['params-cut']}% ", "b" + ACCENT), f"inference parameters ({n['params-ours']}M vs {n['params-common']}M)"),
                para((f"−{n['macs-cut']}% ", "b" + ACCENT), "FFN MACs per token"),
                para(("Matches ", "b" + ACCENT), f"SwiGLU: FID {n['r14x']} vs {n['native']}")], space_after=7)]
    slide("scheme", title, els)

    # 11 conclusion
    title = "A hidden ODE adds a trainable shell, not accuracy"
    els, top = head(title)
    answers = text(LEFT, top + 0.1, WIDTH, [
        para(("1  ", "b" + ACCENT), "On images, the ODE's accuracy, nonlinearity and sharing add nothing."),
        para(("2  ", "b" + ACCENT), "On symmetric data, symmetry breaking dominates; sharing does not fix it."),
        para(("3  ", "b" + ACCENT), "The useful part is a mergeable reparameterization with a larger effective step: "
             "an MLP that ", ("matches SwiGLU", "b"), " with about a quarter fewer inference parameters.")],
        size=17, space_after=10)
    rule = {"type": "rect", "x": LEFT, "y": round(bottom(answers) + 0.25, 3), "w": 0.75, "h": 0.035, "fill": LINEAR}
    els += [answers, rule,
            text(LEFT, bottom(rule) + 0.1, WIDTH, [
                para(("Next: ", "b" + ODE), f"a plain MLP at about {n['target']}× the FFN rate tests whether step size is the whole story.")],
                size=16)]
    slide("conclusion", title, els)

    # backup A
    title = "Backup A: Limitations"
    els, top = head(title)
    els.append(text(LEFT, top + 0.2, WIDTH, [
        "One seed per run.",
        f"Comparisons at a matched {n['final']}-epoch budget; FID has not yet converged.",
        f"Native SwiGLU was trained to epoch {n['final']} only at the base rate.",
        f"G2, T, K1-4x and R1-4x continued after their epoch-{n['screen']} checks under recorded amendments."],
        size=18, bullets=True, space_after=12))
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

    # backup C: all final image scores, from data/rank.dat
    title = f"Backup C: FID{n['fidcount']} at epoch {n['final']}, all image models"
    els, top = head(title)
    rows = []
    for line in (HERE / "data/rank.dat").read_text().splitlines()[1:]:
        label, score = line.split()[1], line.split()[4]
        model = label.strip("{}").replace("$^{\\star}$", "")
        rows.append([model, FFN_TEXT[model], score])
    for i, part in enumerate((rows[:8], rows[8:])):
        els.append(table(LEFT + 4.7 * i, top, [0.9, 2.75, 0.85], [["Model", "FFN", "FID"]] + part,
                         ["left", "left", "right"]))
    slide("backup-c", title, els)

    return {"page": {"w": PAGE_W, "h": PAGE_H, "unit": "in"}, "font": "Arial",
            "colors": {"ink": INK, "gray": GRAY, "ode": ODE, "linear": LINEAR, "accent": ACCENT, "soft": SOFT},
            "slides": slides}


if __name__ == "__main__":
    spec = build()
    (HERE / "deck-spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote deck-spec.json: {len(spec['slides'])} slides, "
          f"{sum(len(s['elements']) for s in spec['slides'])} elements, "
          f"{sum('notes' in s for s in spec['slides'])} with notes")
