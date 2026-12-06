"""Turn the full deck-spec.json into the 7-minute deck: 8 main slides, every detailed slide kept as backup."""
import json
import re
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
SPEC = HERE / "deck-spec.json"
d = json.loads(SPEC.read_text())
C = d["colors"]
full = {s["id"]: s for s in d["slides"]}
n = {}  # verified numbers (data/numbers.tex, checked by check_numbers.py), minus signs typeset
for key, value in re.findall(r"\\csname talknum@([^\\]+)\\endcsname\{(.*)\}\n", (HERE / "data/numbers.tex").read_text()):
    n[key] = value.replace("-", "−") if re.fullmatch(r"[+-]\d+\.\d+", value) else value


def text(x, y, w, h, s, size=15, bold=False, color=None, align="left", font="body", valign="top", runs=None):
    lines = s.split("\n")
    return {"type": "text", "x": x, "y": y, "w": w, "h": h, "text": s, "size": size, "bold": bold,
            "color": color or C["ink"], "align": align, "bullets": False,
            "runs": runs or [[{"text": line}] for line in lines], "space_after": 6 if len(lines) > 1 else 0,
            "font": font, "valign": valign}


def box(x, y, w, h, s, size=15, fill=None, color=None, runs=None, bold=False, align="left", valign="middle"):
    e = text(x, y, w, h, s, size=size, color=color, runs=runs, bold=bold, align=align, valign=valign)
    e.update(type="round_rect", fill=fill or C["soft"], pad=0.12)
    return e


def chip(x, y, n, fill=None):
    e = box(x, y, 0.36, 0.36, str(n), size=14, fill=fill or C["linear"], color="FFFFFF", bold=True, align="center")
    e["pad"] = 0
    return e


def image(path, x, y, w=None, h=None):
    pw, ph = Image.open(HERE / path).size
    if w is None:
        w = h * pw / ph
    if h is None:
        h = w * ph / pw
    return {"type": "image", "x": round(x, 3), "y": round(y, 3), "w": round(w, 3), "h": round(h, 3), "path": path}


def frame(sid, label, title, lead, body, takeaway, notes, section):
    head = [text(0.5, 0.3, 9.0, 0.23, label, size=11, bold=True, color=C["linear"]),
            dict(text(0.5, 0.56, 9.0, 0.52, title, size=28, bold=True, font="heading"), role="title"),
            text(0.5, 1.1, 9.0, 0.28, lead, size=14, color=C["gray"])]
    tk = box(0.5, 4.62, 9.0, 0.5, takeaway[0] + takeaway[1], size=15,
             runs=[[{"text": takeaway[0]}, {"text": takeaway[1], "bold": True, "color": C["accent"]}]])
    return {"id": sid, "title": title, "section": section, "layout": "content",
            "elements": head + body + [tk], "notes": notes}


def rows(x, y, items, w=4.1, gap=0.62, size=15):
    out = []
    for i, s in enumerate(items, start=1):
        out += [chip(x, y + (i - 1) * gap, i), text(x + 0.5, y + (i - 1) * gap - 0.02, w, 0.56, s, size=size)]
    return out


slides = [full["title"]]

slides.append(frame(
    "motivation", "INTRODUCTION", "Motivation",
    "A residual block is already one Euler step of an ODE: can the FFN's hidden map be an ODE flow?",
    [image("charts/png/ffn-derivation.png", 1.0, 1.6, h=2.85)],
    ("Question: ", "which ODE ingredient possibly improves generation?"),
    "A residual block is already one Euler step of an ODE, so we asked whether the feedforward network itself should "
    "be an ODE flow. Start from the ordinary FFN and replace the hidden maps before and after the activation by ODE "
    "flows. Take a linear ODE, y prime equals P y, with a learned matrix P. Its exact solution is the matrix "
    "exponential. Our block computes the first K terms of its Taylor series: one term is a single Euler step, eight "
    "terms are close to the exact solution. Which of these ODE ingredients actually helps?",
    "Introduction"))

def ablation(sid, i, title, lead, charts, takeaway, notes):
    """One ablation slide: the block diagram on the left, the evidence on the right."""
    body = [image("charts/png/block-axes.png", 0.5, 1.5, h=2.7)] + charts
    body.append(text(0.5, 4.3, 9.0, 0.25, FAIR, size=11, color=C["gray"]))
    return frame(sid, "PART 1 · FOUR ABLATIONS FOR ODE LAYERS", title, lead, body, takeaway, notes, "Part 1")


FAIR = "All models: authors' JiT-B/16 recipe on CelebA 128, same budget and evaluation."
CAP = dict(size=11, bold=True, color=C["gray"])

slides.append(ablation(
    "ab-accuracy", 1, "Accuracy: order 1 is enough",
    "Does solving the ODE more accurately help? Taylor order 1 vs 8, everything else fixed.",
    [text(5.0, 1.5, 4.5, 0.23, "CelebA · FID-50K at epoch 160 (lower is better)", **CAP),
     image("charts/png/ab-accuracy.png", 5.6, 1.85, h=2.3)],
    ("Higher order adds nothing: ", "keep one Euler step."),
    "First, accuracy. Eight Taylor terms approximate the exact solution far better than one Euler step, yet FID "
    "does not improve. So we keep the cheapest choice, a single Euler step."))

slides.append(ablation(
    "ab-nonlin", 2, "Nonlinearity: no response wins",
    "Does the response q matter? ISRU vs none on CelebA; eight responses on two synthetic tasks.",
    [text(5.0, 1.5, 1.8, 0.23, "CelebA · FID-50K", **CAP),
     image("charts/png/ab-nonlin.png", 5.0, 1.95, h=1.85),
     text(7.0, 1.5, 2.5, 0.23, "Synthetic · SW2, 8 responses", **CAP),
     image("charts/png/ab-syn-responses.png", 7.0, 1.95, h=1.85)],
    ("No response wins on both tasks, and none ties on images: ", "drop q."),
    "Second, the response q. On images the block without q ties with ISRU and with SwiGLU. On the synthetic tasks "
    "we tried eight responses: bounded ones like tanh, arctan, softsign and erf, unbounded SiLU and GELU, and none. "
    "Softsign is best on Ring8, none is best on Product16, and no response wins on both. So we drop q."))

slides.append(ablation(
    "ab-structure", 3, "Structure: dense P",
    "Which structure of P? Without q, at equal training parameters; hidden width under each bar.",
    [text(5.0, 1.5, 4.5, 0.23, "CelebA · FID-50K at epoch 160 (lower is better)", **CAP),
     image("charts/png/ab-structure.png", 5.4, 1.85, h=2.3)],
    ("Dense P is lowest, and it merges away after training: ", "keep dense P."),
    "Third, the structure of P, now without q and at the same number of training parameters. A cheaper diagonal "
    "operator buys a wider block, yet the dense operator gives the lowest FID, level with SwiGLU. A dense P also "
    "merges into the projections after training, so it costs nothing at inference."))

slides.append(ablation(
    "ab-sharing", 4, "Sharing: keep two P",
    "Should the two maps share one P? One shared P vs two, everything else fixed.",
    [text(5.0, 1.5, 4.5, 0.23, "CelebA · FID-50K at epoch 160 (lower is better)", **CAP),
     image("charts/png/ab-sharing.png", 5.6, 1.85, h=2.3)],
    ("Combined: ", "one Euler step, no q, two dense P = linear factors around SiLU."),
    "Fourth, sharing. One P for both maps is worse than two. Combining the four choices, one Euler step, no "
    "response, a dense operator and two of them, leaves linear factors around SiLU. That is our block."))

eq = image("charts/png/factors-eq.png", 0.5, 1.45, h=0.95)
rate = image("charts/png/rate.png", 0.5, 2.5, h=2.0)
kappa = image("charts/png/kappa.png", rate["x"] + rate["w"] + 0.3, 2.5, h=2.0)
bx = round(kappa["x"] + kappa["w"] + 0.25, 2)
slides.append(frame(
    "factors", "PART 2 · OUR BLOCK", "The linear factors enlarge the training step",
    "After merging it is the same function as a plain MLP. Why do the factors train better?",
    [eq, rate, kappa,
     box(bx, 2.55, round(9.5 - bx, 2), 1.9, "Effective step ×3\nrandom gradients give the same gain", size=13, align="center",
         runs=[[{"text": "Effective step", "bold": True}], [{"text": "×3", "bold": True, "color": C["accent"], "size": 28}],
               [{"text": "random gradients give the same gain"}]])],
    ("Same function class after merging, ", "but a ×3 larger effective step during training."),
    "Removing q leaves one Euler step of y prime equals P y, which is I plus P times y. So the block is W out, I plus "
    "P two, SiLU, I plus P one, W in: linear factors around SiLU. Multiplying them out gives a plain MLP with the "
    "same function. Yet the factored form trains better than that MLP trained directly. One update of the factors "
    "moves the output about three times as far, and random gradients give the same gain, so it comes from the "
    "matrix shapes.", "Part 2"))

slides.append(frame(
    "scheme", "PART 2 · OUR BLOCK", "Our scheme: train factored, deploy a plain MLP",
    "Same recipe, epochs, seed and evaluation as SwiGLU; the same training parameters per block.",
    [image("charts/png/scheme-diagram.png", 1.8, 1.55, w=6.4),
     box(0.5, 3.15, 2.8, 1.25, f"−{n['params-cut']}%\ninference parameters", size=14, align="center",
         runs=[[{"text": f"−{n['params-cut']}%", "bold": True, "color": C["accent"], "size": 28}], [{"text": "inference parameters"}]]),
     box(3.6, 3.15, 2.8, 1.25, f"−{n['macs-cut']}%\nFFN MACs per token", size=14, align="center",
         runs=[[{"text": f"−{n['macs-cut']}%", "bold": True, "color": C["accent"], "size": 28}], [{"text": "FFN MACs per token"}]]),
     box(6.7, 3.15, 2.8, 1.25, f"{n['r14x']}\nFID-50K, SwiGLU {n['native']}", size=14, align="center",
         runs=[[{"text": n["r14x"], "bold": True, "color": C["accent"], "size": 28}], [{"text": f"FID-50K, SwiGLU {n['native']}"}]])],
    ("An ODE-derived MLP that ", "matches SwiGLU with a quarter fewer inference parameters."),
    "This gives a simple scheme. Train the block with its linear factors, at four times the FFN learning rate, then "
    "merge them into a plain MLP. The comparison with SwiGLU is fair: the same recipe, epochs, seed and evaluation, "
    f"and the same number of training parameters per block. The deployed model has {n['params-cut']} percent fewer "
    "inference parameters and 61 percent fewer FFN operations per token, and it matches SwiGLU's FID.", "Part 2"))

slides.append(frame(
    "sharing-side", "PART 3 · SIDE FINDING: SHARING", "On synthetic data, sharing wins",
    "One matrix at every solver stage, as in a true ODE, against independent stage matrices.",
    [text(0.5, 1.5, 3.6, 0.23, "Synthetic · SW2, four midpoint stages", size=11, bold=True, color=C["gray"]),
     image("charts/png/axis4-syn.png", 0.6, 1.8, h=2.65),
     box(4.4, 1.6, 5.1, 2.75,
         "Sharing wins on both tasks, unlike on images (Part 1).\nRing8 is rotation-symmetric.\n"
         "Does sharing help because it makes the block equivariant?", size=15, valign="top",
         runs=[[{"text": "Sharing wins on both tasks, unlike on images (Part 1)."}],
               [{"text": "Ring8 is rotation-symmetric."}],
               [{"text": "Does sharing help because it makes the block equivariant?", "bold": True}]])],
    ("Question after Report 3: ", "is sharing's gain a symmetry effect?"),
    "We also found something about sharing. On images it hurts, but on both synthetic tasks one matrix shared by all "
    "four solver stages, as in a true ODE, has lower error than independent stage matrices. Ring8 is symmetric under "
    "rotation by 45 degrees. After Report 3 the question was whether sharing helps because it biases the block "
    "toward rotational equivariance. We tested this directly.", "Part 3"))

slides.append(frame(
    "ring8", "PART 3 · SIDE FINDING: SHARING", "On Ring8, the error is symmetry breaking",
    "Ring8 is rotation-symmetric: where does the generation error come from, and does sharing help with it?",
    [image("figures/ring8-samples.png", 0.5, 1.5, h=2.95),
     image("charts/png/c8.png", 3.95, 1.55, w=4.6),
     text(3.95, 4.15, 5.55, 0.3, f"Sharing is lower in equivariance error at only {n['lower']} of {n['checkpoints']} checkpoints ({n['threshold']} needed).",
          size=12, color=C["gray"])],
    ("Symmetry breaking, common to every model, limits Ring8; ", "sharing does not fix it."),
    "On Ring8 the target is symmetric under rotation by 45 degrees. Late in training the models fit the field better "
    "but break this symmetry more, and the modes become unbalanced. Averaging the field over the eight rotations "
    "repairs most of the error, and it does so for every model, ODE or not. Sharing the operator does not create an "
    "equivariance bias: it is lower in rotation error at only 11 of 16 checkpoints, and projection removes its lead.",
    "Part 2"))

conclusion = json.loads(json.dumps(full["conclusion"]))
points = [("On images, the ODE's accuracy, nonlinearity and sharing add nothing.", None),
          ("What remains, linear factors around SiLU, trains with a larger effective step and merges into a plain "
           "MLP that ", "matches SwiGLU with a quarter fewer inference parameters."),
          ("Side finding: on Ring8, symmetry breaking limits every model; sharing does not fix it.", None)]
for e in conclusion["elements"]:
    if e["text"].startswith("1  "):
        e["runs"] = [[{"text": f"{i}  ", "bold": True, "color": "E8A87C"}, {"text": a}]
                     + ([{"text": b, "bold": True}] if b else []) for i, (a, b) in enumerate(points, 1)]
        e["text"] = "\n".join(f"{i}  {a}{b or ''}" for i, (a, b) in enumerate(points, 1))
    if e["text"].startswith("Next:"):
        e["runs"] = [[{"text": "Next: ", "bold": True, "color": "CADCFC"},
                      {"text": "test whether the larger step alone explains the gain of the factors."}]]
        e["text"] = "Next: test whether the larger step alone explains the gain of the factors."
conclusion["notes"] = ("To conclude. On images, the ODE's accuracy, nonlinearity and sharing add nothing measurable. "
    "What remains is linear factors around SiLU. They train with a larger effective step and merge into a plain MLP "
    "that matches SwiGLU with about a quarter fewer inference parameters. As a side finding, on symmetric data the "
    "error is symmetry breaking, common to every model, and sharing does not fix it. Next we test whether the larger "
    "step alone explains the gain of the factors. Thank you.")
slides.append(conclusion)

summary = frame("bk-summary", "BACKUP", "All four axes against K1",
                "Each axis against the one-step Euler block K1, CelebA FID-50K at epoch 160 (lower is better).",
                [image("charts/png/axes-summary.png", 0.5, 1.5, h=2.95)],
                ("Only width and, on synthetic data, ", "sharing change the result."), "", "Backup")
summary.pop("notes")
slides.append(summary)

backup_ids = ["axis1", "axis2", "axis3", "axis4", "bridge", "sharing", "learned",
              "backup-a", "backup-b", "backup-c", "backup-d"]
for bid in backup_ids:
    s = json.loads(json.dumps(full[bid]))
    s["id"] = "bk-" + bid if not bid.startswith("backup") else bid
    s["section"] = "Backup"
    for e in s["elements"]:
        if e["type"] == "text" and e["text"].startswith(("PART ", "INTRODUCTION")):
            e["text"] = "BACKUP"
            e["runs"] = [[{"text": "BACKUP"}]]
    s.pop("notes", None)
    slides.append(s)

# Short titles from the author's PowerPoint edit (6 Dec 2026).
TITLES = {"title": "ODE-FFN", "ab-accuracy": "Taylor order", "ab-nonlin": "Nonlinearity",
          "ab-structure": "Operator structure", "ab-sharing": "Parameter sharing", "factors": "Effective step",
          "scheme": "Factored MLP", "sharing-side": "Stage sharing", "ring8": "Ring8 symmetry", "conclusion": "Findings",
          "bk-summary": "Ablation results", "bk-axis1": "Solver accuracy", "bk-axis2": "Response functions",
          "bk-axis3": "Matrix structure", "bk-axis4": "Operator sharing", "bk-bridge": "Ablation summary",
          "bk-sharing": "Equivariance", "bk-learned": "ODE behaviour", "backup-a": "Limitations",
          "backup-b": "Image samples", "backup-c": "FID-50K", "backup-d": "Model rankings"}
for sl in slides:
    if sl["id"] in TITLES:
        new = TITLES[sl["id"]]
        el = next(e for e in sl["elements"] if e.get("role") == "title" or e.get("text") == sl.get("title")
                  or (sl["id"] == "title" and e["type"] == "text" and e.get("size", 0) >= 36))
        el["text"], el["runs"], sl["title"] = new, [[{"text": new}]], new
missing = set(TITLES) - {sl["id"] for sl in slides}
assert not missing, missing

d["slides"] = slides
SPEC.write_text(json.dumps(d, indent=1, ensure_ascii=False))
print("wrote", len(slides), "slides:", [s["id"] for s in slides])
