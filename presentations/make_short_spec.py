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

def stat(x, big, label, compare):
    return box(x, 3.0, 2.8, 1.25, f"{big}\n{label}\n{compare}", size=13, align="center",
               runs=[[{"text": big, "bold": True, "color": C["accent"], "size": 28}], [{"text": label}],
                     [{"text": compare, "color": C["gray"], "size": 12}]])


slides.append(frame(
    "scheme", "PART 2 · OUR BLOCK", "Our scheme: train factored, deploy a plain MLP",
    "Same recipe, epochs, seed and evaluation as SwiGLU, and the same training parameters per block.",
    [image("charts/png/scheme-diagram.png", 1.8, 1.5, w=6.4),
     stat(0.5, f"−{n['params-cut']}%", "inference parameters", f"{n['params-ours']}M vs {n['params-common']}M"),
     stat(3.6, f"−{n['macs-cut']}%", "FFN MACs per token", "1.84M vs 4.72M per block"),
     stat(6.7, n["r14x"], "FID-50K: matches SwiGLU", f"SwiGLU {n['native']}"),
     text(0.5, 4.3, 9.0, 0.25, f"Training parameters per block: {n['train-params-ours']} (ours) vs "
          f"{n['train-params-swiglu']} (SwiGLU).", size=11, color=C["gray"])],
    ("An ODE-derived MLP that ", "matches SwiGLU with a quarter fewer inference parameters."),
    "This gives our scheme. We train the block with its linear factors, then multiply them into the input and "
    "output matrices and deploy a plain MLP. The comparison with SwiGLU is fair: the same recipe, epochs, seed and "
    "evaluation, and the same number of training parameters per block. The deployed model has about a quarter fewer "
    "inference parameters and about sixty percent fewer FFN operations per token, and its FID matches SwiGLU.",
    "Part 2"))

ring = image("figures/ring8-panel.png", 0.5, 1.8, h=2.2)
syn = image("charts/png/axis4-syn.png", ring["x"] + ring["w"] + 0.25, 1.8, h=2.45)
bx = round(syn["x"] + syn["w"] + 0.25, 2)
slides.append(frame(
    "sharing-side", "PART 3 · SIDE FINDING: SHARING", "On synthetic data, sharing wins",
    "One matrix shared by all four solver stages, as in a true ODE, vs one matrix per stage.",
    [text(0.5, 1.5, ring["w"] + 2.9, 0.23, "Ring8 samples · SW2 on Ring8 and Product16 (lower is better)",
          size=11, bold=True, color=C["gray"]),
     ring,
     text(0.5, 4.05, ring["w"], 0.4, "Ring8: eight equal Gaussian modes on a circle", size=11, color=C["gray"]),
     syn,
     box(bx, 1.6, round(9.5 - bx, 2), 2.85,
         "Shared wins on both tasks, in all eight sample banks.\n"
         "On images, sharing one P between the two maps hurt (Part 1); here the sharing is across the stages of one ODE.\n"
         "Ring8 is symmetric under 45° rotation. Does sharing help because it makes the block equivariant?",
         size=14, valign="top",
         runs=[[{"text": "Shared wins on both tasks, in all eight sample banks."}],
               [{"text": "On images, sharing one P between the two maps hurt (Part 1); here the sharing is across the "
                         "stages of one ODE.", "color": C["gray"]}],
               [{"text": "Ring8 is symmetric under 45° rotation. Does sharing help because it makes the block "
                         "equivariant?", "bold": True}]])],
    ("Question after Report 3: ", "is the gain of sharing a symmetry effect?"),
    "Beyond the main line, we found something about sharing. On two synthetic tasks, a four-step ODE block that uses "
    "one matrix at every solver stage, as a true ODE does, beats one matrix per stage, on both tasks and in all eight "
    "sample banks. This is a different kind of sharing from the image ablation. Ring8, eight Gaussians on a circle, "
    "is symmetric under rotation by 45 degrees, so the question after Report 3 was whether sharing helps because it "
    "makes the block equivariant.", "Part 3"))


def finding(y, i, head, body, h):
    return [chip(4.9, y, i), text(5.4, y - 0.03, 4.1, h, head + " " + body, size=13,
                                  runs=[[{"text": head + " ", "bold": True}, {"text": body}]])]


slides.append(frame(
    "ring8", "PART 3 · SIDE FINDING: SHARING", "On Ring8, the error is symmetry breaking",
    "Where does Ring8's generation error come from, and does sharing fix it?",
    [text(0.5, 1.5, 4.2, 0.23, "Ring8 SW2: trained field vs field averaged over the 8 rotations",
          size=11, bold=True, color=C["gray"]),
     image("charts/png/c8.png", 0.5, 1.8, w=4.2)]
    + finding(1.55, 1, "Training breaks the symmetry.",
              "From 15k to 20k updates, the symmetric part of the field error falls (4.955 → 3.256 ×10⁻³) "
              "while the symmetry-breaking part grows (5.745 → 6.532 ×10⁻³).", 0.92)
    + finding(2.6, 2, "Restoring it fixes every model.",
              f"Averaging the field over the 8 rotations cuts SW2 from {n['c8-before']} to {n['c8-after']}, "
              "and every model, ODE or not, lands at 0.052–0.053.", 0.85)
    + finding(3.6, 3, "Sharing is not the cause.",
              f"Lower rotation error at only {n['lower']} of {n['checkpoints']} checkpoints ({n['threshold']} needed); "
              "its lead disappears after averaging.", 0.7),
    ("Symmetry breaking, common to every model, limits Ring8; ", "sharing does not fix it."),
    "Here is what we found. Late in training the models fit the symmetric part of the field better but break the "
    "45-degree symmetry more, so the eight modes become unbalanced. Averaging the trained field over the eight "
    "rotations repairs most of the error, and it does so for every model, ODE or ordinary. Sharing does not create "
    "this symmetry: its rotation error is lower at only 11 of 16 checkpoints, short of the 13 we required, and its "
    "lead disappears after averaging. So sharing's gain is not a symmetry effect.", "Part 3"))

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
