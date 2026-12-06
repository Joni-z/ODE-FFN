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
    "exponential. We truncate the Taylor series at order K. Order one gives a single Euler step. We compare it "
    "with higher orders. Which of these ODE ingredients actually helps?",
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
    "Taylor orders 1, 2, 4, and 8 with the response frozen at the input.",
    [text(5.0, 1.5, 4.5, 0.23, "CelebA · FID-50K at epoch 160 (lower is better)", **CAP),
     image("charts/png/ab-accuracy.png", 5.11, 1.85, h=2.3)],
    ("Higher order adds nothing: ", "keep one Euler step."),
    "First, accuracy. We freeze the diagonal response at the input and vary the Taylor order. A higher order "
    "does not improve FID. So we keep the cheapest choice, a single Euler step."))

slides.append(ablation(
    "ab-nonlin", 2, "Nonlinearity: no response wins",
    "Does the response q matter? ISRU vs none on CelebA; eight responses on two synthetic tasks.",
    [text(5.0, 1.5, 1.8, 0.23, "CelebA · FID-50K", **CAP),
     image("charts/png/ab-nonlin.png", 5.0, 1.95, h=1.85),
     text(7.0, 1.5, 2.5, 0.23, "Synthetic · SW2, 8 responses", **CAP),
     image("charts/png/ab-syn-responses.png", 7.0, 1.95, h=1.85)],
    ("ISRU gave no FID gain on CelebA: ", "drop q."),
    "Second, the response q. On images the block without q ties with ISRU and with SwiGLU. On the synthetic tasks "
    "we tried eight responses: bounded ones like tanh, arctan, softsign and erf, unbounded SiLU and GELU, and none. "
    "Softsign is best on Ring8, none is best on Product16, and no response wins on both. So we drop q."))

slides.append(ablation(
    "ab-structure", 3, "Structure: dense P",
    "FFN learning rates are 4× base for dense P and 1× for diagonal P and SwiGLU.",
    [text(5.0, 1.5, 4.5, 0.23, "CelebA · FID-50K at epoch 160 (lower is better)", **CAP),
     image("charts/png/ab-structure.png", 5.4, 1.85, h=2.3)],
    ("Our choice is ", "dense P, which merges into the projections."),
    "Third, we compare configurations at matched parameter budgets. The dense model uses four times the base FFN "
    "learning rate. At base rate the diagonal model scores better. We use the dense model at the higher rate and "
    "merge its factors into the projections after training."))

slides.append(ablation(
    "ab-sharing", 4, "Sharing: keep two P",
    "At matched budgets, hidden width is 1200 with two matrices and 1536 with one.",
    [text(5.0, 1.5, 4.5, 0.23, "CelebA · FID-50K at epoch 160 (lower is better)", **CAP),
     image("charts/png/ab-sharing.png", 5.6, 1.85, h=2.3)],
    ("Combined: ", "one Euler step, no q, two dense P = linear factors around SiLU."),
    "Fourth, sharing. At matched parameter budgets, the two-matrix configuration has lower FID. Combining the four choices, one Euler step, no "
    "response, a dense operator and two of them, leaves linear factors around SiLU. That is our block."))

eq = image("charts/png/factors-eq.png", 0.5, 1.45, h=0.95)
rate = image("charts/png/rate.png", 0.5, 2.5, h=2.0)
kappa = image("charts/png/kappa.png", rate["x"] + rate["w"] + 0.3, 2.5, h=2.0)
bx = round(kappa["x"] + kappa["w"] + 0.25, 2)
slides.append(frame(
    "factors", "PART 2 · OUR BLOCK", "The linear factors enlarge the training step",
    "After merging it is the same function as a plain MLP. Why do the factors train better?",
    [eq, rate, kappa,
     box(bx, 2.55, round(9.5 - bx, 2), 1.9, "Effective step ×3\nSimilar amplification for random gradients", size=13, align="center",
         runs=[[{"text": "Effective step", "bold": True}], [{"text": "×3", "bold": True, "color": C["accent"], "size": 28}],
               [{"text": "Similar amplification for random gradients"}]])],
    ("Same function class after merging, ", "but a ×3 larger effective step during training."),
    "Removing q leaves one Euler step of y prime equals P y, which is I plus P times y. So the block is W out, I plus "
    "P two, SiLU, I plus P one, W in: linear factors around SiLU. Multiplying them out gives a plain MLP with the "
    "same function. Yet the factored form trains better than that MLP trained directly. Short restarts give a threefold effective step. "
    "A separate calculation gives similar amplification for measured and random gradients. We are testing whether "
    "step size explains the FID gain.", "Part 2"))

def stat(x, big, label, compare):
    return box(x, 3.0, 2.8, 1.25, f"{big}\n{label}\n{compare}", size=13, align="center",
               runs=[[{"text": big, "bold": True, "color": C["accent"], "size": 28}], [{"text": label}],
                     [{"text": compare, "color": C["gray"], "size": 12}]])


slides.append(frame(
    "scheme", "PART 2 · OUR BLOCK", "Our scheme: train factored, deploy a plain MLP",
    "Matched training budgets. FFN learning rate is 4× base for our model and 1× for SwiGLU.",
    [image("charts/png/scheme-diagram.png", 1.8, 1.5, w=6.4),
     stat(0.5, f"−{n['params-cut']}%", "inference parameters", f"{n['params-ours']}M vs {n['params-common']}M"),
     stat(3.6, f"−{n['macs-cut']}%", "FFN MACs per token", "1.84M vs 4.72M per block"),
     stat(6.7, n["r14x"], "FID-50K: matches SwiGLU", f"SwiGLU {n['native']}"),
     text(0.5, 4.3, 9.0, 0.25, f"Training parameters per block: {n['train-params-ours']} (ours) vs "
          f"{n['train-params-swiglu']} (SwiGLU).", size=11, color=C["gray"])],
    ("An ODE-derived MLP that ", "matches SwiGLU with a quarter fewer inference parameters."),
    "This gives our scheme. We train the block with its linear factors, then multiply them into the input and "
    "output matrices and deploy a plain MLP. We match the training budget and evaluation. The FFN uses four times the base "
    "learning rate in our model and the base rate in SwiGLU. The deployed model has about a quarter fewer "
    "inference parameters and about sixty percent fewer FFN operations per token, and its FID matches SwiGLU.",
    "Part 2"))

ring = image("figures/ring8-panel.png", 0.5, 1.8, h=2.2)
syn = image("charts/png/axis4-syn.png", ring["x"] + ring["w"] + 0.25, 1.8, h=2.45)
bx = round(syn["x"] + syn["w"] + 0.25, 2)
slides.append(frame(
    "sharing-side", "PART 3 · SIDE FINDING: SHARING", "On synthetic data, sharing wins",
    "One matrix for all four solver stages, as in a true ODE, vs one matrix per stage.",
    [text(0.5, 1.5, ring["w"] + 2.9, 0.23, "Ring8 samples · SW2 (lower is better)", size=11, bold=True, color=C["gray"]),
     ring,
     text(0.5, 4.05, ring["w"], 0.25, "Ring8: 8 Gaussians on a circle", size=11, color=C["gray"]),
     syn,
     box(bx, 1.9, round(9.5 - bx, 2), 1.9, "Shared wins on both tasks.\nRing8 is rotation-symmetric: is that why?",
         size=16, valign="middle",
         runs=[[{"text": "Shared wins on both tasks."}],
               [{"text": "Ring8 is rotation-symmetric: is that why?", "bold": True}]])],
    ("Question: ", "is the gain of sharing a symmetry effect?"),
    "Beyond the main line, we found something about sharing. On two synthetic tasks, a four-step ODE block that uses "
    "one matrix at every solver stage, as a true ODE does, beats one matrix per stage, on both tasks and in all eight "
    "sample banks. This is a different kind of sharing from the image ablation. Ring8, eight Gaussians on a circle, "
    "is symmetric under rotation by 45 degrees, so the question after Report 3 was whether sharing helps because it "
    "makes the block equivariant.", "Part 3"))


def finding(y, i, head, body):
    return [chip(4.9, y, i), text(5.4, y - 0.03, 4.1, 0.62, head + "\n" + body, size=15,
                                  runs=[[{"text": head, "bold": True}], [{"text": body, "color": C["gray"], "size": 13}]])]


slides.append(frame(
    "ring8", "PART 3 · SIDE FINDING: SHARING", "On Ring8, the error is symmetry breaking",
    "Where does the error come from, and does sharing fix it?",
    [text(0.5, 1.5, 4.2, 0.23, "Ring8 SW2: trained vs averaged over 8 rotations", size=11, bold=True, color=C["gray"]),
     image("charts/png/c8.png", 0.5, 1.8, w=4.2)]
    + finding(1.65, 1, "Training breaks the symmetry", "symmetry-breaking error grows late in training")
    + finding(2.55, 2, "Averaging lowers SW2 for all four", f"ISRU-D improves from {n['c8-before']} to {n['c8-after']}")
    + finding(3.45, 3, "No consistent symmetry gain", "lower rotation error at 11 of 16 checks"),
    ("On Ring8, rotation averaging helps ", "all four models."),
    "Here is what we found. Late in training the models fit the symmetric part of the field better but break the "
    "45-degree symmetry more, so the eight modes become unbalanced. Averaging the trained field over the eight "
    "rotations reduces SW2, and it does so for every model, ODE or ordinary. The shared model has lower rotation error "
    "at 11 of 16 checkpoints, short of the 13 we required, and its "
    "lead disappears after averaging. The tests give mixed evidence for a symmetry effect.", "Part 3"))

conclusion = json.loads(json.dumps(full["conclusion"]))
points = [("On CelebA, higher Taylor order, ISRU and sharing gave no FID gain.", None),
          ("What remains, linear factors around SiLU, trains with a larger effective step and merges into a plain "
           "MLP that ", "matches SwiGLU with a quarter fewer inference parameters."),
          ("On Ring8, rotation averaging lowered SW2 for all four models.", None)]
for e in conclusion["elements"]:
    if e["text"].startswith("1  "):
        e["runs"] = [[{"text": f"{i}  ", "bold": True, "color": C["accent"]}, {"text": a}]
                     + ([{"text": b, "bold": True}] if b else []) for i, (a, b) in enumerate(points, 1)]
        e["text"] = "\n".join(f"{i}  {a}{b or ''}" for i, (a, b) in enumerate(points, 1))
    if e["text"].startswith("Next:"):
        e["runs"] = [[{"text": "Next: ", "bold": True, "color": C["ode"]},
                      {"text": "test whether the larger step alone explains the gain of the factors."}]]
        e["text"] = "Next: test whether the larger step alone explains the gain of the factors."
conclusion["notes"] = ("To conclude. On CelebA, higher Taylor order, ISRU and sharing gave no FID gain. "
    "What remains is linear factors around SiLU. They train with a larger effective step and merge into a plain MLP "
    "that matches SwiGLU with about a quarter fewer inference parameters. On Ring8, rotation averaging "
    "lowered SW2 for all four models. Next we test whether the larger "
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
TITLES = {"ab-accuracy": "Taylor order", "ab-nonlin": "Nonlinearity",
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
