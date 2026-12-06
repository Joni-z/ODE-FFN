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

def axis(y, i, name, varied, verdict, color, bold=False, choices=None):
    lines = [[{"text": name, "bold": True}, {"text": varied}]]
    if choices:
        lines.append([{"text": choices, "color": C["gray"], "size": 12}])
    lines.append([{"text": verdict, "color": color, "bold": bold, "size": 13}])
    return [chip(4.6, y, i),
            text(5.1, y - 0.04, 4.4, 0.6 + 0.3 * bool(choices), "\n".join("".join(r["text"] for r in l) for l in lines),
                 size=14, runs=lines)]


slides.append(frame(
    "test", "PART 1 · TAKING THE BLOCK APART", "Four ingredients, one ablation each",
    "The full block solves y′ = P q(y). Each ablation changes one marked part and keeps the rest fixed.",
    [image("charts/png/block-axes.png", 0.5, 1.5, h=2.55)]
    + axis(1.5, 1, "Accuracy: ", "order 8 vs 1, more solver steps", f"→ no change ({n['gap-k8']} FID)", C["gray"])
    + axis(2.12, 2, "Nonlinearity q: ", "which response, or none?", f"→ no consistent winner; q can be dropped ({n['gap-r1']})",
           C["gray"], choices="ISRU, tanh, arctan, softsign, erf, SiLU, GELU, none")
    + axis(3.02, 3, "Structure of P: ", "dense, low-rank, diagonal", f"→ diagonal wins ({n['gap-w3']}), only through width", C["gray"])
    + axis(3.62, 4, "Sharing: ", "one P vs independent matrices", "→ worse on images, better on synthetic data", C["accent"], True)
    + [text(0.5, 4.2, 9.0, 0.25, "Images: CelebA 128, the authors' JiT-B/16 recipe, same budget and evaluation (FID-50K).  "
            "Synthetic: Ring8, Product16 (SW2).", size=11, color=C["gray"])],
    ("Accuracy, nonlinearity and structure give no ODE gain; ", "sharing is the one lead."),
    "The full block adds a response q, so it solves y prime equals P q of y. We tested four ingredients, one "
    "controlled ablation each, on CelebA with the authors' own JiT recipe and the same budget and evaluation for "
    "every model, and on two synthetic tasks. Eight Taylor terms instead of one change nothing. On the synthetic "
    "tasks we compared eight responses; none wins on both tasks, and on images removing q changes nothing. A "
    "diagonal P helps only because the saved parameters make the block wider. ""Sharing is different.", "Part 1"))

slides.append(frame(
    "sharing4", "PART 1 · TAKING THE BLOCK APART", "Sharing hurts on images, helps on synthetic data",
    "Images: one P for both flows. Synthetic: one matrix at every solver stage, as in a true ODE.",
    [text(0.5, 1.5, 4.6, 0.23, "CelebA · FID-50K at epoch 160 (lower is better)", size=11, bold=True, color=C["gray"]),
     image("charts/png/axis4-celeba.png", 0.5, 1.8, w=4.6),
     box(0.5, 3.65, 4.6, 0.75, "Ring8 is rotation-symmetric: does sharing help because of the symmetry?", size=14,
         runs=[[{"text": "Ring8 is rotation-symmetric: "}, {"text": "does sharing help because of the symmetry?", "bold": True}]]),
     text(5.9, 1.5, 3.6, 0.23, "Synthetic · SW2, four midpoint stages", size=11, bold=True, color=C["gray"]),
     image("charts/png/axis4-syn.png", 6.1, 1.8, h=2.6)],
    ("Lead: ", "sharing wins on both synthetic tasks. Is it symmetry? (Part 2)"),
    "Sharing is the one ingredient with a positive signal. A true ODE uses the same vector field at every step, so "
    "we tied the matrices. On both synthetic tasks one matrix for all four solver stages has lower error than "
    "independent matrices. On images, one P for both flows is worse by about one FID. Ring8 is symmetric under "
    "rotation by 45 degrees, so the natural question is whether sharing helps because of that symmetry. That is "
    "Part 2.", "Part 1"))

slides.append(frame(
    "ring8", "PART 2 · SHARING AND SYMMETRY", "On Ring8, the error is symmetry breaking",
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

slides.append(frame(
    "factors", "PART 3 · WHAT THE ODE LEAVES", "The linear factors enlarge the training step",
    "Without q, the block is a product of matrices that merges into a plain MLP. Why does it train better?",
    [image("charts/png/rate.png", 0.5, 1.5, h=2.95),
     image("charts/png/kappa.png", 4.55, 1.5, h=2.95),
     box(7.95, 1.6, 1.55, 2.75, "Effective step ×3\nshape, not learning", size=14, align="center",
         runs=[[{"text": "Effective step", "bold": True}], [{"text": "×3", "bold": True, "color": C["accent"], "size": 30}],
               [{"text": "random gradients give the same gain"}]])],
    ("Same function class after merging, ", "but a ×3 larger effective step during training."),
    "Without the nonlinearity, each ODE step is a matrix I plus P, so the block is a product of matrices that merges "
    "exactly into a plain MLP after training. Yet it trains better than the same MLP trained directly. The factors "
    "precondition the gradient: one update moves the output about three times as far, and random gradients give the "
    "same gain, so this comes from the matrix shapes. Raising the plain MLP's rate closes most of the gap, and at "
    "equal rate the factors still lead.", "Part 3"))

slides.append(frame(
    "scheme", "PART 3 · WHAT THE ODE LEAVES", "Our scheme: train factored, deploy a plain MLP",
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
    "inference parameters and 61 percent fewer FFN operations per token, and it matches SwiGLU's FID.", "Part 3"))

conclusion = dict(full["conclusion"])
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

d["slides"] = slides
SPEC.write_text(json.dumps(d, indent=1, ensure_ascii=False))
print("wrote", len(slides), "slides:", [s["id"] for s in slides])
