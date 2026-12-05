"""Turn the full deck-spec.json into the 7-minute deck: 8 main slides, every detailed slide kept as backup."""
import json
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
SPEC = HERE / "deck-spec.json"
d = json.loads(SPEC.read_text())
C = d["colors"]
full = {s["id"]: s for s in d["slides"]}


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
    head = [text(0.5, 0.3, 9.0, 0.226, label, size=11, bold=True, color=C["linear"]),
            dict(text(0.5, 0.56, 9.0, 0.514, title, size=28, bold=True, font="heading"), role="title"),
            text(0.5, 1.1, 9.0, 0.277, lead, size=14, color=C["gray"])]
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
    "Why put an ODE inside the feedforward network?",
    rows(0.5, 1.6, ["Flow matching generates images by solving an ODE.",
                    "A residual block y + f(y) is one Euler step of an ODE.",
                    "Idea: make the FFN's hidden map an ODE flow and borrow solver theory."], w=3.9, gap=0.86)
    + [text(5.0, 1.5, 4.5, 0.25, "Design: a truncated ODE solution", size=13, bold=True, color=C["gray"]),
       image("charts/png/ode-equations.png", 5.0, 1.85, w=4.5),
       image("charts/png/block-diagram.png", 5.0, 3.35, w=4.5)],
    ("Question: ", "which ODE ingredient actually improves generation?"),
    "Flow matching generates images by solving an ODE, and a residual block is already one Euler step of an ODE. "
    "So we asked whether the feedforward network itself should be an ODE flow. Our block solves a linear ODE whose "
    "matrix is a learned P times a fixed response, and computes the first K terms of its matrix exponential: one term "
    "is a single Euler step, eight terms are close to the exact solution. The question is which of these ODE "
    "ingredients actually helps.", "Introduction"))

slides.append(frame(
    "test", "PART 1 · TAKING THE BLOCK APART", "How we test the ODE-FFN",
    "Four design axes, each a controlled ablation: change one ingredient, keep the rest.",
    [image("charts/png/block-axes.png", 0.5, 1.55, h=2.55)]
    + rows(4.6, 1.62, ["Accuracy: order 1 vs 8, more solver steps",
                       "Nonlinearity: ISRU response vs none",
                       "Structure of P: dense, low-rank, diagonal",
                       "Sharing: one P vs independent matrices"], w=4.4, gap=0.6, size=15)
    + [text(0.5, 4.12, 9.0, 0.44, "Images: CelebA 128, the authors' JiT-B/16 recipe, same budget and evaluation for "
            "every model (FID-50K).  Synthetic: Ring8 and Product16 (SW2).", size=12, color=C["gray"])],
    ("Every comparison is ", "one ingredient against the same baseline."),
    "We tested the block along four axes, each as one controlled ablation. First, accuracy: does a higher order or "
    "more solver steps help? Second, the nonlinearity: does the ISRU response matter? Third, the structure of the "
    "operator P. Fourth, sharing one operator. On images we use the authors' own JiT recipe on CelebA, with the same "
    "budget and evaluation for every model; on two synthetic tasks we measure distribution error directly.",
    "Part 1"))

slides.append(frame(
    "axes", "PART 1 · TAKING THE BLOCK APART", "Only width and sharing matter",
    "Each axis against the one-step Euler block K1, CelebA FID-50K at epoch 160 (lower is better).",
    [image("charts/png/axes-summary.png", 0.5, 1.5, h=2.95),
     box(6.05, 1.6, 3.45, 2.75,
         "Synthetic tasks\nSharing wins: SW2 0.091 vs 0.111 (Ring8), 0.064 vs 0.073 (Product16).\n"
         "Accuracy and nonlinearity: no change here either.", size=14, valign="top",
         runs=[[{"text": "Synthetic tasks", "bold": True}],
               [{"text": "Sharing wins: SW2 0.091 vs 0.111 (Ring8), 0.064 vs 0.073 (Product16)."}],
               [{"text": "Accuracy and nonlinearity: no change here either."}]])],
    ("Two leads: ", "sharing on symmetric data (Part 2), and the linear factors left without q (Part 3)."),
    "Here is the answer of all four axes in one chart, each against the one-step Euler block. A higher order changes "
    "nothing, and removing the nonlinearity changes nothing either. A diagonal operator helps, but only because it "
    "frees parameters for a wider block. Sharing one operator hurts on images, yet on both synthetic tasks it wins. "
    "That leaves two leads: why sharing helps on symmetric data, and why the linear factors that remain without the "
    "nonlinearity still train well.", "Part 1"))

slides.append(frame(
    "ring8", "PART 2 · SHARING AND SYMMETRY", "On Ring8, the error is symmetry breaking",
    "Ring8 is rotation-symmetric: where does the generation error come from, and does sharing help with it?",
    [image("figures/ring8-samples.png", 0.5, 1.5, h=2.95),
     image("charts/png/c8.png", 3.95, 1.55, w=4.6),
     text(3.95, 4.15, 5.55, 0.3, "Sharing is lower in equivariance error at only 11 of 16 checkpoints (13 needed).",
          size=12, color=C["gray"])],
    ("Symmetry breaking, common to every model, limits Ring8; ", "sharing does not fix it."),
    "On Ring8 the target is symmetric under rotation by 45 degrees. Late in training the models fit the field better "
    "but break this symmetry more, and the modes become unbalanced. Averaging the field over the eight rotations "
    "repairs most of the error, and it does so for every model, ODE or not. Sharing the operator does not create an "
    "equivariance bias: it is lower in rotation error at only 11 of 16 checkpoints, and projection removes its lead.",
    "Part 2"))

slides.append(frame(
    "factors", "PART 3 · WHAT THE ODE LEAVES", "The linear factors enlarge the training step",
    "Without q the block is W_out (I+P2) σ((I+P1) W_in x): a plain MLP after merging. Why does it train better?",
    [image("charts/png/rate.png", 0.5, 1.5, h=2.95),
     image("charts/png/kappa.png", 4.55, 1.5, h=2.95),
     box(7.95, 1.6, 1.55, 2.75, "Effective step ×3\nshape, not learning", size=14, align="center",
         runs=[[{"text": "Effective step", "bold": True}], [{"text": "×3", "bold": True, "color": C["accent"]}],
               [{"text": "random gradients give the same gain"}]])],
    ("Same function class, ", "a larger effective step: FID improves in the order N1, R1, N1i-4x, R1-4x."),
    "Without the nonlinearity, each ODE step is a matrix I plus P, so the block is a product of matrices that merges "
    "exactly into a plain MLP after training. Yet it trains better than the same MLP trained directly. The factors "
    "precondition the gradient: one update moves the output about three times as far, and random gradients give the "
    "same gain, so this comes from the matrix shapes. Raising the plain MLP's rate closes most of the gap, and at "
    "equal rate the factors still lead.", "Part 3"))

slides.append(frame(
    "scheme", "PART 3 · WHAT THE ODE LEAVES", "Our scheme: train factored, deploy a plain MLP",
    "Same recipe, epochs, seed and evaluation as SwiGLU; the same training parameters per block.",
    [image("charts/png/scheme-diagram.png", 0.5, 1.5, w=5.2),
     image("charts/png/compare.png", 0.5, 2.8, w=3.6),
     box(6.25, 1.5, 3.25, 0.82, "−26.5%\ninference parameters", size=14, align="center",
         runs=[[{"text": "−26.5%", "bold": True, "color": C["accent"]}], [{"text": "inference parameters"}]]),
     box(6.25, 2.47, 3.25, 0.82, "−60.9%\nFFN MACs per token", size=14, align="center",
         runs=[[{"text": "−60.9%", "bold": True, "color": C["accent"]}], [{"text": "FFN MACs per token"}]]),
     box(6.25, 3.44, 3.25, 0.82, "24.234 vs 24.304\nFID-50K: matches SwiGLU", size=14, align="center",
         runs=[[{"text": "24.234 vs 24.304", "bold": True, "color": C["accent"]}], [{"text": "FID-50K: matches SwiGLU"}]])],
    ("An ODE-derived MLP that ", "matches SwiGLU with a quarter fewer inference parameters."),
    "This gives a simple scheme. Train the block with its linear factors, at four times the FFN learning rate, then "
    "merge them into a plain MLP. The comparison with SwiGLU is fair: the same recipe, epochs, seed and evaluation, "
    "and the same number of training parameters per block. The deployed model has 26.5 percent fewer inference "
    "parameters and 61 percent fewer FFN operations per token, and it matches SwiGLU's FID.", "Part 3"))

conclusion = dict(full["conclusion"])
slides.append(conclusion)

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
