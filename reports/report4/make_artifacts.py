"""Build Report 4's tables, figures and evidence binding from committed results.

Reads only files already in the repository. It loads no model and runs no
training, sampling or metric. Usage, from anywhere:

    python3 reports/report4/make_artifacts.py
"""
from __future__ import annotations

import json
from itertools import zip_longest
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from report_data import (HERE, MODELS, PROP, ROOT, USED, fold_pairs, groups, image_scores,
                         ladder, matches, rate_grid, read, sha, tuned_ratios)

DATA = HERE / "data"
FIGS = HERE / "figures"

SOURCES = {
    "late_scores": "docs/report4/late-checkpoints/results.csv",
    "late_decision": "docs/report4/late-checkpoints/decision.json",
    "sharing_decision": "docs/report4/sharing-equivariance/decision.json",
    "sharing_late_decision": "docs/report4/sharing-late/decision.json",
    "equal_compute": "docs/report4/equal-compute/results.json",
}


def fmt(x: float, sign: bool = False) -> str:
    if x != 0 and abs(x) < 0.0005:  # rounding would hide the value: scientific notation
        m, e = f"{x:.1e}".split("e")
        return f"${'+' if sign and x > 0 else ''}{m}\\times10^{{{int(e)}}}$"
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("-", "$-$")


def sharing_table(dec: dict, followup: dict) -> str:
    d = dec["decision"]
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{lcrrrrrr}",
        r"\toprule",
        r"Comparator & Q1 (of 16) & $D_o$ & $D_p$ & W25 & W50 & G30 & Combined \\",
        r"\midrule",
    ]
    names = {"Stage": "Independent stages", "Stage0": "Zero-sum stages", "FreeISRU": "Free ISRU", "SwiGLU": "SwiGLU"}
    for k in ("Stage", "Stage0", "FreeISRU", "SwiGLU"):
        r = d[k]
        q1 = f"{r['q1']['verdict']} ({r['q1']['shared_lower']})"
        m, p = r["q3_mass"]["advantage"], r["q3_placement"]["advantage"]
        comb = ("not supported" if "not supported" in r["combined_mass"]
                else "W: one route; G: open")
        lines.append(
            f"{names[k]} & {q1} & {fmt(r['q2']['d_o'], True)} & {fmt(r['q2']['d_p'], True)} & "
            f"{fmt(m['W25'], True)} & {fmt(m['W50'], True)} & {fmt(p['G30'], True)} & {comb} \\\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Registered decision for the sharing question, Shared against each comparator. "
        r"Q1 needs Shared lower on average and at \ev{sharing-threshold}{13} or more of \ev{checkpoints}{16} checkpoints. $D_o$/$D_p$: comparator minus Shared "
        r"pooled SW2 at \ev{sharing-end}{20k} on original and projected fields. Q3 entries give that endpoint advantage on each law.}",
        r"\label{tab:sharing}",
        r"\end{table}", "",
    ]
    lines += [
        r"{\small W25 and W50 shift mode weights. G30 moves the modes. The zero-sum stages",
        r"have independent offsets with fixed mean. SwiGLU used Muon, so its comparison",
        r"also changes the optimizer. Its placement result falls outside the decision table.}",
        "",
        r"\begin{table}[H]\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrll}",
        r"\toprule",
        r"Comparator & Ring8 & W25 & W50 & G30 & Mass breaking & Placement breaking \\",
        r"\midrule",
    ]
    for key, name in names.items():
        result = followup["decision"][key]
        gaps = [fmt(result["advantage"][law], sign=True) for law in ("Ring8", "W25", "W50", "G30")]
        lines.append(" & ".join([name, *gaps, result["mass"], result["placement"]]) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Registered odd-checkpoint follow-up. $A_{\rm med}$ is the comparator's median "
        r"original-field SW2 minus Shared's median at \ev{odd-first}{15k}, \ev{odd-middle}{17k} and \ev{odd-last}{19k}. Positive values favor Shared. H is the symmetry hypothesis.}",
        r"\label{tab:sharing-late}",
        r"\end{table}", "",
    ]
    return "\n".join(lines)


def compute_table(ec: dict) -> str:
    names = {"state_midpoint4": "Four-step midpoint", "free_isru": "Free ISRU",
             "swiglu64": "SwiGLU", "swiglu192": "SwiGLU",
             "midpoint4_train_midpoint2_sample": "Midpoint, two steps at sampling"}
    by = {}
    for r in ec["rows"]:
        fam = "swiglu" if r["family"].startswith("swiglu") else r["family"]
        by.setdefault(fam, {})[r["dataset"]] = r
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & Ring8 SW2 & Ring8 updates & Product16 SW2 & Product16 updates \\",
        r"\midrule",
    ]
    for fam in ("state_midpoint4", "midpoint4_train_midpoint2_sample", "free_isru", "swiglu"):
        a, b = by[fam]["gmm_ring8_2d"], by[fam]["rotated_product_bimodal_16d"]
        lines.append(
            f"{names.get(fam, 'SwiGLU')} & {fmt(a['pooled_sw2'])} & {a['steps']:,} & "
            f"{fmt(b['pooled_sw2'])} & {b['steps']:,} \\\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Pooled confirmation SW2 at matched cumulative floating-point operations "
        r"(\ev{compute-samples}{32,768} samples per task, \ev{compute-heun}{128} Heun steps, seed \ev{compute-seed}{0}). Ordinary models keep their original widths and optimizers.}",
        r"\label{tab:compute}",
        r"\end{table}", "",
    ]
    return "\n".join(lines)


def late_table() -> str:
    models = ("state_midpoint4", "free_isru", "swiglu64")
    scores = {name: [] for name in models}
    for row in read(SOURCES["late_scores"]):
        scores[row["model"]].append((int(row["step"]), float(row["pooled_sw2"])))
    decision = read(SOURCES["late_decision"])["decision"]
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"\multicolumn{2}{c}{Four-step midpoint} & \multicolumn{2}{c}{Free ISRU} & \multicolumn{2}{c}{SwiGLU64} \\",
        r"\cmidrule(lr){1-2}\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        " & ".join(["Update", "Pooled SW2"] * 3) + r" \\",
        r"\midrule",
    ]
    for triplet in zip_longest(*(sorted(scores[m]) for m in models)):
        cells = []
        for pair in triplet:
            cells.extend([f"{pair[0]:,}", fmt(pair[1])] if pair else ["", ""])
        lines.append(" & ".join(cells) + r" \\")
    labels = ["Verdict", *(decision[m]["verdict"].capitalize() for m in models[1:])]
    lines += [r"\midrule", " & ".join(r"\multicolumn{2}{c}{" + v + "}" for v in labels) + r" \\",
              r"\bottomrule", r"\end{tabular}",
        r"\caption{Late Ring8 checkpoints on the equal-compute trajectories. The last row gives "
        r"the verdict on the midpoint model's lead against each control.}",
        r"\label{tab:late}",
        r"\end{table}", "",
    ]
    return "\n".join(lines)


def table(label, caption, header, rows, columns):
    lines = [r"\begin{table}[H]\centering\small",
             rf"\begin{{tabular}}{{{columns}}}\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" if row else r"\addlinespace"
              for row in rows]
    return "\n".join([*lines, r"\bottomrule\end{tabular}",
                      rf"\caption{{{caption}}}\label{{tab:{label}}}", r"\end{table}", ""])


def image_tables(scores):
    rows = []
    for model, description in MODELS.items():
        cells = [fmt(scores[e][model]) if model in scores[e] else "---" for e in [100, 160]]
        if model in scores[160]:
            cells[1] = rf"\ev{{{model}-160}}{{{cells[1]}}}"
        rows.append([model, description, *cells])
    image = table("all-images", r"FID50k for every trained image model. A dash marks an unmeasured score. "
                  r"Suffixes in the model names multiply only the FFN learning rate "
                  r"(base rate $\ev{base-rate}{5\times10^{-5}}$).", ["Model", "FFN", "Epoch 100", "Epoch 160"],
                  rows, "llrr")
    controls = []
    for model, reference in [("N1", "R1"), ("N1i", "R1"), ("N1i-2x", "R1"),
                             ("N1i-4x", "R1"), ("S4", "native"), ("R1-4x", "N1i-4x"),
                             ("N2", "native"), ("K1-4x", "N1i-4x"), ("K1-4x", "R1-4x")]:
        deltas = [fmt(scores[e][model] - scores[e][reference], True) if model in scores[e]
                  and reference in scores[e] else "---" for e in [80, 100, 120, 140, 160]]
        if model in ("K1-4x", "R1-4x"):
            for i, e in enumerate((80, 100, 120, 140, 160)):
                if e > 100 or reference == "R1-4x":
                    value = scores[e][model] - scores[e][reference]
                    deltas[i] = rf"$\ev{{{model}-minus-{reference}-{e}}}{{{value:+.3f}}}$"
        controls.append([model, reference, *deltas])
    rates = table("lr", "Training controls. Each entry is the arm's FID50k minus its "
                  "reference at the same epoch. Negative values favor the arm.",
                  ["Arm", "Reference", "80", "100", "120", "140", "160"], controls, "llrrrrr")
    return image, rates


def fold_table():
    scans = matches(read(PROP + "geometry.csv"), experiment="E3", scope="flow", epoch="160")
    rows = []
    for model in ("K1", "M4", "W1", "W2"):
        block = matches(scans, model=model)
        folded = sum(int(r["negative_step_tokens"]) > 0 for r in block)
        rows.append([model, "160", str(folded), str(len(block))])
    fast = fold_pairs()[100]["k14x"]
    rows.append(["K1-4x", "100", str(fast["flows"]), str(fast["total"])])
    return table("geometry", "A map counts as folded if any sampled step determinant is negative. "
                 "A zero count leaves untested inputs open. The higher-rate scan ended at its screen.",
                 ["Model", "Epoch", "Folded maps", "Maps tested"], rows, "lrrr")


def ratio_table():
    ratios = tuned_ratios(rate_grid())
    sweep = ladder()
    steps = max(n for _, _, n in sweep)
    rows = []
    for model, label in [("euler1", "Euler"), ("midpoint4", "Midpoint")]:
        trained = int(model[-1])
        start, end = (sweep["Ring8", model, n][0] for n in (trained, steps))
        if model == "euler1":
            effect = f"{start:.3f}" + r" $\to$ " + f"{end:.3f}"
        else:
            if abs(end / start - 1) > .10:
                raise ValueError("Ring8 midpoint exceeds the registered refinement tolerance")
            effect = r"Within 10\% of trained-depth SW2"
        rows.append([label, rf"$ {trained}\to {steps}$", effect])
    rows.extend([[], ["Task", "Winner on selection", "Winner on confirmation"]])
    rows.extend([task, fmt(ratios[task, "selection"]), fmt(ratios[task, "confirmation"])]
                for task in ("Ring8", "Product16"))
    return table("ratios", "Top: Ring8 SW2 change at fixed weights, relative to the training depth. "
                 "Bottom: confirmation SW2 of the best ODE divided by that of the best ordinary model. "
                 "The columns give the stream used to choose each family winner; S-N1 and S-R1 are excluded.",
                 ["Ring8 solver", "Trained to refined depth", "Effect on median SW2"], rows, "lrr")


TASKS = ["Ring8", "Product16"]
SOLVERS = {"euler1": "Euler 1", "midpoint1": "Midpoint 1", "midpoint2": "Midpoint 2",
           "midpoint4": "Midpoint 4", "midpoint8": "Midpoint 8"}


def synthetic_tables():
    sweep, grid = ladder(), rate_grid()
    solver_rows, rate_rows = [], []
    depths = sorted({n for _, _, n in sweep})
    factors = sorted({m for _, _, m in grid})
    for task in TASKS:
        if solver_rows:
            solver_rows.append([])
            rate_rows.append([])
        for i, (train, label) in enumerate(SOLVERS.items()):
            cells = []
            for n in depths:
                cell = fmt(sweep[task, train, n][0])
                cells.append(r"\textbf{" + cell + "}" if n == int(train[-1]) else cell)
            solver_rows.append([task if i == 0 else "", label, *cells])
        for i, (name, label) in enumerate([("S-N1", "S-N1"), ("S-R1", "S-R1"), ("midpoint4", "Midpoint 4"),
                                           ("euler1", "Euler 1"), ("linear", "Linear"), ("plain", "Plain"),
                                           ("swiglu64", "SwiGLU")]):
            best = min(factors, key=lambda m: grid[task, name, m]["selection"])
            values = [fmt(grid[task, name, m]["confirmation"]) for m in factors]
            values[factors.index(best)] = r"\textbf{" + values[factors.index(best)] + "}"
            rate_rows.append([task if i == 0 else "", label, *values])
    sol = table("ladder", r"S1. Median pooled SW2 at the \ev{ladder-first}{16k}, \ev{ladder-middle}{18k} and \ev{ladder-last}{20k} checkpoints, by training solver and inference step count. "
                "Bold marks the trained depth. Euler-trained models use Euler throughout. "
                "The midpoint models use midpoint throughout.", ["Task", "Training", *map(str, depths)],
                solver_rows, "llrrrrrr")
    grid_table = table("grid", "S2b. Confirmation SW2 at each learning-rate multiplier. "
                       "Bold marks the rate chosen on the selection stream for each model. "
                       "Scores use the same checkpoints as the solver table.",
                       ["Task", "Model", *[f"{m:g}" for m in factors]], rate_rows, "llrrrrrrrr")
    return sol + "\n" + grid_table


STYLES = {"native": ("#222222", "o", "-"), "N1": ("#a45f12", "s", "--"),
          "R1": ("#027d77", "^", "-."), "N1i-4x": ("#8a5a97", "o", ":"),
          "K1": ("#28679e", "s", "--"), "K1-4x": ("#b65318", "D", "-"),
          "R1-4x": ("#027d77", "^", "-."), "S4": ("#8a5a97", "v", ":"),
          "W2": ("#28679e", "^", "-"), "T2": ("#28679e", "v", ":"),
          "W3": ("#027d77", "s", "--"), "T": ("#bc6a1d", "D", "-."),
          "G2": ("#8a5a97", "s", "--"), "Gexp": ("#b65318", "^", "-.")}


def axis_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.6, color="#dedede")
    ax.set_axisbelow(True)
    ax.set_xlabel("Training epoch")


def controls_plot(scores, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42})
    layout = dict(layout="constrained")
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 3.9), sharex=True, sharey=True, **layout)
    panels = [("Linear factors", ["native", "N1", "R1", "N1i-4x"]),
              ("Nonlinear response", ["K1", "R1-4x", "K1-4x", "N1i-4x"]),
              ("Operator restrictions", ["native", "W2", "T2", "W3", "T"]),
              ("Gated FFNs", ["native", "S4", "G2", "Gexp"])]
    for ax, (name, series) in zip(axes.flat, panels):
        for model in series:
            epochs = [e for e, vals in scores.items() if e >= 80 and model in vals]
            color, marker, style = STYLES[model]
            ax.plot(epochs, [scores[e][model] for e in epochs], color=color, marker=marker,
                    ls=style, ms=4, lw=1.3, label=model)
        axis_style(ax)
        ax.set_title(name, loc="left", fontsize=10, fontweight="bold")
        ax.set_xticks([80, 100, 120, 140, 160])
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2, columnspacing=.6, handlelength=1.5)
        ax.set_ylim(21, 62)
    for ax in axes[:, 0]:
        ax.set_ylabel("FID50k")
    for ax in axes[0]:
        ax.set_xlabel("")
    finish(fig, out, "celeba-fid")
    if out is not None:
        fig.savefig(out / "celeba-fid.png", dpi=200)


BLUE, TEAL, ORANGE, PURPLE, DARK = "#2d6492", "#007e78", "#b55b21", "#80508d", "#363e47"
COLORS = [BLUE, ORANGE, TEAL, PURPLE, "#ad7d18", DARK, "#a54160"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
EXAMPLES = "docs/report4/report4-figures/"


def finish(fig, out, name):
    fig.savefig(out / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def chart(ax, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=.55, color="#dce1e6")
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)


def rank_plot(scores, out):
    final = scores[160]
    names = sorted(final, key=final.get)
    families = {"Gated (SwiGLU family)": ["native", "G2", "R4"],
                "ODE": ["K1", "K1-4x", "K8", "M4", "W1", "W2", "W3"],
                "Linear factors / MLP": ["T", "R1", "R1-4x", "N1", "N1i-4x"]}
    palette = {k: c for c, members in zip([DARK, BLUE, TEAL], families.values()) for k in members}
    assert set(palette) == set(names)
    fig, ax = plt.subplots(figsize=(7.45, 4.18), layout="constrained")
    vals = [final[n] for n in names]
    bars = ax.barh(names, vals, color=[palette[n] for n in names], height=.75)
    for bar, value in zip(bars, vals):
        ax.text(33.8, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                va="center", ha="right", fontsize=8.5)
    ax.invert_yaxis()
    margin = read("docs/celeba128-k1-4x-20261203/results.json")["decision"]["margin"]
    ax.axvline(final["native"], ls="--", lw=1.1, color="#111111")
    ax.axvline(final["native"] + margin, ls=":", lw=1.6, color="#111111")
    ax.set(xlim=(0, 35), xlabel="FID50k at the final epoch (lower is better)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=color, label=label) for color, label in
                       zip([DARK, BLUE, TEAL], families)], loc="upper center",
              bbox_to_anchor=(.49, 1.115), ncol=3, frameon=False, fontsize=9)
    finish(fig, out, "rank")


def rate_plot(scores, out):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.45, 2.45), layout="constrained")
    for family, arms, color in [("Plain MLP", ["N1", "N1i-4x"], ORANGE),
                                ("Linear factors", ["R1", "R1-4x"], TEAL)]:
        plain = family == "Plain MLP"
        left.plot([1, 4], [scores[160][m] for m in arms], marker="o", color=color,
                  linestyle="none" if plain else "-", label=family)
        if plain:
            for rate, model, offset, align in [(1, "N1", 5, "left"), (4, "N1i-4x", -5, "right")]:
                left.annotate(model, (rate, scores[160][model]), xytext=(offset, 5),
                              textcoords="offset points", ha=align, color=ORANGE, fontsize=8)
        for i, model in enumerate(arms):
            epochs = [e for e in scores if model in scores[e]]
            right.plot(epochs, [scores[e][model] for e in epochs], color=color,
                       ls="--" if i else "-", marker="s" if i else "o", ms=3.5, label=model)
    left.set(xticks=[1, 4], xticklabels=["Base", "4×"], xlabel="Nominal FFN learning rate")
    left.margins(y=.17)
    left.legend(frameon=False, loc="upper right")
    right.set(xlabel="Training epoch", yscale="log", xticks=[20, 60, 100, 140, 160])
    right.yaxis.set_minor_formatter(NullFormatter())
    right.set_yticks([25, 50, 100, 200, 400], labels=["25", "50", "100", "200", "400"])
    right.legend(frameon=False, fontsize=8, ncol=2)
    chart(left, "Epoch-160 FID50k")
    chart(right, "FID50k (log scale)")
    finish(fig, out, "rate")


def folds_plot(out):
    pairs = fold_pairs()
    scan = [r for r in read(PROP + "geometry.csv") if
            (r["experiment"], r["scope"], r["model"]) == ("E3", "flow", "K1")]
    base = {int(e): dict(flows=sum(int(r["negative_step_tokens"]) > 0 for r in rows),
                         norm=median(float(r["norm"]) for r in rows))
            for (e,), rows in groups(scan, "epoch").items()}
    for e in pairs:
        assert all(base[e][k] == pairs[e]["k1"][k] for k in ("flows", "norm"))
    fig = plt.figure(figsize=(7.45, 3.35), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2.7, 1])
    for i, (metric, label) in enumerate([("flows", "Maps with a fold"), ("norm", "Median operator norm")]):
        ax = fig.add_subplot(grid[0, i])
        for name, series, c, style, marker in [("K1", base, BLUE, "-", "o"),
                ("K1-4x", {e: pair["k14x"] for e, pair in pairs.items()}, ORANGE, "--", "s")]:
            es = sorted(series)
            ax.plot(es, [series[e][metric] for e in es], color=c, ls=style, marker=marker, ms=4, label=name)
        ax.set(xlabel="Training epoch", xticks=[0, 40, 80, 120, 160])
        if metric == "flows":
            ax.set_yticks([0, 6, 12, 18, 24])
        chart(ax, label)
        ax.legend(frameon=False, fontsize=8)
    ax = fig.add_subplot(grid[1, :])
    rows = sorted((r for r in scan if r["epoch"] == "160"), key=lambda r: (int(r["flow"]), int(r["block"])))
    counts = np.array([int(r["negative_step_tokens"]) for r in rows]).reshape(2, 12)
    assert [(int(r["flow"]), int(r["block"])) for r in rows] == [(f,b) for f in [1,2] for b in range(12)]
    ax.imshow(counts > 0, cmap=ListedColormap(["#eff2f4", BLUE]), vmin=0, vmax=1, aspect="auto")
    for (f, b), value in np.ndenumerate(counts):
        ax.text(b, f, str(value), va="center", ha="center", color="white" if value else DARK, fontsize=8)
    ax.set(yticks=[0, 1], yticklabels=["First map", "Second map"], xticks=range(12),
           xlabel="K1 block index at epoch 160")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    finish(fig, out, "folded-flows")


def solver_plot(out):
    meta = read(EXAMPLES + "ring-examples.json")
    path = ROOT / EXAMPLES / "ring-examples.csv"
    assert sha(path) == meta["csv_sha256"]
    fig = plt.figure(figsize=(7.45, 3.75), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 2.5])
    records = read(EXAMPLES + "ring-examples.csv")
    for idx, row in enumerate(meta["rows"]):
        ax = fig.add_subplot(grid[idx // 2, idx % 2])
        pts = np.array([[r[row["key"] + "_x"], r[row["key"] + "_y"]] for r in records], dtype=np.float32)
        ax.scatter(*pts.T, s=.8, color=BLUE if idx < 2 else TEAL, rasterized=True, linewidths=0)
        ax.set(xlim=(-4, 4), ylim=(-4, 4), aspect="equal", xticks=[-4, 0, 4], yticks=[-4, 0, 4])
        ax.tick_params(length=2, labelsize=7, pad=1)
        solver = "Euler 1" if idx < 2 else "Midpoint 4"
        unit = "step" if row["depth"] == 1 else "steps"
        ax.set_title(f"{solver} at {row['depth']} {unit}", fontsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#d3d8dc")
    sweep = ladder()
    for i, task in enumerate(TASKS):
        ax = fig.add_subplot(grid[i, 2])
        for j, (cell, label) in enumerate(SOLVERS.items()):
            depths = sorted(n for t, c, n in sweep if t == task and c == cell)
            ax.plot(depths, [sweep[task, cell, n][0] for n in depths], marker=MARKERS[j], color=COLORS[j],
                    ms=3, lw=1.15, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(depths, labels=depths)
        ax.set_title(task, loc="left", fontsize=10, fontweight="bold")
        chart(ax, "Median SW2")
        if i == 1:
            ax.set_xlabel("Hidden steps at inference")
            fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=5,
                       frameon=False, fontsize=8, handlelength=1.5)
    finish(fig, out, "solver")


def sharing_plot(out):
    all_rows = read("docs/report4/sharing-equivariance/results.csv")
    rows = [r for r in all_rows if r["law"] == "Ring8"]
    names = {"state_midpoint4": "Shared", "stage_operator_midpoint4": "Independent",
             "contrast_operator_midpoint4": "Zero-sum", "free_isru": "Free ISRU", "swiglu64": "SwiGLU"}
    fig = plt.figure(figsize=(7.45, 3.73), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.8, 1], width_ratios=[1.1, 1])
    left, right, broken = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    for idx, name in enumerate(["state_midpoint4", "stage_operator_midpoint4", "swiglu64"]):
        tail = sorted((r for r in rows if r["model"] == name and int(r["step"]) >= 5000), key=lambda r: int(r["step"]))
        left.plot([int(r["step"]) / 1000 for r in tail], [float(r["model_asymmetry"]) for r in tail],
                  color=COLORS[idx], marker=MARKERS[idx], ms=3, label=names[name])
    left.set(xlabel="Training updates (thousands)", xticks=[5, 10, 15, 20])
    chart(left, "Rotation error")
    left.legend(frameon=False, fontsize=8)
    for idx, model in enumerate(names):
        r, = (r for r in rows if r["model"] == model and r["step"] == "20000")
        a, b = (float(r[k + "_pooled_sw2"]) for k in ("original", "projected"))
        right.plot([a, b], [idx, idx], color="#aaa", zorder=1)
        for val, color, marker in [(a, ORANGE, "o"), (b, TEAL, "D")]:
            right.scatter(val, idx, color=color, marker=marker, s=25)
    right.set(yticks=range(len(names)), yticklabels=names.values(), xlabel="Endpoint SW2")
    right.invert_yaxis()
    right.legend(handles=[Line2D([], [], color=c, marker=m, ls="", label=n) for c,m,n in
                          [(ORANGE,"o","Original"),(TEAL,"D","Projected")]], frameon=False,
                 loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=2, fontsize=8)
    chart(right)
    laws = ["Ring8", "W25", "W50", "G30"]
    endpoints = {(r["law"], r["model"]): float(r["original_pooled_sw2"]) for r in all_rows if r["step"] == "20000"}
    gaps = [endpoints[law, "state_midpoint4"] - endpoints[law, "stage_operator_midpoint4"] for law in laws]
    broken.bar(laws, gaps, width=.4, color=BLUE)
    broken.axhline(0, color=DARK, linewidth=.8)
    broken.set(xticks=range(4), xticklabels=["Ring8 (symmetric)", "W25 (unequal mass)",
                                            "W50 (more unequal)", "G30 (shifted angles)"],
               yticks=[-.02, -.01, 0, .01], ylim=(-.027, .013))
    chart(broken, "SW2 difference")
    broken.set_title("Shared minus independent at 20k updates", fontsize=9.5, loc="left")
    finish(fig, out, "sharing")


def grid_plot(out):
    grid = rate_grid()
    labels = {"midpoint4": "Midpoint 4", "euler1": "Euler 1", "swiglu64": "SwiGLU",
              "plain": "Plain MLP", "linear": "Residual linear", "S-N1": "S-N1", "S-R1": "S-R1"}
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.15), layout="constrained")
    for ax, task in zip(axes, TASKS):
        for j, (cell, name) in enumerate(labels.items()):
            factors = sorted(m for t,c,m in grid if (t,c) == (task,cell))
            scores = [grid[task, cell, m]["confirmation"] for m in factors]
            ax.plot(factors, scores, marker=MARKERS[j], color=COLORS[j], ms=3.5,
                    ls="--" if cell.startswith("S-") else "-", lw=1.2, label=name)
            best = min(factors, key=lambda m: grid[task, cell, m]["selection"])
            ax.scatter(best, grid[task,cell,best]["confirmation"], s=58, facecolor="none", edgecolor=COLORS[j])
        ax.set_xscale("log", base=2)
        ax.set_xticks(factors, labels=[f"{m:g}" for m in factors], rotation=35)
        ax.set(xlabel="Learning-rate multiplier", title=task)
        chart(ax, "Confirmation SW2")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False, fontsize=8)
    finish(fig, out, "rate-grid")


def faces_plot(out):
    receipt = read(EXAMPLES + "celeba-examples.json")
    fig, axes = plt.subplots(len(receipt["rows"]), 1, figsize=(7.45, 3.65), layout="constrained")
    for ax, row in zip(axes, receipt["rows"]):
        path = ROOT / EXAMPLES / row["strip"]
        USED.add(EXAMPLES + row["strip"])
        assert sha(path) == row["strip_sha256"]
        ax.imshow(plt.imread(path), interpolation="nearest")
        ax.set(xticks=[], yticks=[], ylabel=row["model"])
        ax.yaxis.label.set(rotation=0, ha="right", va="center")
        ax.spines[:].set_visible(False)
    finish(fig, out, "faces")


def figures(scores, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42})
    controls_plot(scores, out)
    rank_plot(scores, out)
    rate_plot(scores, out)
    folds_plot(out)
    solver_plot(out)
    sharing_plot(out)
    grid_plot(out)
    faces_plot(out)


def main():
    scores = image_scores()
    image, controls = image_tables(scores)
    (DATA / "celeba-tables.tex").write_text(image)
    (DATA / "lr-table.tex").write_text(controls)
    (DATA / "folds-table.tex").write_text(fold_table())
    (DATA / "ratios-table.tex").write_text(ratio_table())
    # Detailed repository tables remain available outside the page-limited report.
    (DATA / "synthetic-tables.tex").write_text(synthetic_tables())
    (DATA / "sharing-table.tex").write_text(sharing_table(read(SOURCES["sharing_decision"]),
                                                          read(SOURCES["sharing_late_decision"])))
    (DATA / "compute-table.tex").write_text(compute_table(read(SOURCES["equal_compute"])) + "\n" + late_table())
    figures(scores, FIGS)
    evidence = {"sources": {path: sha(ROOT / path) for path in sorted(USED)}, "celeba_fid": scores}
    (DATA / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
