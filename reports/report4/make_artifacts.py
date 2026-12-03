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

from report_data import (HERE, MODELS, PROP, ROOT, USED, fold_pairs, groups, image_scores,
                         ladder, rate_grid, read, sha)

DATA = HERE / "data"
FIGS = HERE / "figures"

SOURCES = {
    "tied": "docs/report4/tied-residual/trained-results.json",
    "reduced": "docs/report4/reduced-state/results.json",
    "bounded": "docs/report4/midpoint-refresh/archived-confirmation.json",
    "readout": "docs/report4/midpoint-refresh/same-readout-swiglu.json",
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
        r"\caption{Registered decision for the sharing question, Shared against each comparator. "
        r"Q1 needs Shared lower at 13 or more of 16 checkpoints. $D_o$/$D_p$: comparator minus Shared "
        r"pooled SW2 at 20k on original/C8-projected fields. Q3 entries are the 20k advantage on each law.}",
        r"\label{tab:sharing}",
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
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    lines += [
        r"{\small W25 and W50 shift mode weights. G30 moves the modes. The zero-sum stages",
        r"have independent offsets with fixed mean. SwiGLU used Muon, so its comparison",
        r"also changes the optimizer. Its placement result falls outside the decision table. H is the symmetry hypothesis.}",
        "",
        r"\begin{table}[H]\centering\small",
        r"\caption{Registered odd-checkpoint follow-up. $A_{\rm med}$ is the comparator's median "
        r"original-field SW2 minus Shared's median at 15k, 17k and 19k. Positive values favor Shared.}",
        r"\label{tab:sharing-late}",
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
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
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
        r"\caption{Pooled confirmation SW2 at matched cumulative training FLOPs "
        r"(32,768 samples per task, Heun128, seed 0). Ordinary models keep their original widths and optimizers.}",
        r"\label{tab:compute}",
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
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def late_table() -> str:
    models = ("state_midpoint4", "free_isru", "swiglu64")
    scores = {name: [] for name in models}
    for row in read(SOURCES["late_scores"]):
        scores[row["model"]].append((int(row["step"]), float(row["pooled_sw2"])))
    decision = read(SOURCES["late_decision"])["decision"]
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Late Ring8 checkpoints on the equal-compute trajectories. The last row gives "
        r"the verdict on the midpoint model's lead against each control.}",
        r"\label{tab:late}",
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
              r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def control_table() -> str:
    def load(key):
        return read(SOURCES[key])

    tied = load("tied")["models"]
    reduced = load("reduced")["rows"]
    bounded, readout = load("bounded"), load("readout")
    lines = [r"\begin{table}[H]\centering\small",
             r"\caption{Confirmation SW2 for the solver and readout controls. The tied Euler and four-step midpoint models use the same number of matrix calls. The last two columns use the same bounded readout.}",
             r"\label{tab:controls}",
             r"\begin{tabular}{lrrrrr}\toprule",
             r"Task & Euler (8) & Midpoint (4) & Midpoint (2) & Midpoint + readout & SwiGLU + readout \\",
             r"\midrule"]
    for ds, label in (("gmm_ring8_2d", "Ring8"), ("rotated_product_bimodal_16d", "Product16")):
        def score(rows, family):
            return next(r for r in rows if r["dataset"] == ds and r["family"] == family)
        values = [score(tied, family)["pooled_sw2"] for family in ("tied_euler8", "state_midpoint4")]
        values += [score(reduced, "state_midpoint2")["scores"]["confirmation"]["matched"]["pooled_sw2"],
                   score(bounded, "bounded_odd_state_midpoint4")["pooled_sw2"],
                   next(r["confirmation_sw2"] for r in readout if r["dataset"] == ds)]
        lines.append(" & ".join([label, *map(fmt, values)]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def table(label, caption, header, rows, columns):
    lines = [r"\begin{table}[H]\centering\small",
             rf"\caption{{{caption}}}\label{{tab:{label}}}",
             rf"\begin{{tabular}}{{{columns}}}\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" if row else r"\addlinespace"
              for row in rows]
    return "\n".join([*lines, r"\bottomrule\end{tabular}\end{table}", ""])


def image_tables(scores):
    rows = []
    for model, description in MODELS.items():
        cells = [fmt(scores[e][model]) if model in scores[e] else "---" for e in [100, 160]]
        rows.append([model, description, *cells])
    image = table("all-images", "FID50k for every trained image model at the screen and final comparison. "
                  "A dash means no measured FID at that epoch.", ["Model", "FFN", "Epoch 100", "Epoch 160"],
                  rows, "llrr")
    controls = []
    for model, reference in [("N1", "R1"), ("N1i", "R1"), ("N1i-2x", "R1"),
                             ("N1i-4x", "R1"), ("S4", "native"), ("R1-4x", "N1i-4x"),
                             ("N2", "native"), ("K1-4x", "N1i-4x")]:
        deltas = [fmt(scores[e][model] - scores[e][reference], True) if model in scores[e]
                  and reference in scores[e] else "---" for e in [80, 100, 120, 140, 160]]
        controls.append([model, reference, *deltas])
    return image + "\n" + table("lr", "Training controls. Each entry is the arm's FID50k minus its "
                                "reference at the same epoch. Negative values favor the arm.",
                                ["Arm", "Reference", "80", "100", "120", "140", "160"], controls, "llrrrrr")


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
    sol = table("ladder", "S1. Median pooled SW2 by training solver and inference step count. "
                "Bold marks the trained depth. Euler-trained models use Euler throughout. "
                "The midpoint models use midpoint throughout.", ["Task", "Training", *map(str, depths)],
                solver_rows, "llrrrrrr")
    grid_table = table("grid", "S2b. Confirmation SW2 at each learning-rate multiplier. "
                       "Bold marks the rate chosen on the selection stream for each model. "
                       "Both tables take the median over the 16k, 18k and 20k checkpoints.",
                       ["Task", "Model", *[f"{m:g}" for m in factors]], rate_rows, "llrrrrrrrr")
    return sol + "\n" + grid_table + r"""
{\small Plain and Linear are the ordinary MLP and its residual-linear version. The separate
synthetic shell controls S-N1 and S-R1 add free input and output projections, with
extra linear factors only in S-R1. They do not enter the best-model ratios.
Ring8 SwiGLU selected the lower edge of the extended grid.}
"""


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


def figures(scores, out):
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
    fig.savefig(out / "celeba-fid.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "celeba-fid.png", dpi=200)
    plt.close(fig)
    pairs = fold_pairs()
    base = {}
    scan = [r for r in read(PROP + "geometry.csv") if r["experiment"] == "E3"
            and r["scope"] == "flow" and r["model"] == "K1"]
    for (e,), rows in groups(scan, "epoch").items():
        base[int(e)] = {"flows": sum(int(r["negative_step_tokens"]) > 0 for r in rows),
                        "norm": median(float(r["norm"]) for r in rows)}
    for e, arms in pairs.items():
        for metric in ["flows", "norm"]:
            if base[e][metric] != arms["k1"][metric]:
                raise ValueError(f"K1 differs between E3 and E3b at {e}: {metric}")
    fig, axes = plt.subplots(1, 2, figsize=(6.12, 1.64), **layout)
    for ax, metric, ylabel in zip(axes, ["flows", "norm"], ["Folded maps / 24", r"Median $\|P\|_2$"]):
        for arm, label in [("k1", "K1"), ("k14x", "K1-4x")]:
            color, marker, style = STYLES[label]
            series = base if arm == "k1" else {e: row[arm] for e, row in pairs.items()}
            epochs = sorted(series)
            ax.plot(epochs, [series[e][metric] for e in epochs], color=color,
                    marker=marker, ls=style, ms=5, label=label)
        axis_style(ax)
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 40, 80, 120, 160])
        ax.set_ylim(bottom=-0.6 if metric == "flows" else 0, top=24 if metric == "flows" else 7)
        if metric == "flows":
            ax.set_yticks([0, 6, 12, 18, 24])
        ax.legend(frameon=False, loc="upper left" if metric == "flows" else "upper right")
    fig.savefig(out / "folded-flows.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    scores = image_scores()
    (DATA / "celeba-tables.tex").write_text(image_tables(scores))
    (DATA / "synthetic-tables.tex").write_text(synthetic_tables())
    (DATA / "sharing-table.tex").write_text(sharing_table(read(SOURCES["sharing_decision"]),
                                                          read(SOURCES["sharing_late_decision"])))
    (DATA / "compute-table.tex").write_text(compute_table(read(SOURCES["equal_compute"])) + "\n" + late_table())
    (DATA / "solver-controls.tex").write_text(control_table())
    figures(scores, FIGS)
    evidence = {"sources": {path: sha(ROOT / path) for path in sorted(USED)}, "celeba_fid": scores}
    (DATA / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
