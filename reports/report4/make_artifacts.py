"""Build Report 4's tables, CelebA figure and evidence binding from committed results.

Reads only files already in the repository. It loads no model and runs no
training, sampling or metric. Usage, from anywhere:

    python3 reports/report4/make_artifacts.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from itertools import zip_longest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
FIGS = HERE / "figures"

SOURCES = {
    **{f"ode_insight_{Path(name).stem}": f"docs/report4/ode-insight/{name}"
       for name in ("consistency.csv", "controls.csv", "flow.csv", "generative-fid.csv",
                    "midpoint-consistency.csv", "operators.csv", "results.json")},
    "gate_screen": "docs/celeba128-gate-20261202/screen.json",
    "gate_g2": "docs/celeba128-gate-20261202/results-g2.json",
    "tied": "docs/report4/tied-residual/trained-results.json",
    "reduced": "docs/report4/reduced-state/results.json",
    "bounded": "docs/report4/midpoint-refresh/archived-confirmation.json",
    "readout": "docs/report4/midpoint-refresh/same-readout-swiglu.json",
    "celeba_csv": "docs/celeba128-width-20261130/results.csv",
    "celeba_width": "docs/celeba128-width-20261130/results.json",
    "twin2_screen": "docs/celeba128-twin2-20261201/screen.json",
    "twin_results": "docs/celeba128-twin-20261201/results.json",
    "twin_csv": "docs/celeba128-twin-20261201/results.csv",
    "late_scores": "docs/report4/late-checkpoints/results.csv",
    "late_results": "docs/report4/late-checkpoints/results.json",
    "late_decision": "docs/report4/late-checkpoints/decision.json",
    "celeba_ablation": "docs/celeba128-ablation-20261130/results.json",
    "sharing_late_decision": "docs/report4/sharing-late/decision.json",
    "sharing_late_scores": "docs/report4/sharing-late/results.csv",
    "sharing_scores": "docs/report4/sharing-equivariance/results.csv",
    "sharing_decision": "docs/report4/sharing-equivariance/decision.json",
    "equal_compute": "docs/report4/equal-compute/results.json",
    "fig_asymmetry": "docs/report4/sharing-equivariance/figures/asymmetry.png",
    "fig_ring8_sw2": "docs/report4/sharing-equivariance/figures/ring8-sw2.png",
}

# Reference categorical slots (validated palette, light mode); neutral ink for the reference.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"K1": "#2a78d6", "W1": "#eb6834", "W2": "#1baf7a", "W3": "#eda100"}

LABELS = {
    "baseline": "Native SwiGLU (2048)",
    "K1": "K1, dense P (1200)",
    "R1": "R1, K1 without ISRU (1200)",
    "R4": "R4, SwiGLU (1200)",
    "W1": "W1, shared P (1536)",
    "W2": "W2, rank-192 P (2048)",
    "W3": "W3, diagonal P (3071)",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(x: float, sign: bool = False) -> str:
    if x != 0 and abs(x) < 0.0005:  # rounding would hide the value: scientific notation
        m, e = f"{x:.1e}".split("e")
        return f"${'+' if sign and x > 0 else ''}{m}\\times10^{{{int(e)}}}$"
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("-", "$-$")


def load_csv() -> dict[int, dict[str, float]]:
    rows = {}
    with open(ROOT / SOURCES["celeba_csv"], newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["epoch"])] = {k: float(v) for k, v in r.items() if k != "epoch" and v}
    with open(ROOT / SOURCES["twin_csv"], newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["epoch"])]["T"] = float(row["T"])
    screen = json.loads((ROOT / SOURCES["twin2_screen"]).read_text())
    for epoch, record in screen["fid"].items():
        rows[int(epoch)]["T2"] = record["receipt"]["fid"]
    final = json.loads((ROOT / SOURCES["gate_g2"]).read_text())
    gates = json.loads((ROOT / SOURCES["gate_screen"]).read_text())
    for epoch, receipt in final["fid"].items():
        rows[int(epoch)]["G2"] = receipt["fid"]
    for epoch, entry in gates["arms"]["swiglu_exp"]["fid"].items():
        rows[int(epoch)]["Gexp"] = entry["receipt"]["fid"]
    return rows


def celeba_tables(fid: dict[int, dict[str, float]], decision: dict) -> str:
    epochs = sorted(fid)
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{CelebA128 FID50k (lower is better). Internal widths: native 2048, K1/R1/R4 1200, "
        r"W1 1536, W2 and T2 2048, W3 and its twin 3071. Both twins stopped at epoch 100. "
        r"Only W3's twin resumed from its epoch-120 checkpoint. "
        r"Gexp stopped at its epoch-100 screen. G2 missed the $-1.0$ threshold by 0.046 "
        r"and continued to 160 under a deviation recorded in the plan before any later FID. "
        r"Dashes mark scores outside the matched comparison.}",
        r"\label{tab:celeba-fid}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{l" + "r" * len(epochs) + "}",
        r"\toprule",
        "Model / epoch & " + " & ".join(map(str, epochs)) + r" \\",
        r"\midrule",
    ]
    for arm in ("baseline", "K1", "R1", "R4", "W1", "W2", "W3", "T", "T2", "G2", "Gexp"):
        name = {"baseline": "Native", "T": "W3 twin", "T2": "T2 (W2 twin)"}.get(arm, arm)
        cells = [fmt(fid[e][arm]) if arm in fid[e] else "--" for e in epochs]
        lines.append(" & ".join([name, *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    lines += [
        r"\begin{table}[H]\centering\small",
        r"\caption{Registered contrasts for W1--W3: $I = X - \mathrm{K1}$ and "
        r"$G = X - \mathrm{native}$. Margin 1.0 FID, judged on epochs 120, 140 and 160 together.}",
        r"\label{tab:celeba-contrasts}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"Epoch & W1$-$K1 & W2$-$K1 & W3$-$K1 & W1$-$native & W2$-$native & W3$-$native \\",
        r"\midrule",
    ]
    for e in ("100", "120", "140", "160"):
        vals = [fmt(decision[w][c]["delta"][e], sign=True) for c in ("I", "G") for w in ("W1", "W2", "W3")]
        lines.append(e + " & " + " & ".join(vals) + r" \\")
    def verdict(w, c):
        v = decision[w][c]["verdict"]
        s = decision[w][c]["sign_at_160"]
        return f"{v}, {'worse' if s == 'positive' else 'better'}" if c == "I" else f"{v}, gap"
    lines.append(r"\midrule")
    lines.append("Verdict & " + " & ".join(verdict(w, c) for c in ("I", "G") for w in ("W1", "W2", "W3")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def sharing_table(dec: dict, followup: dict) -> str:
    d = dec["decision"]
    lines = [
        r"\begin{table}[H]\centering\small",
        r"\caption{Registered decision for the sharing question, Shared against each comparator. "
        r"Q1 needs Shared lower at 13 or more of 16 checkpoints. $D_o$/$D_p$: comparator minus Shared "
        r"pooled SW2 at 20k on original/C8-projected fields. Q3 entries are the 20k advantage on each law.}",
        r"\label{tab:sharing}",
        r"\resizebox{\linewidth}{!}{%",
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
                else "W: one route; G: not covered")
        lines.append(
            f"{names[k]} & {q1} & {fmt(r['q2']['d_o'], True)} & {fmt(r['q2']['d_p'], True)} & "
            f"{fmt(m['W25'], True)} & {fmt(m['W50'], True)} & {fmt(p['G30'], True)} & {comb} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    lines += [
        r"{\small For SwiGLU, Q1 is supported and the combined table reads ``equivariance",
        r"is one route, not the whole explanation'' for mass breaking; placement",
        r"breaking is not covered by the registered table. SwiGLU keeps its registered",
        r"Muon optimizer, so its row mixes architecture and optimizer.}",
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
        r"\caption{Report~3's proposal: pooled confirmation SW2 at matched cumulative training FLOPs "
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
    with open(ROOT / SOURCES["late_scores"], newline="") as f:
        for row in csv.DictReader(f):
            scores[row["model"]].append((int(row["step"]), float(row["pooled_sw2"])))
    decision = json.loads((ROOT / SOURCES["late_decision"]).read_text())["decision"]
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
        return json.loads((ROOT / SOURCES[key]).read_text())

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


def celeba_figure(fid: dict[int, dict[str, float]]) -> None:
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 3.9), layout="constrained")
    screen, gates, a, b = axes.flat
    for arm, color, marker, style in (("G2", "#245c8a", "o", "-"),
                                      ("Gexp", "#ba5034", "x", "--"),
                                      ("baseline", INK, "+", ":")):
        epochs = sorted(e for e, scores in fid.items() if arm in scores)
        gates.plot(epochs, [fid[e][arm] for e in epochs], label="Native" if arm == "baseline" else arm,
                   color=color, marker=marker, ls=style, lw=1.4, ms=5, markerfacecolor="none")
    gates.set(xlabel="Epoch", ylabel="FID50k (log scale)", yscale="log", xticks=[20, 60, 100, 160])
    gate_ticks = [25, 50, 100, 200, 400]
    gates.set_yticks(gate_ticks, labels=[str(value) for value in gate_ticks])
    gates.minorticks_off()
    gates.set_title("SwiGLU gate integration", fontsize=9, loc="left")
    gates.legend(frameon=False, fontsize=7.5)
    gates.spines[["top", "right"]].set_visible(False)
    gates.grid(axis="y", color=GRID, lw=0.8)
    for key, label, color, marker, style in (
        ("W3", "W3", SERIES["W3"], "o", "-"), ("T", "W3 twin", "#743d8c", "x", "--"),
        ("W2", "W2", SERIES["W2"], "s", "-"), ("T2", "T2 (stop at 100)", "#245c8a", "^", "--"),
    ):
        epochs = sorted(e for e, scores in fid.items() if key in scores)
        screen.plot(epochs, [fid[e][key] for e in epochs], label=label, color=color,
                    marker=marker, lw=1.4, ms=4, ls=style, markerfacecolor="none")
    screen.set(xlabel="Epoch", ylabel="FID50k", xticks=[20, 60, 100, 160], ylim=(0, 450))
    screen.set_title("W2, W3 and their twins", fontsize=9, loc="left")
    screen.legend(frameon=False, fontsize=7.5, loc="upper right")
    screen.spines[["top", "right"]].set_visible(False)
    screen.grid(axis="y", color=GRID, lw=0.8)
    epochs = [100, 120, 140, 160]
    a.plot(epochs, [fid[e]["baseline"] for e in epochs], color=INK, lw=2, ls="--", label=LABELS["baseline"])
    for k, c in SERIES.items():
        a.plot(epochs, [fid[e][k] for e in epochs], color=c, lw=2, marker="o", ms=4, label=LABELS[k])
    a.plot(epochs, [fid[e]["T"] for e in epochs], color="#743d8c", ls="--", lw=1.5,
           marker="x", ms=5, label="Twin")
    a.set_xlabel("Epoch")
    a.set_ylabel("FID50k")
    a.set_xticks(epochs)
    a.set_ylim(22, 46)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, fontsize=7, loc="upper right", ncols=3, columnspacing=0.8, handlelength=1.3, labels=["Native", *SERIES, "W3 twin"])
    a.set_title("FID, epochs 100–160", fontsize=9, color=INK, loc="left")

    pts = [("R4", 1200, "SwiGLU"), ("baseline", 2048, "SwiGLU"),
           ("K1", 1200, "ODE"), ("W1", 1536, "ODE"), ("W2", 2048, "ODE"), ("W3", 3071, "ODE")]
    ode = [(w, fid[160][k], k) for k, w, f in pts if f == "ODE"]
    swi = [(w, fid[160][k], k) for k, w, f in pts if f == "SwiGLU"]
    b.plot([w for w, _, _ in swi], [y for _, y, _ in swi], color=INK, lw=2, ls="--", marker="s", ms=6,
           label="SwiGLU (R4, native)")
    for w, y, k in ode:
        b.plot([w], [y], marker="o", ms=8, color=SERIES[k], markeredgecolor="white", markeredgewidth=1.5,
               ls="none")
    b.plot([w for w, _, k in ode if k != "W1"], [y for _, y, k in ode if k != "W1"], color=MUTED, lw=1,
           zorder=0, label="ODE shell, separate P per flow")
    offs = {"R4": (8, 3), "baseline": (-8, -3), "K1": (-8, -4), "W1": (8, -3), "W2": (8, 3), "W3": (0, -14)}
    names = {"R4": "R4", "baseline": "native", "K1": "K1", "W1": "W1", "W2": "W2", "W3": "W3"}
    for k, w, _ in pts:
        b.annotate(f"{names[k]} {fid[160][k]:.3f}", (w, fid[160][k]), textcoords="offset points",
                   xytext=offs[k], fontsize=7.5, color=INK, ha="center" if offs[k][0] == 0 else ("right" if offs[k][0] < 0 else "left"))
    b.set_xlabel("Internal FFN width")
    b.set_ylabel("FID50k at epoch 160")
    b.set_xticks([1200, 2048, 3071])
    b.set_xlim(350, 3300)
    b.set_ylim(23.5, 30.5)
    b.grid(axis="y", color=GRID, lw=0.8)
    b.spines[["top", "right"]].set_visible(False)
    b.set_title("Epoch 160 against width", fontsize=9, color=INK, loc="left")
    fig.savefig(FIGS / "celeba-fid.pdf")
    fig.savefig(FIGS / "celeba-fid.png", dpi=200)
    plt.close(fig)


def main() -> None:
    DATA.mkdir(exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    fid = load_csv()
    width = json.loads((ROOT / SOURCES["celeba_width"]).read_text())
    dec = json.loads((ROOT / SOURCES["sharing_decision"]).read_text())
    followup = json.loads((ROOT / SOURCES["sharing_late_decision"]).read_text())
    ec = json.loads((ROOT / SOURCES["equal_compute"]).read_text())

    (DATA / "celeba-tables.tex").write_text(celeba_tables(fid, width["decision"]))
    (DATA / "sharing-table.tex").write_text(sharing_table(dec, followup))
    (DATA / "compute-table.tex").write_text(compute_table(ec) + "\n" + late_table() + "\n" + control_table())
    celeba_figure(fid)
    shutil.copyfile(ROOT / SOURCES["fig_asymmetry"], FIGS / "asymmetry.png")
    shutil.copyfile(ROOT / SOURCES["fig_ring8_sw2"], FIGS / "ring8-sw2.png")

    evidence = {
        "sources": {k: {"path": v, "sha256": sha256(ROOT / v)} for k, v in SOURCES.items()},
        "celeba_fid": {str(e): fid[e] for e in sorted(fid)},
        "celeba_decision": width["decision"],
        "celeba_source_commit": width["source_commit"],
        "gate_source_commit": json.loads((ROOT / SOURCES["gate_g2"]).read_text())["source_commit"],
        "twin2_source_commit": json.loads((ROOT / SOURCES["twin2_screen"]).read_text())["source_commit"],
        "twin_source_commit": json.loads((ROOT / SOURCES["twin_results"]).read_text())["source_commit"],
    }
    (DATA / "evidence.json").write_text(json.dumps(evidence, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
