#!/usr/bin/env python3
"""Write every plotted value and printed number of the talk from the Report 4 sources.

Outputs: data/numbers.tex (macros, used as \\N{key}), data/*.dat (plot tables),
data/manifest.json (where each value comes from; check_numbers.py re-reads the sources),
figures/*.png (copies of the matched-noise CelebA strips).
"""
import csv
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CLAIMS = "reports/report4/data/claims.json"
GEOMETRY = "docs/report4/ode-properties/geometry.csv"
LADDER = "docs/report4/ode-properties/ladder.csv"
SHARING = "docs/report4/sharing-equivariance/results.csv"
FACES = "docs/report4/report4-figures"
R3 = "reports/report3/data/evidence.json"
R4 = "reports/report4/data/evidence.json"

_cache = {}


def load(path):
    if path not in _cache:
        with open(ROOT / path, newline="") as f:
            _cache[path] = json.load(f) if path.endswith(".json") else list(csv.DictReader(f))
    return _cache[path]


def claim(key):
    return {"kind": "claim", "file": CLAIMS, "key": key}


def cell(path, column, **where):
    return {"kind": "csv", "file": path, "where": where, "column": column}


def diff(a, b):
    return {"kind": "diff", "a": a, "b": b}


def add(a, b):
    return {"kind": "sum", "a": a, "b": b}


def resolve(loc):
    kind = loc["kind"]
    if kind == "claim":
        return float(load(loc["file"])["values"][loc["key"]]["value"])
    if kind == "csv":
        rows = [r for r in load(loc["file"]) if all(r[k] == v for k, v in loc["where"].items())]
        assert len(rows) == 1, (loc, len(rows))
        return float(rows[0][loc["column"]])
    if kind == "r3row":  # a row of a Report 3 table, found by its leading labels
        rows = [r for r in load(loc["file"])[loc["key"]] if r[:len(loc["row"])] == loc["row"]]
        assert len(rows) == 1, loc
        return float(rows[0][loc["col"]])
    if kind == "r3item":
        rows = [r for r in load(loc["file"])[loc["key"]] if all(r[k] == v for k, v in loc["where"].items())]
        assert len(rows) == 1, loc
        return float(rows[0][loc["field"]])
    if kind == "computed":
        return float(module_counts()[loc["name"]])
    if kind == "verdict":  # 1 if a - b is a real difference under the registered rule, else 0
        fid_by_epoch = load(R4)["celeba_fid"]
        margin = resolve(claim("margin"))
        gaps = [fid_by_epoch[e][loc["a"]] - fid_by_epoch[e][loc["b"]] for e in ("120", "140")]
        final = resolve(fid(loc["a"])) - resolve(fid(loc["b"]))
        return float(abs(final) >= margin and all(g * final > 0 for g in gaps))
    if kind == "scale":
        return resolve(loc["a"]) * loc["factor"]
    a, b = resolve(loc["a"]), resolve(loc["b"])
    if kind == "ratio":
        return a / b
    if kind == "cut":  # percentage by which a is below b
        return 100 * (1 - a / b)
    return a - b if kind == "diff" else a + b


_counts = {}


def module_counts():
    """FFN parameters and multiply-accumulates per token per block, counted on the modules."""
    if not _counts:
        import sys
        sys.path.insert(0, str(ROOT))
        from torch import nn
        from ffn import LinearLayer, TwoFlowFFN
        from model_jit import SwiGLUFFN
        dim, width = 768, 1200  # JiT-B hidden size; internal width of R1
        native = SwiGLUFFN(dim, int(dim * 4.0))
        factored = TwoFlowFFN(dim, width, LinearLayer)
        merged = TwoFlowFFN(dim, width, LinearLayer)
        merged.ode1 = merged.ode2 = nn.Identity()
        for name, module in (("swiglu", native), ("factored", factored), ("merged", merged)):
            _counts[name + "-params"] = sum(p.numel() for p in module.parameters())
            _counts[name + "-macs"] = sum(m.weight.numel() for m in module.modules() if isinstance(m, nn.Linear))
    return _counts


def r3row(key, row, col):
    return {"kind": "r3row", "file": R3, "key": key, "row": row, "col": col}


def r3item(key, field, **where):
    return {"kind": "r3item", "file": R3, "key": key, "where": where, "field": field}


def computed(name):
    return {"kind": "computed", "name": name}


def op(kind, a, b):
    return {"kind": kind, "a": a, "b": b}


def scale(a, factor):
    return {"kind": "scale", "a": a, "factor": factor}


def fmt(value, style):
    if style == "f3":
        return f"{value:.3f}"
    if style == "s3":  # signed, for math mode
        return f"{value:+.3f}"
    if style == "int":
        assert value == int(value)
        return str(int(value))
    if style == "comma":
        assert value == int(value)
        return f"{int(value):,}"
    if style == "k":
        assert value % 1000 == 0
        return f"{int(value) // 1000}k"
    if style == "sci":
        mantissa, exponent = f"{value:.3e}".split("e")
        return f"{mantissa}\\times10^{{{int(exponent)}}}"
    if style == "raw":
        return repr(value)
    if style == "x0":
        return f"{value:.0f}"
    if style == "f1":
        return f"{value:.1f}"
    if style == "f2":
        return f"{value:.2f}"
    if style == "M1":  # a count in millions
        return f"{value / 1e6:.1f}"
    if style == "M2":
        return f"{value / 1e6:.2f}"
    if style == "verdict":
        return "real" if value else "tie"
    raise ValueError(style)


def fid(model):
    if model in ("K2", "K4"):
        return cell("presentations/data/taylor_order_fid.csv", "fid50k", order=model[1:], epoch="160")
    return claim(f"{model}-160")


def shared_gap(law, column):
    return cell(SHARING, column, law=law, model="stage_operator_midpoint4", step="20000")


def folds(epoch):
    return cell(GEOMETRY, "negative_step_flows", experiment="E3", scope="model", model="K1",
                epoch=str(epoch), intervention="")


def ladder(train, steps):
    return cell(LADDER, "median_sw2", task="Ring8", train=train, inference_n=str(steps))


# ---- printed numbers: macro key -> (source, format) ----
MILLION = 1e6
PARAMS_OURS, PARAMS_NATIVE = scale(claim("params-mlp"), MILLION), scale(claim("params-common"), MILLION)
RHO = {name: r3item("solver_fidelity", "rho", dataset="gmm_ring8_2d", family=name)
       for name in ("state_midpoint4", "state_rk4_2")}
MACROS = {
    "patch": (claim("jit-patch"), "int"), "image": (claim("image-size"), "int"),
    "fidcount": (claim("fid-count"), "k"), "interval": (claim("fid-interval"), "int"),
    "seed": (claim("model-seed"), "int"), "margin": (claim("margin"), "f3"),
    "final": (claim("final"), "int"), "ep120": (claim("ep120"), "int"),
    "ep140": (claim("ep140"), "int"), "screen": (claim("screen"), "int"),
    "scale": (claim("scale"), "int"), "batch": (claim("batch"), "int"),
    "ema": (claim("ema-decay"), "raw"), "heun": (claim("heun-steps"), "int"),
    "native": (fid("native"), "f3"), "k14x": (fid("K1-4x"), "f3"), "r14x": (fid("R1-4x"), "f3"),
    "nativeplus": (add(fid("native"), claim("margin")), "f3"),
    "gain-base": (claim("base-linear-gain"), "f3"), "gain-fast": (claim("linear-gain-late"), "f3"),
    "flows": (claim("flows"), "int"), "fold-final": (claim("fold160"), "int"),
    "fold-fast": (claim("fast-flows"), "int"),
    "euler-native": (claim("ring-euler-native"), "f3"), "euler-fine": (claim("ring-euler-fine"), "f3"),
    "midpoint": (claim("midpoint"), "int"), "within": (claim("ladder-within"), "int"),
    "lower": (claim("lower"), "int"), "checkpoints": (claim("checkpoints"), "int"),
    "threshold": (claim("sharing-threshold"), "int"), "sharing-end": (claim("sharing-end"), "k"),
    "modes": (claim("ring-modes"), "int"),
    "lead-original": (shared_gap("Ring8", "original_pooled_sw2_minus_shared"), "s3"),
    "lead-projected": (shared_gap("Ring8", "projected_pooled_sw2_minus_shared"), "s3"),
    "lead-w25": (shared_gap("W25", "original_pooled_sw2_minus_shared"), "s3"),
    "lead-w50": (shared_gap("W50", "original_pooled_sw2_minus_shared"), "s3"),
    "target": (claim("effective-target"), "int"),
    "faces": (claim("face-count"), "int"),
    "c8-before": (r3row("symmetry_rows", ["ISRU-D"], 1), "f3"), "c8-after": (r3row("symmetry_rows", ["ISRU-D"], 2), "f3"),
    "hidden-ratio": (op("ratio", RHO["state_midpoint4"], RHO["state_rk4_2"]), "x0"),
    "params-common": (PARAMS_NATIVE, "M1"), "params-ours": (PARAMS_OURS, "M1"),
    "params-cut": (op("cut", PARAMS_OURS, PARAMS_NATIVE), "f1"),
    "macs-cut": (op("cut", computed("merged-macs"), computed("swiglu-macs")), "f1"),
    "train-params-ours": (computed("factored-params"), "comma"),
    "train-params-swiglu": (computed("swiglu-params"), "comma"),
}
# Part 1 pair gaps (a - b at epoch 160) and their verdicts under the registered rule
PAIRS = {"k8": ("K8", "K1"), "m4": ("M4", "K1"), "r1": ("R1", "K1"), "t": ("T", "W3"),
         "r14x": ("R1-4x", "K1-4x"), "w2": ("W2", "K1"), "w3": ("W3", "K1"), "r4": ("R4", "K1"),
         "w1": ("W1", "K1")}
for _key, (_a, _b) in PAIRS.items():
    _gap = claim("K1-4x-minus-R1-4x-160") if _key == "r14x" else diff(fid(_a), fid(_b))
    MACROS[f"gap-{_key}"] = (scale(_gap, -1) if _key == "r14x" else _gap, "s3")
    MACROS[f"verdict-{_key}"] = ({"kind": "verdict", "a": _a, "b": _b}, "verdict")
MACROS.update({
    "w2-rank": (claim("w2-rank"), "int"),
})

# ---- plot tables: file -> (header, rows); a cell is a literal string or (source, format) ----
FAMILIES = {0: ["native", "G2", "R4"],                       # SwiGLU family
            1: ["K1", "K1-4x", "K8", "M4", "W1", "W2", "W3"],  # ODE
            2: ["T", "R1", "R1-4x", "N1", "N1i-4x"]}          # linear factors / MLP (Report 4 Figure 1)


def rank_rows():
    family = {m: k for k, members in FAMILIES.items() for m in members}
    order = sorted(family, key=lambda m: resolve(fid(m)))
    return [[str(i), "{%s}" % (m + r"$^{\star}$" if m.endswith("-4x") else m), str(family[m]),
             (fid(m), "raw"), (fid(m), "f3")] for i, m in enumerate(order, 1)]


def pair_rows():
    pairs = [("K1", "R1", "{K1 / R1}"), ("W3", "T", "{W3 / T}"), ("K1-4x", "R1-4x", "{K1-4x / R1-4x}")]
    gaps = [diff(fid("K1"), fid("R1")), diff(fid("W3"), fid("T")), claim("K1-4x-minus-R1-4x-160")]
    return [[str(i), label, (fid(a), "raw"), (fid(b), "raw"), (gap, "s3")]
            for i, ((a, b, label), gap) in enumerate(zip(pairs, gaps), 2)]


def bars(*items):
    """Rows 'x val txt fam' for the generic bar charts; an item is (x, source, format, family)."""
    return [[str(x), (src, "raw"), (src, style), str(fam)] for x, src, style, fam in items]


def celeba_rows(models, gaps=()):
    """Horizontal-bar rows; an index in gaps leaves an empty row slot before that model (pair spacing)."""
    rows, idx = [], 0
    for i, (model, label, fam) in enumerate(models):
        idx += 1.6 if i in gaps else 1
        rows.append([f"{idx:g}", "{%s}" % label, str(fam), raw(fid(model)), (fid(model), "f3")])
    return rows


def orbit(field, step):
    return scale(r3item("orbit_decomposition", field, family="pd_isru_k1", step=step), 1000)


def sw2(family):
    return r3item("solver_metrics", "pooled_sw2", dataset="gmm_ring8_2d", family=family, split="confirmation")


def asymmetry(model, step):
    return scale(cell(SHARING, "model_asymmetry", law="Ring8", model=model, step=str(step)), 1000)


def segments(pairs):
    """Line segments separated by blank rows (pgfplots: empty line=jump)."""
    rows = []
    for (xa, ya), (xb, yb) in pairs:
        rows += [[xa, ya], [xb, yb], []]
    return rows[:-1]


raw = lambda loc: (loc, "raw")  # noqa: E731
TABLES = {
    "rank.dat": ("idx label fam fid txt", rank_rows()),
    "pairs.dat": ("row label isru identity gap", pair_rows()),
    "order.dat": ("row k8 k1 gap", [["1", raw(fid("K8")), raw(fid("K1")), (diff(fid("K8"), fid("K1")), "s3")]]),
    "pair_lines.dat": ("x y", segments([((raw(fid("K8")), "1"), (raw(fid("K1")), "1")),
                                        ((raw(fid("K1")), "2"), (raw(fid("R1")), "2")),
                                        ((raw(fid("W3")), "3"), (raw(fid("T")), "3")),
                                        ((raw(fid("K1-4x")), "4"), (raw(fid("R1-4x")), "4"))])),
    "rate_linear.dat": ("x fid label", [["1", raw(fid("R1")), "{R1}"],
                                        ["2", raw(fid("R1-4x")), "{R1-4x}"]]),
    "rate_plain.dat": ("x fid label", [["1", raw(fid("N1")), "{N1}"],
                                       ["2", raw(fid("N1i-4x")), "{N1i-4x}"]]),
    "rate_gaps.dat": ("x y", segments([(("1", raw(fid("N1"))), ("1", raw(fid("R1")))),
                                       (("2", raw(fid("N1i-4x"))), ("2", raw(fid("R1-4x"))))])),
    "folds_k1.dat": ("epoch folded", [[str(e), (folds(e), "int")] for e in range(0, 161, 20)]),
    "folds_k14x.dat": ("epoch folded", [[(claim("screen"), "int"), (claim("fast-flows"), "int")]]),
    "ladder.dat": ("steps euler midpoint", [[str(n), raw(ladder("euler1", n)), raw(ladder("midpoint4", n))]
                                            for n in (1, 2, 4, 8, 16, 32)]),
    # Report 3 synthetic comparisons (Ring8 unless stated), pooled SW2
    "synthetic.dat": ("x val txt fam", bars(
        (1, sw2("state_midpoint4"), "f3", 1), (2, sw2("state_rk4_2"), "f3", 4),
        (4, r3row("coefficient_rows", ["Fixed Taylor K8"], 1), "f3", 1),
        (5, r3row("coefficient_rows", ["Free Taylor coefficients"], 1), "f3", 4),
        (7, r3row("response_rows", ["Ring8", "ISRU"], 3), "f3", 1),
        (8, r3row("response_rows", ["Ring8", "Scaled tanh"], 3), "f3", 4),
        (10, r3row("response_rows", ["Product16", "ISRU"], 3), "f3", 1),
        (11, r3row("response_rows", ["Product16", "Scaled tanh"], 3), "f3", 4))),
    "sharing_bars.dat": ("x val txt fam", bars(
        (1, r3row("sharing_rows", ["Shared P"], 1), "f3", 1), (2, r3row("sharing_rows", ["Independent stages"], 1), "f3", 4),
        (4, r3row("sharing_rows", ["Shared P"], 2), "f3", 1), (5, r3row("sharing_rows", ["Independent stages"], 2), "f3", 4))),
    "constraints.dat": ("idx label fam fid txt", [
        [str(i), "{%s}" % label, str(fam), raw(fid(m)), (fid(m), "f3")] for i, (m, label, fam) in enumerate([
            ("native", "native SwiGLU", 0), ("W3", "W3: diagonal P, widest", 1), ("W2", "W2: low-rank P, wider", 1),
            ("K1", "K1: dense P", 1), ("R4", "R4: SwiGLU narrowed to K1's width", 0),
            ("W1", "W1: one shared dense P", 1)], 1)]),
    "volume.dat": ("x val txt fam", bars((1, claim("volume-K1"), "s3", 1), (2, claim("volume-M4"), "s3", 1))),
    "orbit.dat": ("x val txt fam", bars(
        (1, orbit("symmetric_orbit_mse", 15000), "f3", 4), (2, orbit("symmetric_orbit_mse", 20000), "f3", 0),
        (4, orbit("asymmetric_orbit_mse", 15000), "f3", 4), (5, orbit("asymmetric_orbit_mse", 20000), "f3", 3))),
    "c8.dat": ("x val txt fam", bars(*[
        item for name, i in [("ISRU-D", 0), ("Tanh-D", 1), ("Free ISRU", 2), ("SwiGLU64 / Muon", 3)]
        for item in ((3 * i + 1, r3row("symmetry_rows", [name], 1), "f3", 4),
                     (3 * i + 2, r3row("symmetry_rows", [name], 2), "f3", 2))])),
    "geometry.dat": ("x val txt fam", bars(*[
        item for i, col in enumerate((1, 3, 4))
        for item in ((3 * i + 1, r3row("rank_rows", ["Free ISRU / AdamW"], col), "f3", 4),
                     (3 * i + 2, r3row("rank_rows", ["Free ISRU / Muon"], col), "f3", 1))])),
    "kappa.dat": ("x val txt fam", bars(
        (1, claim("kappa-measured"), "f3", 2), (3, claim("kappa-gaussian"), "f3", 4), (5, claim("equivalent"), "f3", 3))),
    "compare.dat": ("x val txt fam", [
        ["1", "1", (PARAMS_NATIVE, "M1"), "0"], ["2", raw(op("ratio", PARAMS_OURS, PARAMS_NATIVE)), (PARAMS_OURS, "M1"), "2"],
        ["4", "1", (computed("swiglu-macs"), "M2"), "0"],
        ["5", raw(op("ratio", computed("merged-macs"), computed("swiglu-macs"))), (computed("merged-macs"), "M2"), "2"],
        ["7", "1", (fid("native"), "f3"), "0"], ["8", raw(op("ratio", fid("R1-4x"), fid("native"))), (fid("R1-4x"), "f3"), "2"]]),
    # Part 1, one CelebA chart per axis: rows "idx label fam fid txt"; fam 0 SwiGLU, 1 reference ODE, 2 ablation
    "axis1_celeba.dat": ("idx label fam fid txt", celeba_rows(
        [("K1", "K1: Euler, order 1", 1), ("K8", "K8: Taylor, order 8", 2), ("M4", "M4: 4 midpoint steps", 2)])),
    "axis2_celeba.dat": ("idx label fam fid txt", celeba_rows(
        [("K1", "K1: ISRU", 1), ("R1", "R1: identity", 2), ("W3", "W3: ISRU", 1), ("T", "T: identity", 2),
         ("K1-4x", "K1-4x: ISRU", 1), ("R1-4x", "R1-4x: identity", 2)], gaps=(2, 4))),
    "axis3_celeba.dat": ("idx label fam fid txt", celeba_rows(
        [("K1", "K1: dense, 1200", 1), ("W2", "W2: low-rank, 2048", 2), ("W3", "W3: diagonal, 3071", 2),
         ("R4", "R4: SwiGLU, 1200", 0)])),
    "axis4_celeba.dat": ("idx label fam fid txt", celeba_rows(
        [("K1", "K1: two P", 1), ("W1", "W1: one shared P", 2)])),
    # Slide 3 ablation panels, one decision each; fam 1 the chosen setting, 2 the alternative, 0 SwiGLU
    "ab_accuracy.dat": ("idx label fam fid txt", celeba_rows(
        [("K1", "order 1", 1), ("K2", "order 2", 2), ("K4", "order 4", 2), ("K8", "order 8", 2)])),
    "ab_nonlin.dat": ("idx label fam fid txt", celeba_rows(
        [("K1-4x", "ISRU", 2), ("R1-4x", "none", 1), ("native", "SwiGLU", 0)])),
    "ab_structure.dat": ("idx label fam fid txt", celeba_rows(
        [("R1-4x", "dense", 1), ("T", "diagonal", 2), ("native", "SwiGLU", 0)])),
    "ab_sharing.dat": ("idx label fam fid txt", celeba_rows([("K1", "two P", 1), ("W1", "one shared P", 2)])),
    # Part 1 synthetic charts: rows "x val txt fam", fam 1 reference, 2 ablation
    "axis1_syn.dat": ("x val txt fam", bars(
        (1, r3item("solver_metrics", "pooled_sw2", dataset="gmm_ring8_2d", family="state_midpoint4", split="confirmation"), "f3", 1),
        (2, r3item("solver_metrics", "pooled_sw2", dataset="gmm_ring8_2d", family="state_rk4_2", split="confirmation"), "f3", 2),
        (3.5, r3row("coefficient_rows", ["Fixed Taylor K8"], 1), "f3", 1),
        (4.5, r3row("coefficient_rows", ["Free Taylor coefficients"], 1), "f3", 2),
        (6.5, r3item("solver_metrics", "pooled_sw2", dataset="rotated_product_bimodal_16d", family="state_midpoint4", split="confirmation"), "f3", 1),
        (7.5, r3item("solver_metrics", "pooled_sw2", dataset="rotated_product_bimodal_16d", family="state_rk4_2", split="confirmation"), "f3", 2),
        (9, r3row("coefficient_rows", ["Fixed Taylor K8"], 2), "f3", 1),
        (10, r3row("coefficient_rows", ["Free Taylor coefficients"], 2), "f3", 2))),
    "axis2_syn.dat": ("x val txt fam", bars(
        (1, r3row("response_rows", ["Ring8", "ISRU"], 3), "f3", 1), (2, r3row("response_rows", ["Ring8", "Scaled tanh"], 3), "f3", 2),
        (4, r3row("response_rows", ["Product16", "ISRU"], 3), "f3", 1), (5, r3row("response_rows", ["Product16", "Scaled tanh"], 3), "f3", 2))),
    "axis4_syn.dat": ("x val txt fam", bars(
        (1, r3row("sharing_rows", ["Shared P"], 1), "f3", 1), (2, r3row("sharing_rows", ["Independent stages"], 1), "f3", 2),
        (4, r3row("sharing_rows", ["Shared P"], 2), "f3", 1), (5, r3row("sharing_rows", ["Independent stages"], 2), "f3", 2))),
    "rotation.dat": ("step shared independent", [
        [str(k), raw(asymmetry("state_midpoint4", 1000 * k)), raw(asymmetry("stage_operator_midpoint4", 1000 * k))]
        for k in range(5, 21)]),
}
STRIPS = ["native", "K1-4x", "R1-4x", "N1"]


def render(header, rows):
    lines = [header]
    for row in rows:
        lines.append(" ".join(c if isinstance(c, str) else fmt(resolve(c[0]), c[1]) for c in row))
    return "\n".join(lines) + "\n"


def main():
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)
    lines = ["% Written by make_data.py. Do not edit.",
             r"\newcommand{\N}[1]{\csname talknum@#1\endcsname}"]
    for key, (loc, style) in MACROS.items():
        lines.append(r"\expandafter\def\csname talknum@%s\endcsname{%s}" % (key, fmt(resolve(loc), style)))
    (data / "numbers.tex").write_text("\n".join(lines) + "\n")
    for name, (header, rows) in TABLES.items():
        (data / name).write_text(render(header, rows))
    for name in STRIPS:
        shutil.copyfile(ROOT / FACES / f"{name}.png", HERE / "figures" / f"{name}.png")
    manifest = {
        "macros": {k: {"source": loc, "format": style} for k, (loc, style) in MACROS.items()},
        "tables": {name: {"header": header, "rows": [
            [c if isinstance(c, str) else {"source": c[0], "format": c[1]} for c in row] for row in rows]}
            for name, (header, rows) in TABLES.items()},
        "strips": {f"figures/{n}.png": f"{FACES}/{n}.png" for n in STRIPS},
    }
    (data / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(MACROS)} macros, {len(TABLES)} tables, {len(STRIPS)} image strips")


if __name__ == "__main__":
    main()
