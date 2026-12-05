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
ROOT = HERE.parents[1]
CLAIMS = "reports/report4/data/claims.json"
GEOMETRY = "docs/report4/ode-properties/geometry.csv"
LADDER = "docs/report4/ode-properties/ladder.csv"
SHARING = "docs/report4/sharing-equivariance/results.csv"
FACES = "docs/report4/report4-figures"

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
    a, b = resolve(loc["a"]), resolve(loc["b"])
    return a - b if kind == "diff" else a + b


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
    raise ValueError(style)


def fid(model):
    return claim(f"{model}-160")


def shared_gap(law, column):
    return cell(SHARING, column, law=law, model="stage_operator_midpoint4", step="20000")


def folds(epoch):
    return cell(GEOMETRY, "negative_step_flows", experiment="E3", scope="model", model="K1",
                epoch=str(epoch), intervention="")


def ladder(train, steps):
    return cell(LADDER, "median_sw2", task="Ring8", train=train, inference_n=str(steps))


# ---- printed numbers: macro key -> (source, format) ----
MACROS = {
    "patch": (claim("jit-patch"), "int"), "image": (claim("image-size"), "int"),
    "fidcount": (claim("fid-count"), "k"), "interval": (claim("fid-interval"), "int"),
    "seed": (claim("model-seed"), "int"), "margin": (claim("margin"), "f3"),
    "final": (claim("final"), "int"), "ep120": (claim("ep120"), "int"),
    "ep140": (claim("ep140"), "int"), "screen": (claim("screen"), "int"),
    "scale": (claim("scale"), "int"),
    "native": (fid("native"), "f3"), "k14x": (fid("K1-4x"), "f3"),
    "nativeplus": (add(fid("native"), claim("margin")), "f3"),
    "gain-base": (claim("base-linear-gain"), "f3"), "gain-fast": (claim("linear-gain-late"), "f3"),
    "params-original": (claim("original-params"), "comma"),
    "params-merged": (claim("collapsed-params"), "comma"),
    "max-velocity": (claim("max-velocity"), "sci"),
    "multiplier": (claim("equivalent"), "f3"),
    "kappa-measured": (claim("kappa-measured"), "f3"),
    "kappa-random": (claim("kappa-gaussian"), "f3"),
    "flows": (claim("flows"), "int"), "fold-final": (claim("fold160"), "int"),
    "fold-fast": (claim("fast-flows"), "int"),
    "euler-native": (claim("ring-euler-native"), "f3"),
    "euler-fine": (claim("ring-euler-fine"), "f3"),
    "midpoint": (claim("midpoint"), "int"),
    "lower": (claim("lower"), "int"), "checkpoints": (claim("checkpoints"), "int"),
    "threshold": (claim("sharing-threshold"), "int"), "sharing-end": (claim("sharing-end"), "k"),
    "modes": (claim("ring-modes"), "int"),
    "lead-original": (shared_gap("Ring8", "original_pooled_sw2_minus_shared"), "s3"),
    "lead-projected": (shared_gap("Ring8", "projected_pooled_sw2_minus_shared"), "s3"),
    "lead-w25": (shared_gap("W25", "original_pooled_sw2_minus_shared"), "s3"),
    "lead-w50": (shared_gap("W50", "original_pooled_sw2_minus_shared"), "s3"),
    "ratio-low": (claim("grid-low"), "raw"), "ratio-high": (claim("grid-high"), "raw"),
    "target": (claim("effective-target"), "int"), "stopped": (claim("stopped-arms"), "int"),
    "faces": (claim("face-count"), "int"), "heun": (claim("heun-steps"), "int"),
}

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
            for i, ((a, b, label), gap) in enumerate(zip(pairs, gaps), 1)]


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
    "pair_lines.dat": ("x y", segments([((raw(fid("K1")), "1"), (raw(fid("R1")), "1")),
                                        ((raw(fid("W3")), "2"), (raw(fid("T")), "2")),
                                        ((raw(fid("K1-4x")), "3"), (raw(fid("R1-4x")), "3")),
                                        ((raw(fid("native")), "4"), (raw(fid("T")), "4"))])),
    "twin.dat": ("row native twin gap", [["4", raw(fid("native")), raw(fid("T")),
                                          (claim("twin-gap"), "s3")]]),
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
    "ratios.dat": ("row label ratio txt", [
        ["1", "{Ring8, picked on confirmation}", raw(claim("ring-confirm")), (claim("ring-confirm"), "f3")],
        ["2", "{Ring8, picked on selection}", raw(claim("ring-select")), (claim("ring-select"), "f3")],
        ["3", "{Product16, picked on confirmation}", raw(claim("product-confirm")), (claim("product-confirm"), "f3")],
        ["4", "{Product16, picked on selection}", raw(claim("product-select")), (claim("product-select"), "f3")]]),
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
