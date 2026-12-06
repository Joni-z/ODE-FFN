#!/usr/bin/env python3
"""Fail if any number in the talk differs from its source.

Independent of make_data.py: reads data/manifest.json for the provenance of each macro and
table cell, re-reads the Report 4 sources with its own code, reformats, and compares with the
text of data/numbers.tex and data/*.dat. Also checks that the charts and the deck spec take
their numbers from macros and that the image strips are byte-identical copies.
"""
import csv
import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ALLOWED = ("reports/report4/", "reports/report3/data/evidence.json", "docs/report4/sharing-equivariance/results.csv",
           "docs/report4/ode-properties/ladder.csv", "docs/report4/ode-properties/geometry.csv",
           "docs/report4/report4-figures/", "presentations/data/taylor_order_fid.csv")
errors = []
LAYOUT = {"5.625", "0.035", "0.045"}  # page height and rule thickness in inches, not results


def value(src):
    """Exact decimal value of a source locator."""
    kind = src["kind"]
    if kind in ("diff", "sum", "ratio", "cut"):
        a, b = value(src["a"]), value(src["b"])
        return {"diff": a - b, "sum": a + b, "ratio": a / b, "cut": 100 * (1 - a / b)}[kind]
    if kind == "scale":
        return value(src["a"]) * Decimal(str(src["factor"]))
    if kind == "computed":
        return Decimal(SHAPES[src["name"]])
    if kind == "verdict":  # registered rule: |gap| >= margin at the final epoch, same sign at 120 and 140
        scores = json.loads((ROOT / "reports/report4/data/evidence.json").read_text(), parse_float=Decimal)["celeba_fid"]
        margin = value({"kind": "claim", "file": "reports/report4/data/claims.json", "key": "margin"})
        gap = {e: scores[e][src["a"]] - scores[e][src["b"]] for e in ("120", "140", "160")}
        same_sign = all((gap[e] > 0) == (gap["160"] > 0) and gap[e] != 0 for e in ("120", "140"))
        return Decimal(int(abs(gap["160"]) >= margin and same_sign))
    if not src["file"].startswith(ALLOWED):
        errors.append(f"source outside the brief: {src['file']}")
    path = ROOT / src["file"]
    if kind in ("r3row", "r3item"):
        rows = json.loads(path.read_text(), parse_float=Decimal)[src["key"]]
        if kind == "r3row":
            hits = [r for r in rows if r[:len(src["row"])] == src["row"]]
            field = src["col"]
        else:
            hits = [r for r in rows if all(r[k] == v for k, v in src["where"].items())]
            field = src["field"]
        if len(hits) != 1:
            raise SystemExit(f"{src}: {len(hits)} matching rows")
        return Decimal(hits[0][field])
    if kind == "claim":
        entry = json.loads(path.read_text(), parse_float=Decimal)["values"][src["key"]]
        return Decimal(entry["value"])
    with open(path, newline="") as handle:
        hits = [row for row in csv.DictReader(handle)
                if all(row[k] == v for k, v in src["where"].items())]
    if len(hits) != 1:
        raise SystemExit(f"{src}: {len(hits)} matching rows")
    return Decimal(hits[0][src["column"]])


# FFN counts from the layer shapes, independent of make_data.py's module count: JiT-B has
# hidden size 768; SwiGLU maps 768 -> 2 * 2048 -> 768 with biases; R1 has internal width 1200,
# two square factors and no biases; merging removes the factors.
DIM, GATE, WIDTH = 768, int(768 * 4.0 * 2 / 3), 1200
SHAPES = {"swiglu-macs": DIM * 2 * GATE + GATE * DIM, "merged-macs": 2 * DIM * WIDTH,
          "factored-macs": 2 * DIM * WIDTH + 2 * WIDTH * WIDTH,
          "swiglu-params": DIM * 2 * GATE + 2 * GATE + GATE * DIM + DIM,
          "factored-params": 2 * DIM * WIDTH + 2 * WIDTH * WIDTH, "merged-params": 2 * DIM * WIDTH}


def show(x, style):
    if style in ("x0", "f1", "f2", "M1", "M2"):
        if style.startswith("M"):
            x = x / Decimal(10 ** 6)
        places = {"x0": "1", "f1": "0.1", "f2": "0.01", "M1": "0.1", "M2": "0.01"}[style]
        return str(x.quantize(Decimal(places), rounding=ROUND_HALF_EVEN))
    if style in ("f3", "s3"):
        text = str(x.quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN))
        return "+" + text if style == "s3" and x >= 0 else text
    if style in ("int", "comma", "k"):
        if x != x.to_integral_value():
            raise SystemExit(f"{x} is not an integer")
        n = int(x)
        return str(n) if style == "int" else f"{n:,}" if style == "comma" else f"{n // 1000}k"
    if style == "sci":
        exponent = x.adjusted()
        mantissa = (x.scaleb(-exponent)).quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN)
        return f"{mantissa}\\times10^{{{exponent}}}"
    if style == "raw":
        return repr(float(x))
    if style == "verdict":
        return "real" if x else "tie"
    raise SystemExit(f"unknown format {style}")


def main():
    manifest = json.loads((HERE / "data/manifest.json").read_text())
    written = dict(re.findall(r"\\csname talknum@([^\\]+)\\endcsname\{(.*)\}\n",
                              (HERE / "data/numbers.tex").read_text()))
    if set(written) != set(manifest["macros"]):
        errors.append(f"macro sets differ: {set(written) ^ set(manifest['macros'])}")
    for key, spec in manifest["macros"].items():
        expected = show(value(spec["source"]), spec["format"])
        if written.get(key) != expected:
            errors.append(f"macro {key}: numbers.tex has {written.get(key)}, source gives {expected}")
    cells = 0
    for name, table in manifest["tables"].items():
        got = (HERE / "data" / name).read_text().split("\n")
        want = [table["header"]] + [row for row in table["rows"]]
        if len(got) != len(want) + 1 or got[0] != table["header"] or got[-1] != "":
            errors.append(f"table {name} has the wrong shape")
            continue
        for line, row in zip(got[1:], want[1:]):
            pattern, exact = [], []
            for c in row:
                if isinstance(c, str):
                    pattern.append(re.escape(c))
                elif c["format"] == "raw":  # plotted at full precision: compare as numbers
                    pattern.append(r"(\S+)")
                    exact.append(value(c["source"]))
                else:
                    pattern.append(re.escape(show(value(c["source"]), c["format"])))
                cells += not isinstance(c, str)
            match = re.fullmatch(" ".join(pattern), line)
            if not match or any(abs(Decimal(have) - want_value) > abs(want_value) * Decimal("1e-9")
                                for have, want_value in zip(match.groups(), exact)):
                errors.append(f"table {name}: row '{line}' differs from its sources")
    rank = (HERE / "data/rank.dat").read_text().splitlines()[1:]
    scores = [float(line.split()[3]) for line in rank]
    if scores != sorted(scores) or len(scores) != 15:
        errors.append("rank.dat is not 15 models in ascending FID order")
    for copy, source in manifest["strips"].items():
        digest = [hashlib.sha256((base / p).read_bytes()).hexdigest()
                  for base, p in ((HERE, copy), (ROOT, source))]
        if digest[0] != digest[1]:
            errors.append(f"{copy} differs from {source}")
    tex = "\n".join(p.read_text() for p in sorted((HERE / "charts").glob("*.tex"))
                    if not p.read_text().startswith("% direct numbers"))  # numbers typed in by request
    spec_source = (HERE / "make_deck_spec.py").read_text() + (HERE / "make_short_spec.py").read_text()
    tex = "\n".join(line.split("%")[0] if not line.lstrip().startswith("%") else "" for line in tex.splitlines())
    used = set(re.findall(r"\\N\{([^}]+)\}", tex)) | set(re.findall(r"\[\[([a-z0-9-]+)\]\]", spec_source)) | set(re.findall(r"""\bn\[['"]([a-z0-9-]+)['"]\]""", spec_source))
    for key in sorted(used - set(written)):
        errors.append(f"a chart or the deck spec uses undefined number {key}")
    for key in sorted(set(written) - used):
        errors.append(f"number {key} is never used")
    # make_short_spec.py may type numbers in directly (author request, 6 Dec 2026); only the full spec is held to macros.
    for literal in sorted(set(re.findall(r"(?<![\w.{=\-])\d+\.\d{3}(?![\w.])", tex + (HERE / "make_deck_spec.py").read_text())) - LAYOUT):
        errors.append(f"a chart or the deck spec prints the literal {literal}; use a macro")
    for name in set(re.findall(r"data/([\w-]+\.dat)", tex)):
        if name not in manifest["tables"]:
            errors.append(f"talk.tex reads unknown table {name}")
    if errors:
        print("\n".join("FAIL " + e for e in errors))
        return 1
    print(f"OK: {len(written)} macros, {cells} table cells in {len(manifest['tables'])} tables, "
          f"{len(manifest['strips'])} image strips match their sources")
    return 0


if __name__ == "__main__":
    sys.exit(main())
