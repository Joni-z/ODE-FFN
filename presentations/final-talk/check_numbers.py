#!/usr/bin/env python3
"""Fail if any number in the talk differs from its source.

Independent of make_data.py: reads data/manifest.json for the provenance of each macro and
table cell, re-reads the Report 4 sources with its own code, reformats, and compares with the
text of data/numbers.tex and data/*.dat. Also checks that talk.tex takes its numbers from
macros and that the image strips are byte-identical copies.
"""
import csv
import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALLOWED = ("reports/report4/", "docs/report4/sharing-equivariance/results.csv",
           "docs/report4/ode-properties/ladder.csv", "docs/report4/ode-properties/geometry.csv",
           "docs/report4/report4-figures/")
errors = []


def value(src):
    """Exact decimal value of a source locator."""
    kind = src["kind"]
    if kind in ("diff", "sum"):
        a, b = value(src["a"]), value(src["b"])
        return a - b if kind == "diff" else a + b
    if not src["file"].startswith(ALLOWED):
        errors.append(f"source outside the brief: {src['file']}")
    path = ROOT / src["file"]
    if kind == "claim":
        entry = json.loads(path.read_text(), parse_float=Decimal)["values"][src["key"]]
        return Decimal(entry["value"])
    with open(path, newline="") as handle:
        hits = [row for row in csv.DictReader(handle)
                if all(row[k] == v for k, v in src["where"].items())]
    if len(hits) != 1:
        raise SystemExit(f"{src}: {len(hits)} matching rows")
    return Decimal(hits[0][src["column"]])


def show(x, style):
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
        lines = [table["header"]]
        for row in table["rows"]:
            lines.append(" ".join(c if isinstance(c, str) else show(value(c["source"]), c["format"])
                                  for c in row))
            cells += sum(not isinstance(c, str) for c in row)
        if (HERE / "data" / name).read_text() != "\n".join(lines) + "\n":
            errors.append(f"table {name} differs from its sources")
    rank = (HERE / "data/rank.dat").read_text().splitlines()[1:]
    scores = [float(line.split()[3]) for line in rank]
    if scores != sorted(scores) or len(scores) != 15:
        errors.append("rank.dat is not 15 models in ascending FID order")
    for copy, source in manifest["strips"].items():
        digest = [hashlib.sha256((base / p).read_bytes()).hexdigest()
                  for base, p in ((HERE, copy), (ROOT, source))]
        if digest[0] != digest[1]:
            errors.append(f"{copy} differs from {source}")
    tex = "\n".join(p.read_text() for p in [HERE / "talk.tex", *sorted((HERE / "charts").glob("*.tex"))])
    tex = "\n".join(line.split("%")[0] if not line.lstrip().startswith("%") else "" for line in tex.splitlines())
    used = set(re.findall(r"\\N\{([^}]+)\}", tex))
    for key in sorted(used - set(written)):
        errors.append(f"talk.tex uses undefined macro {key}")
    for key in sorted(set(written) - used):
        errors.append(f"macro {key} is never used in talk.tex")
    for literal in sorted(set(re.findall(r"(?<![\w.{=\-])\d+\.\d{3}(?![\w.])", tex))):
        errors.append(f"talk.tex or a chart prints the literal {literal}; use a macro")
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
