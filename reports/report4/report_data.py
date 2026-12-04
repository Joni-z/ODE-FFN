"""Read the committed Report 4 measurements. No model or sampler is loaded."""
import csv
import hashlib
import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROP = "docs/report4/ode-properties/"
WIDE = "docs/celeba128-wide-20261114/"
WIDTH = "docs/celeba128-width-20261130/"
ABLATION = "docs/celeba128-ablation-20261130/"
TWIN = "docs/celeba128-twin-20261201/"
TWIN2 = "docs/celeba128-twin2-20261201/"
GATE = "docs/celeba128-gate-20261202/"
M4 = "docs/report4/celeba128-midpoint/paired-results.json"
N1 = "docs/celeba128-n1-20261202/"
INIT = "docs/celeba128-overparam-20261203/"
LR = "docs/celeba128-lr-controls-20261203/"
K4 = "docs/celeba128-k1-4x-20261203/"
USED = set()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def read(path):
    USED.add(path)
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f)) if path.endswith(".csv") else json.load(f)


MODELS = {
    "native": "Native SwiGLU",
    "G2": "SwiGLU gate integrated by two Euler steps",
    "W3": "Diagonal ISRU operators, width 3071",
    "T": "W3 with linear diagonal operators",
    "N1i-4x": "R1 collapsed at initialization, FFN rate multiplied by four",
    "W2": "Rank-192 ISRU operators, width 2048",
    "R1": "Dense linear operators, width 1200",
    "M4": "Dense ISRU operators, four midpoint steps",
    "K1": "Dense ISRU operators, one Euler step",
    "R4": "SwiGLU narrowed to width 1200",
    "K8": "Frozen response, eighth-order Taylor update",
    "W1": "One dense ISRU operator shared across both maps",
    "N1": "Plain ungated MLP, width 1200",
    "K1-4x": "K1 with four times its FFN learning rate",
    "N1i": "N1 initialized to R1's exact function",
    "N1i-2x": "N1i with twice its FFN learning rate",
    "N2": "Native SwiGLU with a linear factor on its output side",
    "S4": "Native SwiGLU with four times its FFN learning rate",
    "R1-4x": "R1 with four times its FFN learning rate",
    "T2": "W2 with linear low-rank operators",
    "Gexp": "SwiGLU gate integrated by the exact exponential",
}


@cache
def image_scores():
    scores = defaultdict(dict)

    def put(model, epoch, value):
        row = scores[int(epoch)]
        value = float(value)
        if model in row and row[model] != value:
            raise ValueError(f"Conflicting FID for {model} at {epoch}")
        row[model] = value

    for path in [WIDTH + "results.csv", TWIN + "results.csv", WIDE + "continuation-160/matched-FID.csv",
                 N1 + "results.csv", INIT + "results.csv", LR + "results.csv", K4 + "results.csv"]:
        for row in read(path):
            for model, value in row.items():
                if model.startswith(("train_", "fid_")):  # Per-job Addendum 10 accounting, alongside the FID columns.
                    continue
                if model != "epoch" and value:
                    put({"baseline": "native", "N1i_4x": "N1i-4x"}.get(model, model), row["epoch"], value)

    for row in read(WIDE + "FID-curve.csv"):
        put("K" + row["order"], row["epoch"], row["FID50k"])
    for row in read(M4):
        put("M4", row["epoch"], row["results"]["midpoint4"]["fid"])
    for epoch, row in read(TWIN2 + "screen.json")["fid"].items():
        put("T2", epoch, row["receipt"]["fid"])
    for epoch, row in read(GATE + "results-g2.json")["fid"].items():
        put("G2", epoch, row["fid"])
    for epoch, row in read(GATE + "screen.json")["arms"]["swiglu_exp"]["fid"].items():
        put("Gexp", epoch, row["receipt"]["fid"])
    return dict(sorted(scores.items()))


def groups(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def matches(rows, **conditions):
    return [row for row in rows if all(row[k] == v for k, v in conditions.items())]


def fold_pairs():
    """Rebuild each epoch from individual flows, including the spectral norm."""
    rows = matches(read(PROP + "geometry-k14x.csv"), scope="flow")
    result = {}
    for (epoch,), block in groups(rows, "epoch").items():
        pair = {}
        for arm in ["k1", "k14x"]:
            counts = [int(r[arm + "_folded_tokens"]) for r in block]
            pair[arm] = dict(flows=sum(n > 0 for n in counts), folded=sum(counts),
                             tokens=sum(int(r["tokens"]) for r in block), total=len(block),
                             norm=median(float(r[arm + "_norm"]) for r in block))
        result[int(epoch)] = pair
    return dict(sorted(result.items()))


def ladder():
    results = {}
    for r in read(PROP + "ladder.csv"):
        score = median(float(r["sw2_" + str(t)]) for t in read(PROP + "ladder.json")["updates"])
        results[r["task"], r["train"], int(r["inference_n"])] = (score, int(r["any_negative_count"]))
    return results


def rate_grid():
    grid = {}
    for r in read(PROP + "lrgrid-extended.csv"):
        updates = read(PROP + "lrgrid-extended.json")["updates"]
        scores = {stream: median(float(r[f"{stream}_{t}"]) for t in updates)
                  for stream in ["selection", "confirmation"]}
        grid[r["task"], r["cell"], float(r["factor"])] = scores
    return grid


def tuned_ratios(grid):
    ratios = {}
    for task in ["Ring8", "Product16"]:
        best = {}
        for (law, cell, factor), scores in grid.items():
            if law == task and (cell not in best or scores["selection"] < best[cell]["selection"]):
                best[cell] = scores
        for stream in ["selection", "confirmation"]:
            ode = min((best[c] for c in ["midpoint4", "euler1"]), key=lambda s: s[stream])
            ordinary = min((best[c] for c in ["plain", "linear", "swiglu64"]), key=lambda s: s[stream])
            ratios[task, stream] = ode["confirmation"] / ordinary["confirmation"]
    return ratios
