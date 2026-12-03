"""Collect both streams. Only the selection median enters the learning-rate choice."""
import csv
import json
import statistics
from grid import CELLS, DATASETS, DOC, FACTORS, RAW, STEPS, STREAMS, read, tag, write

SCORES = [f"{split}_{step}" for split in STREAMS for step in STEPS]


def choices(rows):
    # Refuse to resolve an unregistered exact tie or a family with no finite result.
    selected = {}
    for task in DATASETS:
        for cell in CELLS:
            valid = [r for r in rows if (r["task"], r["cell"]) == (task, cell)
                     and r["selection_median"] is not None]
            best = min(r["selection_median"] for r in valid)
            winner, = [r for r in valid if r["selection_median"] == best]
            selected[(task, cell)] = winner["factor"]
    return selected


def collect():
    rows, checkpoints = [], []
    for task in DATASETS:
        assert read(RAW / f"{task}-evaluated.json")["grid_cells"] == 35
        for cell in CELLS:
            for factor in FACTORS:
                name = tag(cell, factor)
                run = read(RAW / "logs" / task / (name + ".json"))
                row = {k: run[k] for k in ("task", "cell", "factor", "lr", "parameters", "status")}
                row.update(reason=run.get("reason"), chosen=False)
                row.update(dict.fromkeys(SCORES + ["selection_median", "confirmation_median",
                                                    "folded_states", "tested_states"]))
                if run["status"] != "failed":
                    counts = []
                    for step in STEPS:
                        path = RAW / "evaluation" / task / name / str(step) / "result.json"
                        ck = read(path)
                        checkpoints.append(ck)
                        for split, data in ck["streams"].items():
                            row[f"{split}_{step}"] = data["pooled_sw2"]
                        counts.extend(ck["streams"]["confirmation"].get("folds_by_flow", []))
                    for split in STREAMS:
                        row[f"{split}_median"] = statistics.median(row[f"{split}_{step}"] for step in STEPS)
                    if cell in ("euler1", "linear"):
                        assert len(counts) == len(STEPS) * 6
                        row.update(folded_states=sum(counts), tested_states=1024*len(counts))
                rows.append(row)
    selected = choices(rows)
    for row in rows:
        row["chosen"] = selected[row["task"], row["cell"]] == row["factor"]
    return rows, checkpoints


def comparisons(rows):
    result = []
    for task in DATASETS:
        for policy in ("base", "tuned"):
            eligible = [r for r in rows if r["task"] == task and r["status"] != "failed"
                        and (r["factor"] == 1 if policy == "base" else r["chosen"])]
            def entry(cell):
                return dict(cell=cell["cell"], factor=cell["factor"], confirmation=cell["confirmation_median"])
            def best(cells):
                group = [r for r in eligible if r["cell"] in cells]
                return entry(min(group, key=lambda r: r["confirmation_median"])) if group else None
            result.append(dict(task=task, rates=policy, O=best(("euler1", "midpoint4")),
                               C=best(("plain", "linear", "swiglu64")),
                               SN1=best(("S-N1",)), SR1=best(("S-R1",))))
    return result


def markdown(rows, summary):
    lines = ["# S2 synthetic learning-rate grid", "",
             "Each entry gives selection / confirmation pooled SW2. Bold entries mark the factor with "
             "the lowest selection median for that architecture and task. Each median uses live weights at "
             "16k, 18k and 20k updates. Lower is better.", "",
             "| Task | Cell | Parameters | ×0.5 | ×1 | ×2 | ×4 | ×8 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for task in DATASETS:
        for cell in CELLS:
            group = [r for r in rows if (r["task"], r["cell"]) == (task, cell)]
            values = []
            for r in group:
                v = ("failed" if r["status"] == "failed" else
                     f'{r["selection_median"]:.3f} / {r["confirmation_median"]:.3f}')
                values.append(f"**{v}**" if r["chosen"] else v)
            lines.append(f'| {task} | {cell} | {group[0]["parameters"]:,} | ' + " | ".join(values) + " |")
    lines += ["", "## Confirmation comparisons", "",
              "O is the lower confirmation score of the two ISRU cells. C is the lowest of plain, linear "
              "and SwiGLU. The two Xavier-initialized controls use the same six W draws.", "",
              "| Task | Rates | O (cell, factor) | C (cell, factor) | S-N1 (factor) | S-R1 (factor) |",
              "|---|---|---|---|---|---|"]
    for item in summary:
        values = []
        for k in ("O", "C", "SN1", "SR1"):
            x = item[k]
            values.append("failed" if x is None else f'{x["confirmation"]:.3f} ({x["cell"]}, ×{x["factor"]:g})')
        lines.append(f'| {item["task"]} | {item["rates"]} | ' + " | ".join(values) + " |")
    lines += ["", "## Euler folds on the confirmation stream", "",
              "Counts sum negative step determinants over six flows and three checkpoints. Each flow "
              "uses 1,024 indexed states per checkpoint, giving 18,432 trials per cell. The linear "
              "Jacobian is constant within a flow and checkpoint.", "",
              "| Task | Cell | ×0.5 | ×1 | ×2 | ×4 | ×8 |", "|---|---|---:|---:|---:|---:|---:|"]
    for task in DATASETS:
        for cell in ("linear", "euler1"):
            counts = [r["folded_states"] for r in rows if (r["task"], r["cell"]) == (task, cell)]
            lines.append(f"| {task} | {cell} | " + " | ".join("failed" if n is None else f"{n:,}" for n in counts) + " |")
    trained = sum(r["status"] == "trained" for r in rows)
    reused = sum(r["status"] == "reused" for r in rows)
    failed = sum(r["status"] == "failed" for r in rows)
    lines += ["", f"New completed trainings: {trained}. Reused S1 trainings: {reused}. Failed trainings: {failed}.",
              "Each task uses model seed 0, batch size 512, and AdamW at 3e-4 times the listed factor for every parameter. "
              "Each stream uses eight banks of 4,096 samples, 256 directions and Heun128. SwiGLU uses the pinned "
              "nominal width 64 (42 gate channels). The plain and linear controls use the original P draws. "
              "S-R1 adds two residual linear maps to each S-N1 block.", "",
              "Full precision and checkpoint-level bindings are in [lrgrid.csv](lrgrid.csv) and [lrgrid.json](lrgrid.json). "
              "Commands and verification are in the [worker report](../../../handoffs/20261203-synthetic-lr-grid/round-1-report.md).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    rows, checkpoints = collect()
    summary = comparisons(rows)
    with (DOC / "lrgrid.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(DOC / "lrgrid.json", dict(raw_root=str(RAW), seed=0, weights="live", updates=list(STEPS),
                                  outer_heun_steps=128, banks=8, samples_per_bank=4096, directions=256,
                                  streams=STREAMS, rows=rows, comparisons=summary, checkpoints=checkpoints))
    with (DOC / "lrgrid-execution.md").open("x") as f:
        f.write(markdown(rows, summary))
    print(json.dumps(dict(cells=len(rows), checkpoints=len(checkpoints), choices=sum(r["chosen"] for r in rows))))
