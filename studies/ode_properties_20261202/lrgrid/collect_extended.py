"""Write the eight-factor tables and select each architecture's factor on selection only."""
import csv
from statistics import median

from run_extended import ALL_FACTORS, NEW_FACTORS, RAW, S2_RAW, s2_bindings
from collect_grid import SCORES, choices, comparisons
from grid import CELLS, DATASETS, DOC, STEPS, STREAMS, read, tag, write


def collect():
    old = read(DOC / "lrgrid.json")
    assert s2_bindings() == read(RAW / "probe.json")["original_tables"]
    assert old["raw_root"] == str(S2_RAW) and len(old["rows"]) == 70
    rows = [dict(r, source_round="S2") for r in old["rows"]]
    checkpoints = [dict(c, source_round="S2") for c in old["checkpoints"]]
    for task in DATASETS:
        assert read(RAW / f"{task}-evaluated.json")["grid_cells"] == 21
        for cell in CELLS:
            for factor in NEW_FACTORS:
                name = tag(cell, factor)
                run = read(RAW / "logs" / task / (name + ".json"))
                r = {k: run[k] for k in ("task", "cell", "factor", "lr", "parameters", "status")}
                r.update(reason=run.get("reason"), chosen=False, source_round="S2b")
                r.update(dict.fromkeys(SCORES + ["selection_median", "confirmation_median",
                                                 "folded_states", "tested_states"]))
                if r["status"] == "trained":
                    folds = []
                    for step in STEPS:
                        ck = read(RAW / "evaluation" / task / name / str(step) / "result.json")
                        checkpoints.append(dict(ck, source_round="S2b"))
                        for split in STREAMS:
                            r[f"{split}_{step}"] = ck["streams"][split]["pooled_sw2"]
                        folds.extend(ck["streams"]["confirmation"].get("folds_by_flow", []))
                    for split in STREAMS:
                        r[f"{split}_median"] = median(r[f"{split}_{step}"] for step in STEPS)
                    if cell in ("linear", "euler1"):
                        assert len(folds) == 18
                        r.update(folded_states=sum(folds), tested_states=18432)
                else:
                    assert r["status"] == "failed"
                rows.append(r)
    rows.sort(key=lambda r: (list(DATASETS).index(r["task"]), CELLS.index(r["cell"]), r["factor"]))
    assert len(rows) == len({(r["task"], r["cell"], r["factor"]) for r in rows}) == 112
    selected = choices(rows)
    for r in rows:
        r["chosen"] = r["factor"] == selected[r["task"], r["cell"]]
    edges = [dict(task=t, cell=c) for (t, c), f in selected.items() if f == min(ALL_FACTORS)]
    constants = {k: old[k] for k in ("seed", "weights", "updates", "outer_heun_steps", "banks",
                                      "samples_per_bank", "directions", "streams")}
    return dict(**constants, raw_roots=dict(S2=str(S2_RAW), S2b=str(RAW)), s2_sha256=s2_bindings(),
                factors=list(ALL_FACTORS), new_factors=list(NEW_FACTORS), rows=rows,
                comparisons=comparisons(rows), lowest_factor_choices=edges, checkpoints=checkpoints)


def markdown(data):
    rows = data["rows"]
    added = [r for r in rows if r["source_round"] == "S2b"]
    finished = sum(r["status"] == "trained" for r in added)
    lines = ["# S2b extended synthetic learning-rate grid", "",
             f"S2b completed {finished} of 42 new seed-0 trainings. The eight-factor grid includes "
             "the 70 S2 configurations. Each entry is the median pooled SW2 over live checkpoints "
             "at 16k, 18k and 20k. Each stream pools eight 4,096-sample banks at native depth, "
             "with outer Heun128 and 256 directions. Bold marks the selection-stream choice in both tables.", ""]
    header = "| Task | Model | Parameters | " + " | ".join(f"×{f:g}" for f in ALL_FACTORS) + " |"
    for split in STREAMS:
        lines += [f"## {split.capitalize()} SW2", "", header, "|---|---|" + "---:|" * 9]
        for task in DATASETS:
            for cell in CELLS:
                group = [r for r in rows if (r["task"], r["cell"]) == (task, cell)]
                values = []
                for r in group:
                    val = r[f"{split}_median"]
                    text = "failed" if val is None else f"{val:.3f}"
                    values.append(f"**{text}**" if r["chosen"] else text)
                lines.append(f'| {task} | {cell} | {group[0]["parameters"]:,} | ' + " | ".join(values) + " |")
        lines.append("")
    lines += ["## Confirmation comparisons", "",
              "O is the better of the two ISRU cells by confirmation score. C is the best of plain, "
              "linear and SwiGLU at their respective rates. The two shell controls are listed separately.", "",
              "| Task | Rates | O (model, factor) | C (model, factor) | S-N1 (factor) | S-R1 (factor) |",
              "|---|---|---|---|---|---|"]
    for item in data["comparisons"]:
        values = []
        for label in ("O", "C", "SN1", "SR1"):
            e = item[label]
            if e is None:
                values.append("failed")
                continue
            descriptor = f'{e["cell"]}, ' if label in ("O", "C") else ""
            values.append(f'{e["confirmation"]:.3f} ({descriptor}×{e["factor"]:g})')
        lines.append(f'| {item["task"]} | {item["rates"]} | ' + " | ".join(values) + " |")
    lines += ["", "## Euler folds", "",
              "Each count is the number of negative step determinants among 18,432 confirmation flow "
              "inputs across three checkpoints. The linear Jacobian is constant within a flow and checkpoint.", "",
              header.replace("Parameters | ", ""), "|---|---|" + "---:|" * 8]
    for t in DATASETS:
        for c in ("linear", "euler1"):
            counts = [r["folded_states"] for r in rows if (r["task"], r["cell"]) == (t, c)]
            lines.append(f"| {t} | {c} | " + " | ".join("failed" if n is None else f"{n:,}" for n in counts) + " |")
    lines.append("")
    edge = data["lowest_factor_choices"]
    if edge:
        names = ", ".join(f'{r["task"]} {r["cell"]}' for r in edge)
        lines += [f"The grid is still truncated for {len(edge)} of 14 choices. "
                  f"These selected the lowest factor (×0.0625): {names}.", ""]
    else:
        lines += ["All 14 selected rates exceed the lowest factor (×0.0625).", ""]
    lines += ["[Full-precision CSV](lrgrid-extended.csv) · [Checkpoint bindings](lrgrid-extended.json) · "
              "[Round 2 report](../../../handoffs/20261203-synthetic-lr-grid/round-2-report.md)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    data = collect()
    with (DOC / "lrgrid-extended.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data["rows"][0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data["rows"])
    write(DOC / "lrgrid-extended.json", data)
    with (DOC / "lrgrid-extended-execution.md").open("x") as f:
        f.write(markdown(data))
    print(dict(rows=len(data["rows"]), checkpoints=len(data["checkpoints"]),
               choices=sum(r["chosen"] for r in data["rows"]), lowest=data["lowest_factor_choices"]))
