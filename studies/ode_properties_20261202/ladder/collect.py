"""Publish the 60 matrix entries and all 180 checkpoint-level diagnostics."""
import csv
from pathlib import Path
import statistics
from ladder import (CELLS, DATASETS, DEPTHS, RAW, REPO, STEPS, base, np,
                    read, reference, run_folder, write)

DOC = REPO / "docs/report4/ode-properties"


def collect():
    rows, details = [], []
    for task in DATASETS:
        assert read(RAW/f"{task}-evaluation-complete.json")["rows"] == 90
        for cell, native in CELLS.items():
            for n in DEPTHS:
                checkpoints = []
                for step in STEPS:
                    folder = RAW/"evaluation"/task/cell/str(step)/str(n)
                    r = read(folder/"result.json")
                    assert (r["task"], r["cell"], r["step"], r["depth"]) == (task, cell, step, n)
                    assert base.digest(folder/"arrays.npz") == r["arrays_sha256"]
                    with np.load(folder/"arrays.npz", allow_pickle=False) as z:
                        names = z["flow_names"].tolist()
                    flows = [dict(name=name, norm=r["per_flow_norm"][i], h_norm=r["per_flow_h_norm"][i],
                                  any_negative_count=r["any_negative_step"][i],
                                  any_negative_fraction=r["any_negative_step"][i]/1024,
                                  negative_full_count=r["negative_full_map"][i],
                                  negative_full_fraction=r["negative_full_map"][i]/1024,
                                  singular_full_count=r["singular_full_map"][i])
                             for i, name in enumerate(names)]
                    record = dict(task=task, train=cell, inference_n=n, step=step,
                                  pooled_sw2=r["pooled_sw2"], flows=flows,
                                  arrays=str((folder/"arrays.npz").relative_to(RAW)),
                                  arrays_sha256=r["arrays_sha256"], checkpoint_sha256=r["checkpoint_sha256"],
                                  confirmation_sha256=r["bank_sha256"])
                    details.append(record)
                    checkpoints.append(record)
                flows = [f for c in checkpoints for f in c["flows"]]
                scores = [c["pooled_sw2"] for c in checkpoints]
                total = 1024*len(flows)
                negative = sum(f["any_negative_count"] for f in flows)
                full = sum(f["negative_full_count"] for f in flows)
                rows.append(dict(task=task, train=cell, inference_n=n, native=(n==native),
                                 sw2_16000=scores[0], sw2_18000=scores[1], sw2_20000=scores[2],
                                 median_sw2=statistics.median(scores), flow_inputs=total,
                                 any_negative_count=negative, any_negative_fraction=negative/total,
                                 negative_full_count=full, negative_full_fraction=full/total,
                                 max_norm=max(f["norm"] for f in flows),
                                 max_h_norm=max(f["h_norm"] for f in flows)))
    return rows, details


def markdown(rows):
    lines = ["# S1 solver ladder execution", "",
             "All ten seed-0 runs completed 20,000 updates. Each score is the median of three pooled confirmation SW2 values, at 16k, 18k and 20k. Each checkpoint uses eight 4,096-source banks, the fixed 256 directions and outer Heun128. The Euler-trained models use Euler at every inference depth. All midpoint-trained models use midpoint.", "",
             "| Task | Training solver | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for task in DATASETS:
        for cell in CELLS:
            group = [r for r in rows if (r["task"], r["train"]) == (task, cell)]
            vals = [f'{r["median_sw2"]:.3f}' for r in group]
            lines.append("| " + " | ".join([task, cell, *vals]) + " |")
    lines.extend(["", "## Native-depth fold counts and operator norms", "",
                  "The counts pool six hidden flows, 1,024 inputs per flow and three checkpoints, for 18,432 flow inputs per row. Each input counts once if any solver step reverses orientation. Full-map reversal uses the product of all step signs. The reported norms are the maxima across the same flows and checkpoints.", "",
                  "| Task | Training solver | Any negative step | Fraction | Negative full map | Fraction | Max ‖P‖₂ | Max h‖P‖₂ |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    def fraction(value):
        return f"{value:.2e}" if 0 < value < .0005 else f"{value:.3f}"
    for r in rows:
        if r["native"]:
            lines.append(f'| {r["task"]} | {r["train"]} | {r["any_negative_count"]:,} | '
                         f'{fraction(r["any_negative_fraction"])} | {r["negative_full_count"]:,} | '
                         f'{fraction(r["negative_full_fraction"])} | {r["max_norm"]:.3f} | {r["max_h_norm"]:.3f} |')
    lines.extend(["", "The first 128 sources of each bank contribute one corrected outer state each. Source i supplies the hidden-flow inputs at the first field call of Heun step i (i = 0, …, 127). The sampler runs in float32. Step Jacobians are evaluated in float64 from those observed hidden inputs and the checkpoint operators.", "",
                  "Both native midpoint-4 endpoints reproduce the archived model tensors, runtime buffers, data-generator state and all eight generated banks exactly. The retained live weights use the pinned seed-0 synthetic trainer and archived training splits.", "",
                  "The [CSV](ladder.csv) gives all 60 matrix entries and pooled fold fractions. The [JSON](ladder.json) includes the 180 checkpoint evaluations, per-flow norms and determinant counts, checkpoint hashes and raw array bindings. See the [worker report](../../../handoffs/20261202-odeprop-ladder/round-1-report.md) for commands and verification."])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    rows, details = collect()
    write(DOC/"ladder.json", dict(raw_root=str(RAW), seed=0, weights="live", banks=8,
          samples_per_bank=4096, directions=256, outer_heun_steps=128,
          states_per_flow=1024, updates=list(STEPS), rows=rows, checkpoints=details))
    with (DOC/"ladder.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (DOC/"ladder-execution.md").open("x") as f:
        f.write(markdown(rows))
    print(f"{len(rows)} matrix entries; {len(details)} checkpoint evaluations")
