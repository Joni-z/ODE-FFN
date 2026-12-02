# Blind review of the ODE insight readings

2 Dec 2026 · Reviewers: two workers that took no part in the study, working separately · Coordinator: Claude · Protocol: [docs/report4/ode-insight/protocol.md](../../docs/report4/ode-insight/protocol.md)

## Goal

One report per reviewer that applies the registered readings to the raw tables and says what the data do and do not support. The coordinator compares both reports with its own reading.

## Read

- `docs/report4/ode-insight/protocol.md`, with both amendments.
- The tables in `docs/report4/ode-insight/`: `operators.csv`, `flow.csv`, `consistency.csv`, `consistency-fp32.csv`, `midpoint-consistency.csv`, `m4-flow.csv`, `generative-fid.csv`, `generative-trajectory.csv`.
- `ffn.py` for the operators (`ISRU_DLayer`, `LinearLayer`, `MidpointLayer`, `DiagonalOperator`, `TwoFlowFFN`).
- `execution.md` in the same folder, only for definitions of measured quantities.

## Do not read before your report is written

`docs/report4/ode-insight/README.md`, `STATUS.md`, `task_plan.md`, `reports/report4/`, commit messages of 2 December, and the other reviewer's report. They hold the coordinator's conclusions.

## Questions

1. Recompute every registered reading (H1, H2, C, Amendment 1, Amendment 2A and 2B) from the tables. Give the number, the threshold and the verdict.
2. For each reading, could it come out as it did for a trivial reason? Name the reason and the control that would exclude it, and say whether that control exists in the tables.
3. Which statements about "what the ODE in these blocks does" are supported, which are only consistent with the data, and which are not supported?
4. List every problem in the design, the metrics or the tables that could mislead a reader.

## Scope

- Analysis on this Mac only, standard library or `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python`. At most two CPU threads.
- No SSH, no Torch, no training, no network.
- Write only your report: `handoffs/20261202-ode-insight-review/report-<agent>.md` in your own worktree, with `<agent>` being `claude` or `antigravity`. Change nothing else. Do not commit, push or merge.

## Report

`STATUS: DONE | BLOCKED | FAILED`, then the answers to the four questions, then the exact commands or scripts that produced your numbers. At most two pages. Say plainly where you are unsure.
