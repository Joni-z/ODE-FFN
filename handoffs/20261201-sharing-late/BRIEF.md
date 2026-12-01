# Sample the odd late checkpoints of the sharing study

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Protocol: [docs/report4/sharing-late/protocol.md](../../docs/report4/sharing-late/protocol.md)

## Goal

Original-field pooled SW2 exists for the 15k, 17k and 19k checkpoints of all 20 sharing-study runs, computed exactly as the sharing study computed it at even checkpoints, in one table. Claude applies the protocol's rule; you do not.

## Context

- The protocol fixes the checkpoints, the measurement and the rule. Do not change it.
- The sharing study you built: `studies/muon_pd_20261102/sharing_trajectory_20261130/` (`evaluate_cell.py`, `prepare.py`, `dispatch_grid.py`, `collect.py`, `verify_collection.py`) and its records in `docs/report4/sharing-equivariance/` (`execution.md`, `results.csv`, `results.json`).
- Raw workspace: `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/sharing-trajectory-20261130/`. The odd-step evaluation directories already exist there with field metrics only. **Do not write into them or into any existing directory of that workspace.**

## Scope

You may create, in your worktree:
- `studies/muon_pd_20261102/sharing_late_20261201/` (a small script that reuses the sharing study's generation and scoring code for `original` mode at the given steps, a dispatcher if needed, and a check);
- `docs/report4/sharing-late/results.csv`, `results.json` and `execution.md`. Do not edit `protocol.md`.

Raw outputs go under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/sharing-late-20261201/`. Do not modify any earlier study directory or the sharing study's code; import from it.

## Requirements

- 60 evaluations: laws Ring8, W25, W50, G30 × models `state_midpoint4`, `stage_operator_midpoint4`, `contrast_operator_midpoint4`, `free_isru`, `swiglu64` × steps 15000, 17000, 19000. Original field only.
- Use the same inputs manifest, source banks, target banks, directions, Heun128 solver and checkpoint loading as `evaluate_cell.py`. Check each checkpoint's hash and identity as it does.
- **Reproduction gate:** before the 60 new evaluations, rerun the original-mode scoring for three existing even checkpoints (Ring8 `state_midpoint4` 20k, W50 `free_isru` 16k, G30 `swiglu64` 18k) through your script and match the pooled SW2 in `docs/report4/sharing-equivariance/results.csv` to within 1e−12. If one does not match, stop.
- `results.csv`: one row per (law, model, step) with pooled SW2, the four bank SW2 values, the mode-mass L1 and the checkpoint SHA256, at full precision.
- `results.json`: the same, with source hashes and configuration. `execution.md`: commands, timing, host and any deviation.
- An independent NumPy recomputation of the pooled SW2 from saved samples for at least five of the new rows, to within 1e−12.

## Limits

- Mac mini CPU only, at most three single-threaded workers; check the load first and stop nothing that is running. No Torch.
- No training, no new checkpoint, no other setting. Never overwrite a completed raw output.
- Do not commit, push or merge.

## Stop conditions

`STATUS: BLOCKED` with numbered questions if the reproduction gate fails, a checkpoint is missing or fails its identity check, or a requirement conflicts with the code or the records.
