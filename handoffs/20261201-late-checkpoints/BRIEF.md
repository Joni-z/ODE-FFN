# Score the late Ring8 checkpoints of the equal-compute comparison

1 Dec 2026 · Implementer: Codex · Reviewer: Claude · Protocol: [docs/report4/late-checkpoints/protocol.md](../../docs/report4/late-checkpoints/protocol.md)

## Goal

Every checkpoint listed in the protocol is scored with the equal-compute evaluation, the three endpoints reproduce their published scores, and one table holds every number the protocol's rule needs. Claude applies the rule; you do not.

## Context

- The protocol fixes the checkpoints, the measurement and the rule. Do not change it.
- The equal-compute study: `docs/report4/equal-compute/` (`README.md`, `results.json`, `budget.json`) and its code `studies/muon_pd_20261102/equal_compute_20261122/`. Find there how its eight-bank confirmation scores were produced, and reuse that path.
- Checkpoints:
  - midpoint: `local-archive/workspace/sharing-trajectory-20261130/training/Ring8/state_midpoint4/` (`.../checkpoints/step_0016000.pt` to `step_0020000.pt`);
  - Free ISRU and SwiGLU64 continuations: `local-archive/workspace/report4-equal-compute-20261122/trained/response_screen_20261115/gmm_ring8_2d/`.
  - Verify each file against any hash the existing records hold (for example the 20k midpoint and the two continuation endpoints in `docs/report4/equal-compute/results.json`).
- `local-archive/` exists only in the main checkout, not in your worktree, so use absolute paths under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/`.

## Scope

You may create, in your worktree:
- `studies/muon_pd_20261102/late_checkpoints_20261201/` (a small scoring script and its check);
- `docs/report4/late-checkpoints/results.csv`, `results.json` and `execution.md`. Do not edit `protocol.md`.

Raw outputs go under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/late-checkpoints-20261201/`. Do not modify any existing study directory, any existing file under `local-archive/workspace/`, `reports/`, `refine-logs/`, `STATUS.md`, `task_plan.md` or `notes.md`.

## Requirements

- Score the 12 checkpoints of the protocol on the confirmation stream 2026111800: eight banks of 4,096, Heun128, the existing 256 directions, native inference.
- **Reproduction gate:** the 20k midpoint, the 83,609 Free ISRU and the 69,061 SwiGLU64 endpoints reproduce their pooled SW2 in `docs/report4/equal-compute/results.json` to within 1e−12. If one does not, stop and report.
- `results.csv`: one row per (model, step) with the pooled SW2, the eight bank SW2 values and the checkpoint SHA256, at full precision.
- `results.json`: the same, plus the source hashes and the configuration.
- `execution.md`: commands, timing, host and any deviation.
- An independent NumPy recomputation of the pooled SW2 from saved samples for at least the three endpoints and two non-endpoint checkpoints, to within 1e−12.

## Limits

- Mac mini CPU only, at most three single-threaded workers. Check the load first and stop nothing that is running. No Torch, no 145.
- No training, no new checkpoint, no other evaluation setting.
- Never overwrite a completed raw output.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if an endpoint does not reproduce, a checkpoint is missing or does not match its recorded hash, or a requirement conflicts with the code or the records.
