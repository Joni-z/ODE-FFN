# Sharing and equivariance: trajectories, projection and broken-symmetry targets

30 Nov 2026 · Implementer: Codex · Reviewer: Claude · Protocol: [docs/report4/sharing-equivariance/protocol.md](../../docs/report4/sharing-equivariance/protocol.md)

## Goal

All 20 runs of the protocol (five models × four target laws) are trained on Mac mini with checkpoints every 1,000 updates. Every checkpoint is evaluated as the protocol specifies. One results table holds every number the decision rules need. Claude applies the rules and writes the interpretation; you do not.

## Context

Read first:
- The protocol. It is fixed: models, laws, measurements, cadence and decision rules. Do not change it.
- `AGENTS.md`.
- Pinned synthetic code: `studies/muon_pd_20261102/` (`README.md`, `run.py`, `reference/synthetic/{data,train,models}.py`, `vendor/muon.py`, `data_identity.json`).
- Existing cells and trainers:
  - `studies/muon_pd_20261102/coefficient_20261116/` (`grid.json`, `sharing-grid.json`, `contrast-grid.json` and their trial and evaluate scripts);
  - `studies/muon_pd_20261102/response_screen_20261115/evaluate_screen.py`.
- The symmetry machinery to reuse: `studies/muon_pd_20261102/sharing_symmetry_20261116/` (`common.py` has the group matrices, `Projection`, `decompose` and the kernel checks; also `prepare.py`, `evaluate.py`, `check.py`).
- Results to reproduce: `docs/research-assessments/2026-11-16-ode-mechanism/sharing-symmetry/` (`comparison.json`, `scores.csv`, `execution.md`).
- Archived checkpoints, data and assets: `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/coefficient-20261116/` (for example `cpu-portable/cases/*/step_0020000.pt` and `assets/`). Find the exact training arrays and manifests from `data_identity.json` and the study records.

## Scope

You may create, in your worktree:
- `studies/muon_pd_20261102/sharing_trajectory_20261130/`: code, a grid JSON, checks, a queue and a collector;
- `docs/report4/sharing-equivariance/`: `results.csv`, `results.json`, `execution.md`, `figures/`. Do not edit `protocol.md`.

Raw outputs (checkpoints, arrays, logs) go under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/sharing-trajectory-20261130/`, outside Git. `local-archive/` exists only in the main checkout, not in your worktree, so use these absolute paths.

Do not modify:
- `studies/muon_pd_20261102/reference/`, `vendor/`, or any earlier study directory. Import from them.
- `reports/`, `refine-logs/`, `STATUS.md`, `task_plan.md`, `notes.md`, the CelebA code, and any existing file under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/`.

## Requirements

### Laws and data

- Define W25, W50 and G30 exactly as in the protocol. Each is a `GaussianMixture` spec loaded through `load_distribution`, recorded in a new manifest inside your work directory.
- **Common random numbers.** Generate every training and evaluation array for the broken laws with the same procedure and seeds as the archived Ring8 arrays. Change only the law's parameters.
- **Check:** running your generator with the Ring8 law reproduces every archived Ring8 array bitwise, by SHA256. If the archived arrays were not produced by `GaussianMixture.sample` with a recoverable seed, stop and report what you found (see Stop conditions).

### Training

- Use the five cells of the protocol's Models table: `state_midpoint4`, `stage_operator_midpoint4`, `contrast_operator_midpoint4`, `free_isru` and `swiglu64` (Muon 0.02). Each keeps its archived Ring8 configuration, initialization, optimizer and seed 0.
- Train 20,000 updates and save a full checkpoint every 1,000 updates. Saving checkpoints must not change the training RNG stream.
- **Check:** each Ring8 run's 20k checkpoint equals the archived Ring8 checkpoint of that cell. Bitwise equality is expected if the archived run used the same device type; otherwise report the largest parameter difference and the endpoint SW2 next to the archived value.

### Evaluation

At every checkpoint compute, for each law:
- the field quantities on one fixed field bank per law: total MSE, preserved error, breaking error, model asymmetry, target asymmetry and the five time-bin profiles.
  - Generalize `decompose` so the pulled-back oracle may vary over the orbit.
  - Assert total = preserved + breaking at every evaluation.
  - Bank size and construction follow the sharing-symmetry study's field bank (4,096 base points × 8).

At every second checkpoint compute:
- original and C8-projected SW2 on four banks × 4,096 base sources × 8 rotations, with Heun128 and the existing 256 projection directions. Report bank-level and pooled values.
  - The source arrays are stream 2026112200 and are shared by all laws.
  - Each law has its own target bank, built with common random numbers.
- the nearest-mode mass L1 error for both fields.
- for Ring8, also the native sector-balance metric, so the endpoint can be compared with `comparison.json`.

If the profiled total exceeds 48 hours, apply the protocol's fallback: projected SW2 only at 4k, 8k, 12k, 16k and 20k.

### Queue and records

- Run on Mac mini CPU, or MPS if you verify it gives the same results within float tolerance. State which.
- Check the load first. Do not stop or slow any running process.
- Use at most as many workers as leave the machine responsive. Log progress, PIDs and resource use persistently.
- No automatic restart, and never overwrite completed outputs. A failed run is recorded and reported.
- `results.csv` has one row per (law, model, step) with every protocol quantity at full precision, plus bank-level SW2 columns.
- `results.json` adds hashes for checkpoints, arrays and source files, and the configuration.
- `execution.md` gives the commands, timing, host and every deviation.

### Figures (descriptive only)

1. Model asymmetry against step, one panel per law, five lines.
2. Original and projected SW2 against step on Ring8, five models.
3. A(law) at 20k against breaking level (Ring8 → W25 → W50, plus G30) for each comparator.

## Acceptance checks

- The law, array and oracle checks pass:
  - the generator reproduces the archived Ring8 arrays bitwise;
  - every new oracle matches `GaussianMixture.velocity`;
  - the Ring8 oracle is C8-equivariant to 1e-9.
- The decomposition identity holds at every evaluation, with residual < 1e-10 relative.
- Ring8 20k endpoints reproduce `comparison.json` (bitwise, or reported as above).
- An independent NumPy recomputation reproduces the pooled SW2 of at least the five Ring8 20k endpoints and one checkpoint of each broken law, from saved samples, to within 1e-12.
- All 20 runs reach 20k, and every scheduled evaluation exists. Otherwise each gap is listed.
- `git status` shows only files in scope.

## Stop conditions

Stop with `STATUS: BLOCKED` and numbered questions if:
- the archived Ring8 arrays cannot be regenerated bitwise, so common random numbers cannot be built as specified;
- a Ring8 retrain differs from its archived checkpoint for a reason other than device type;
- the projected total exceeds 48 hours even with the fallback;
- any requirement conflicts with the pinned code or the records.

## Approvals

- The user authorized free use of Mac mini for synthetic work (16–17 Nov). On 30 Nov the user asked that the professor's questions be pursued with engineering done by Codex. This protocol's 20 runs and their evaluations are approved on Mac mini only.
- Not approved: anything on 145 (dispatcher 1477869 stays stopped) or on Torch, any additional run or law, and any change to the protocol.
- Do not commit, push or merge. Leave every change uncommitted in your worktree.
