# Development and server layout

The canonical repository is [Joni-z/ODE-FFN](https://github.com/Joni-z/ODE-FFN), branch `main`. The root Python files follow the pinned JiT author layout. Results are in [STATUS.md](../STATUS.md).

## Machines

| Machine | Role | Checkout |
|---|---|---|
| Mac mini | coordination, analysis, synthetic runs, Orca workers | `~/Projects/ODEFFN`, worktrees under `~/Projects/ODEFFN-worktrees/` |
| Torch (NYU HPC) | all CelebA training and FID | `/scratch/zz5070/ODE_FFN/` |
| MacBook | the user's reading copy and the authoritative talk files | `~/Documents/NYU/Researches/ODE FFN/ODE-FFN` |

Machines sync through GitHub with fast-forward pulls. The server 145 and the Lenovo machine hold only historical runtimes, and 145 no longer has the code, data or environment.

## Torch layout

| Path under `/scratch/zz5070/ODE_FFN/` | Content |
|---|---|
| `envs/jit-celeba-cu128/` | Python 3.10 and PyTorch 2.7.1 with CUDA 12.8, activated by `scripts/activate_torch.sh` |
| `datasets/celeba/` | aligned CelebA images and the official split |
| `operations/celeba-<study>-<date>/` | one folder per study, holding the frozen source checkout it launched from, preflight and E0 receipts, the launch ledger `training/launch.json` and the Slurm logs |
| `runs/celeba/<date>-<arm>-s0/` | checkpoints, epoch logs and FID receipts of each run |
| `runtimes/celeba128-20261112/` | the frozen source of the November baseline, K1 and K8 runs |
| `ODE-FFN/` | a mutable development checkout |

A queued Slurm job runs the frozen source passed in `ODE_FFN_CODE`, so editing any checkout does not change queued jobs.

## Running a CelebA study

1. Add the arms in `ffn.py` and `util/misc.py`, a `Study` in `util/celeba_ablation.py`, a wrapper `slurm/celeba_<study>.slurm`, and checks under `tests/`.
2. Run the CPU checks, the Torch preflight and E0, which write `readiness.json`, `timing.json` and `E0.json` in `docs/celeba128-<study>-<date>/`. The handoffs for `overparam`, `lr-controls` and `steplr` are worked examples.
3. Merge, clone the merged commit into the study's operations folder on Torch, and run `python -B scripts/submit_celeba_ablation.py --study <study> --submit` with `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`.
4. Register the launch commit in `COMMITS` in `scripts/collect_celeba_ablation.py`, then read progress with `--study <study> status` and write results with `results`.

## Where to make a change

| Change | File |
|---|---|
| FFN block or parameter groups | [ffn.py](../ffn.py), [util/misc.py](../util/misc.py) |
| JiT backbone or native SwiGLU | [model_jit.py](../model_jit.py) |
| Entry point, data and checkpoints | [main_jit.py](../main_jit.py) |
| Objective, EMA and sampler (copied author mathematics) | [denoiser.py](../denoiser.py) |

[UPSTREAM.md](../UPSTREAM.md) records the source boundary. Datasets, environments, checkpoints and raw logs stay on scratch and out of Git.

## Mac mini

The ignored `local-archive/workspace/` holds earlier runs, Python environments, worktrees and local review notes. Commands recorded under the former `~/ode-workspace-prep` path resolve to `~/Projects/ODEFFN/local-archive/workspace`.

The earlier version of this page is archived in [history/2026-12-08-pause](history/2026-12-08-pause/development.md).
