# What does a hidden ODE add to an FFN?

3 December 2026 · [Derivations](derivations.md) · [Registered experiments](protocol.md) · [Literature](literature.md) · Engineering by Codex, reading by Claude

| Experiment | State | Reading |
|---|---|---|
| S1 solver ladder | done ([execution](ladder-execution.md), [table](ladder.csv), [review](../../../handoffs/20261202-odeprop-ladder/REVIEW.md)) | prediction held in all eight cells it covers |
| E1, E2, E6 (collapse, linear replacement, noise) | running | |
| E3, E4, E5 (folds, diagonal, solver order) | running | |
| N1 (the shell without its operator) | training on Torch | |

## S1: training through enough solver steps gives a block that solves its own ODE

Ring8 and Product16, width 64, seed 0, 20,000 updates. Ten trainings: Euler with 1 step, midpoint with 1, 2, 4 and 8. Each model is then solved with N = 1 to 32 steps at inference. Scores are median pooled SW2 over the 16k, 18k and 20k checkpoints, eight confirmation banks.

| Trained with | Ring8: SW2 at the trained N | at N = 32 | Product16: at the trained N | at N = 32 | Folded inputs (Ring8, Product16) | Reading, both tasks |
|---|---:|---:|---:|---:|---:|---|
| Euler 1 | 0.109 | 0.319 | 0.058 | 0.621 | 10.4%, 19.5% | trained to one map |
| Midpoint 1 | 0.098 | 0.144 | 0.056 | 0.129 | 0, 0 | trained to one map |
| Midpoint 2 | 0.115 | 0.127 | 0.058 | 0.066 | 0, 0 | partial |
| Midpoint 4 | 0.090 | 0.091 | 0.061 | 0.059 | 0, 0 | solver-consistent |
| Midpoint 8 | 0.089 | 0.089 | 0.060 | 0.060 | 0, 0 | solver-consistent |

- **The registered prediction holds in all eight cells it covers**, on both tasks: Euler 1 and midpoint 1 are trained to one map, and midpoint 4 and 8 are solver-consistent. Midpoint 2 is partial (+10.9% and +12.5%), which no prediction covered.
- **Folds appear only in the Euler-trained models.** Every fold is a token with a real eigenvalue of `P D(y)` below −1 ([P8](derivations.md)). In the midpoint-1 models no token has such an eigenvalue, although `h‖P‖` is 3.1, far above the sufficient bound of P3. The bound is sufficient, not necessary.
- **No quality difference is claimed.** At their own trained N the five Product16 models score 0.056 to 0.061, and the Ring8 scores move by more between checkpoints (0.065 to 0.237) than between models. Solving the ODE faithfully neither helps nor hurts measurably here. This comparison has no registered reading.
- **Limit.** One seed per cell, small velocity MLPs. Two tasks agree, but they share the trainer and the sampler.

Claude rerun of the [verifier](../../../studies/ode_properties_20261202/ladder/verify.py) passes. The midpoint-4 cells reproduce the archived weights and samples bit for bit.
