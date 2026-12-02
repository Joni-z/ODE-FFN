# Ring8 trajectories: no clear advantage for the shared ODE model

2 December 2026 · [Protocol](protocol.md) · [Execution record](execution.md) · [Table](results.csv) · [Review](../../../handoffs/20261202-ring8-trajectories/REVIEW.md) · Engineering by Codex, reading by Claude

**Registered reading: mixed against all four comparators.** The shared four-step midpoint model does not generate straighter and smoother Ring8 trajectories than the ordinary or independent-stage models.

Median over the six checkpoints from 15k to 20k, seed 0, 2,048 sources, Heun128:

| | Straightness | Turning (rad) | Jacobian norm |
|---|---:|---:|---:|
| Shared | 0.860 | 0.039 | 2.552 |
| Stage | 0.860 | 0.040 | 2.556 |
| Stage0 | 0.859 | 0.039 | 2.553 |
| FreeISRU | 0.860 | 0.039 | 2.650 |
| SwiGLU | 0.860 | 0.034 | 2.552 |
| Exact field | 0.858 | 0.030 | 2.623 |

Checkpoints out of six at which the metric favours Shared (the rule needs at least 5 for all three):

| Against | Straightness | Turning | Jacobian norm | Reading |
|---|---:|---:|---:|---|
| Stage | 3 | 5 | 3 | mixed |
| Stage0 | 5 | 3 | 4 | mixed |
| FreeISRU | 4 | 4 | 6 | mixed |
| SwiGLU | 2 | 0 | 3 | mixed |

- SwiGLU turns less than Shared at all six checkpoints and is closer to the exact field. FreeISRU has a larger Jacobian norm than Shared at all six. Neither has a registered reading.
- Lower is not better by itself: the exact field has a larger Jacobian norm than most models.
- One seed, Ring8 only. The six checkpoints come from one trajectory per model and are not independent.
