# Does the Ring8 lead at matched compute hold across late checkpoints?

Registered 1 December 2026, before any new evaluation. Engineering by Codex ([handoff](../../../handoffs/20261201-late-checkpoints/BRIEF.md)); decision by Claude.

## Why

Report4 states one positive result for the ODE structure: at matched training compute, the shared four-step midpoint model has a lower Ring8 SW2 than Free ISRU and SwiGLU (0.071 against 0.091 and 0.085; [equal compute](../equal-compute/README.md)). That comparison uses one endpoint per model. The sharing study then showed that on Ring8 each model's SW2 moves by more than the gaps between models from one late checkpoint to the next ([sharing study](../sharing-equivariance/README.md)). This check asks whether the lead survives when every late checkpoint is scored.

## Hypothesis

The midpoint model's Ring8 lead at matched compute holds across the late checkpoints of each run, not only at the endpoints.

## Checkpoints (all exist; nothing is trained)

"Late" is the last 20% of each run's updates.

| Model | Run | Checkpoints |
|---|---|---|
| Shared four-step midpoint (`state_midpoint4`, AdamW 3e-4) | 20,000 updates; the sharing study's seed-0 retrain, bitwise equal to the archived run at 20k | 16k, 17k, 18k, 19k, 20k |
| Free ISRU (AdamW 3e-4) | equal-compute continuation to 83,609 updates | 70k, 75k, 80k, 83,609 |
| SwiGLU64 (Muon 0.02) | equal-compute continuation to 69,061 updates | 60k, 65k, 69,061 |

## Measurement

Exactly the equal-compute evaluation: confirmation stream 2026111800, eight banks of 4,096 samples, Heun128, 256 fixed projection directions, pooled SW2, native inference (four midpoint steps for the ODE model). The three endpoint scores must reproduce the published values (0.071, 0.091, 0.085 at full precision).

## Decision rule, fixed now

For each ordinary control c, let m_c be the median of c's late-checkpoint SW2.

- **Holds** against c: the midpoint median is below m_c, and at least 4 of the 5 midpoint checkpoints are below m_c.
- **Reverses** against c: the midpoint median is above m_c, and at most 1 of the 5 midpoint checkpoints is below m_c.
- Otherwise **mixed**.

The per-checkpoint scores and the eight bank values of each are reported in full.

## Limits stated in advance

- One seed. Checkpoint spacing differs between runs (1k for midpoint, 5k for the controls).
- Ring8 only, because the claim under test is Ring8-only.
