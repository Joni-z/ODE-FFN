# Does the sharing advantage shrink with broken symmetry once checkpoint noise is reduced?

Registered 1 December 2026, before any of the checkpoints below is sampled. Engineering by Codex ([handoff](../../../handoffs/20261201-sharing-late/BRIEF.md)); decision by Claude.

## Why, and what has already been seen

The registered Q3 of the [sharing study](../sharing-equivariance/README.md) compared Shared with each comparator at the 20k endpoint only. The [late-checkpoint check](../late-checkpoints/README.md) then showed that on Ring8 a single checkpoint's SW2 moves by more than the gaps between models.

**Observed before this registration (descriptive, not a test).** Using the median original-field SW2 over the sharing study's three late sampled checkpoints (16k, 18k, 20k), the advantage A_med = median(comparator) − median(Shared) is:

| Comparator | Ring8 | W25 | W50 | G30 |
|---|---:|---:|---:|---:|
| Stage | +0.053 | +0.015 | +0.002 | +0.003 |
| Stage0 | +0.040 | +0.023 | −0.010 | +0.008 |
| FreeISRU | +0.037 | +0.001 | −0.015 | +0.014 |
| SwiGLU | +0.015 | −0.017 | −0.001 | +0.003 |

Against Stage, Stage0 and FreeISRU the advantage is largest on Ring8 and shrinks as mass symmetry is broken, the pattern the equivariance hypothesis (H) predicts. This pattern was found after looking at the data, so it is not evidence by itself. This protocol tests it on checkpoints that have never been sampled.

## Test

- **Checkpoints:** 15k, 17k and 19k of all 20 runs (five models × four laws). They exist (checkpoints every 1,000 updates) but have only field metrics, no SW2.
- **Measurement:** exactly the sharing study's original-field generation: the four banks of 4,096 base sources × 8 rotations (stream 2026112200), Heun128, the 256 fixed directions, each law's own target banks, pooled SW2. Projected SW2 is not needed.
- **Statistic:** for each law and comparator c, A_med(law) = median over {15k, 17k, 19k} of SW2(c) minus the same median for Shared.

## Decision rule, fixed now

Applicable against c only if A_med(Ring8) > 0.

- **Mass breaking confirms H** against c if A_med(Ring8) > A_med(W25) > A_med(W50) and A_med(W50) ≤ 0.25·A_med(Ring8).
- **Placement breaking confirms H** against c if A_med(G30) ≤ 0.25·A_med(Ring8).
- **Contradicts H** (a general effect) against c if A_med(W50) ≥ 0.75·A_med(Ring8).
- Otherwise not confirmed.

The headline comparator is Stage, as in the original protocol. The three odd checkpoints decide; the even ones above are reported alongside but do not enter the rule.

## Limits stated in advance

- One seed; three checkpoints per run decide.
- The odd checkpoints come from the same trajectories as the even ones, so they are not independent runs. They are independent samples of checkpoint noise only.
- This does not change the registered Q1–Q3 verdicts of the sharing study.
