# Does the sharing advantage shrink with broken symmetry once checkpoint noise is reduced?

1 December 2026 · [Protocol](protocol.md) (registered before any of these checkpoints was sampled) · Engineering by Codex ([execution record](execution.md)) · Decision by Claude

**Result: the pattern seen on the even checkpoints does not replicate.** On the never-sampled 15k, 17k and 19k checkpoints, Shared has no Ring8 advantage over Stage, Stage0 or FreeISRU, so the rule is not applicable against them. Against SwiGLU, Shared is ahead on all four laws by similar amounts, which the rule classes as a general effect, not an equivariance-specific one.

## Decision

A_med = median SW2 of the comparator minus median SW2 of Shared over 15k, 17k and 19k. Positive means Shared is better. [decision.json](decision.json)

| Comparator | Ring8 | W25 | W50 | G30 | Mass breaking | Placement breaking |
|---|---:|---:|---:|---:|---|---|
| **Stage** | −0.009 | +0.011 | +0.015 | +0.015 | not applicable (A_med(Ring8) ≤ 0) | not applicable |
| Stage0 | −0.017 | −0.010 | +0.001 | +0.018 | not applicable | not applicable |
| FreeISRU | −0.003 | +0.006 | −0.003 | +0.008 | not applicable | not applicable |
| SwiGLU | +0.017 | +0.025 | +0.021 | +0.025 | contradicts H (general) | not confirmed |

For comparison, the same statistic on 16k, 18k and 20k, which motivated this test, was +0.053, +0.040, +0.037 and +0.015 on Ring8. Between the even and the odd checkpoints the Ring8 advantage over the three ODE comparators changes sign.

## Scores (pooled original-field SW2 at 15k / 17k / 19k, then the median)

| Law | Shared | Stage | Stage0 | FreeISRU | SwiGLU |
|---|---|---|---|---|---|
| Ring8 | 0.133 / 0.095 / 0.169 (0.133) | 0.124 / 0.100 / 0.173 (0.124) | 0.116 / 0.103 / 0.175 (0.116) | 0.130 / 0.121 / 0.173 (0.130) | 0.150 / 0.115 / 0.173 (0.150) |
| W25 | 0.103 / 0.089 / 0.160 (0.103) | 0.114 / 0.083 / 0.173 (0.114) | 0.092 / 0.077 / 0.162 (0.092) | 0.109 / 0.089 / 0.186 (0.109) | 0.128 / 0.089 / 0.177 (0.128) |
| W50 | 0.101 / 0.116 / 0.148 (0.116) | 0.114 / 0.131 / 0.150 (0.131) | 0.110 / 0.116 / 0.155 (0.116) | 0.100 / 0.113 / 0.160 (0.113) | 0.108 / 0.136 / 0.153 (0.136) |
| G30 | 0.085 / 0.100 / 0.194 (0.100) | 0.096 / 0.115 / 0.194 (0.115) | 0.092 / 0.118 / 0.185 (0.118) | 0.088 / 0.108 / 0.202 (0.108) | 0.124 / 0.098 / 0.219 (0.124) |

## Reading

- The even-checkpoint pattern was checkpoint noise. With independent checkpoints from the same trajectories, the shared model is not better than the other ODE models on symmetric Ring8, so there is no symmetry-specific advantage to shrink.
- Shared is consistently ahead of SwiGLU64 on every law, symmetric or not. SwiGLU64 also uses a different optimizer (Muon), so this row mixes architecture and optimizer.
- This adds to the sharing study's registered answer: the evidence does not support an equivariance bias from sharing.

## Checks

- Three even checkpoints were rescored through the new script first and reproduce the published SW2 exactly.
- Independent NumPy recomputation from saved samples for five new rows agrees to 1.39e−17.
- All 60 evaluations completed on the first attempt; 2 h 10 min on the Mac mini with three CPU workers.

## Files

[results.csv](results.csv) · [results.json](results.json) · code in `studies/muon_pd_20261102/sharing_late_20261201/` · raw samples under `local-archive/workspace/sharing-late-20261201/` (outside Git).

```bash
python -B studies/muon_pd_20261102/sharing_late_20261201/decide.py
```
