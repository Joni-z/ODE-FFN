# Does the Ring8 lead at matched compute hold across late checkpoints?

1 December 2026 · [Protocol](protocol.md) (registered before any score) · Engineering by Codex ([execution record](execution.md)) · Decision by Claude

**Result: no.** Scored at every late checkpoint, the four-step midpoint model's Ring8 lead **reverses against SwiGLU64** and is **mixed against Free ISRU**. The endpoint comparison in [equal compute](../equal-compute/README.md) (0.071 against 0.085 and 0.091) used the midpoint model's best late checkpoint.

| Model | Late checkpoints | Pooled SW2 at each | Median |
|---|---|---|---:|
| Shared four-step midpoint | 16k, 17k, 18k, 19k, 20k | 0.237, 0.101, 0.090, 0.150, 0.071 | 0.101 |
| Free ISRU | 70k, 75k, 80k, 83,609 | 0.142, 0.125, 0.093, 0.091 | 0.109 |
| SwiGLU64 | 60k, 65k, 69,061 | 0.070, 0.112, 0.085 | 0.085 |

Decision under the registered rule ([decision.json](decision.json)):

| Against | Midpoint median | Control median | Midpoint checkpoints below the control median | Verdict |
|---|---:|---:|---:|---|
| Free ISRU | 0.101 | 0.109 | 3 of 5 | mixed |
| SwiGLU64 | 0.101 | 0.085 | 1 of 5 | reverses |

- The three endpoints reproduce their published scores exactly, including all eight banks.
- An independent NumPy recomputation from saved samples agrees to 4.16e−17 (pooled) and 1.11e−16 (banks).
- The midpoint model's late SW2 ranges from 0.071 to 0.237; the spread within one run is larger than any gap between the runs' endpoints.

## Reading

Report4's one positive result for the ODE structure, the Ring8 lead at matched training compute, is a property of the chosen endpoint. Across the late checkpoints of each run there is no lead over SwiGLU64.

## Limits

One seed; checkpoint spacing differs (1k for midpoint, 5k for the controls); Ring8 only.

## Files

[results.csv](results.csv) and [results.json](results.json) (full precision, bank values, checkpoint hashes) · code in `studies/muon_pd_20261102/late_checkpoints_20261201/` · raw samples under `local-archive/workspace/late-checkpoints-20261201/` (outside Git).

```bash
python -B studies/muon_pd_20261102/late_checkpoints_20261201/decide.py
```
