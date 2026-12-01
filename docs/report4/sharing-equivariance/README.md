# Sharing and equivariance: results

30 November 2026 · [Protocol](protocol.md) (registered before training) · Engineering by Codex ([execution record](execution.md)) · Decision and reading by Claude

**Result.** Against the independent-stage model, the registered rules do not support the hypothesis that sharing biases the FFN toward C8-equivariant fields. Sharing gives the lowest equivariance error at the 20k endpoint, and C8 projection removes its endpoint advantage. It is not the lowest throughout training, and the advantage itself is not stable: Shared leads all four comparators in every bank only at 6k, 18k and 20k.

All 20 runs (five models × four laws, seed 0) reached 20,000 updates. All 400 checkpoints have field metrics, and the 200 checkpoints at every 2,000 updates have original and projected SW2. No job failed and nothing is missing.

## Decision under the registered rules

Every comparison is Shared against one comparator. The headline comparator is Stage, the professor's independent-stage model.

| Comparator | Q1: equivariance error, 5k–20k | Q2: projection at 20k | Q3, mass breaking (W50) | Q3, placement breaking (G30) | Combined reading |
|---|---|---|---|---|---|
| **Stage** | mixed (Shared lower at 11 of 16) | diminishes | mixed | equivariance-specific | **H is not supported at this budget** |
| Stage0 | mixed (9 of 16) | diminishes | mixed | mixed | H is not supported at this budget |
| FreeISRU | mixed (11 of 16) | diminishes | general | general | H is not supported at this budget |
| SwiGLU | supported (13 of 16) | diminishes | general | mixed | W: equivariance is one route, not the whole explanation. G: not covered by the registered table |

Q1 needs Shared to be lower at 13 or more of the 16 checkpoints and on average. The combined table reads "H is not supported" whenever Q1 is mixed. [Full decision record](decision.json)

## Q1: equivariance error during training (Ring8)

Model asymmetry is the professor's rotational-equivariance error. Values are ×1,000.

| | Shared | Stage | Stage0 | FreeISRU | SwiGLU |
|---|---:|---:|---:|---:|---:|
| Mean over 5k–20k | **8.148** | 8.665 | 8.216 | 8.332 | 10.149 |
| At 20k | **4.682** | 5.926 | 5.674 | 6.404 | 7.426 |
| Checkpoints (of 16) where Shared is lower | | 11 | 9 | 11 | 13 |

- Shared has the lowest mean and the lowest endpoint, and it is the lowest of all five at 8 of the 16 checkpoints.
- The margin over the three ODE comparators is small (1% to 6% of the mean) and changes sign from checkpoint to checkpoint.
- Only SwiGLU is consistently worse. SwiGLU also uses a different optimizer, so that row mixes architecture and optimizer.

![Model asymmetry against step, one panel per law](figures/asymmetry.png)

## Q2: projection (Ring8)

D_o is the comparator's SW2 minus Shared's on the original fields. D_p is the same on the C8-projected fields.

| Comparator | D_o at 20k | Banks positive | D_p at 20k | Banks positive | Verdict |
|---|---:|---:|---:|---:|---|
| Stage | +0.024 | 4/4 | −0.003 | 0/4 | diminishes |
| Stage0 | +0.013 | 4/4 | −2.358e−05 | 1/4 | diminishes |
| FreeISRU | +0.022 | 4/4 | −0.005 | 0/4 | diminishes |
| SwiGLU | +0.029 | 4/4 | −0.002 | 0/4 | diminishes |

At 20k the pooled SW2 on Ring8 is:

| | Shared | Stage | Stage0 | FreeISRU | SwiGLU |
|---|---:|---:|---:|---:|---:|
| Original field | **0.072** | 0.096 | 0.086 | 0.094 | 0.101 |
| C8-projected field | 0.024 | 0.021 | 0.024 | **0.019** | 0.022 |

- The professor's predicted pattern holds at the endpoint: after projection the five models lie within 0.005 of each other, and Shared is no longer the best.
- Projection lowers SW2 by a factor of 3.0 to 4.9 for every model. Symmetry-breaking error dominates Ring8 SW2 for all five, not only for the non-shared models.

**The endpoint advantage is not stable over training** (descriptive, no registered gate):

| Step | 10k | 12k | 14k | 16k | 18k | 20k |
|---|---:|---:|---:|---:|---:|---:|
| D_o, Stage | +0.001 | −0.009 | −0.011 | −0.012 | +0.053 | +0.024 |
| D_p, Stage | +0.002 | +0.001 | −0.001 | −0.002 | −0.002 | −0.003 |
| D_o, SwiGLU | −0.001 | −0.002 | −0.032 | −0.017 | +0.012 | +0.029 |

- Against Stage, D_o is positive at 3 of the 6 checkpoints from 10k to 20k, with mean +0.008. Against SwiGLU it is positive at 2 of 6, with mean −0.002.
- Each model's original SW2 moves between about 0.07 and 0.24 over these checkpoints, and the five models move together (all between 0.211 and 0.239 at 16k). This swing is several times the gap between models.
- Over the whole run, Shared leads all four comparators in every bank only at 6k, 18k and 20k (`original_banks_above_shared` in [results.csv](results.csv)). Within 10k–20k it does so only at the last two checkpoints.
- The advantage that H was meant to explain is therefore not a stable property of training, and it comes from one seed.

![Original and projected SW2 against step on Ring8](figures/ring8-sw2.png)

## Q3: targets with broken symmetry

A(law) is the comparator's pooled SW2 minus Shared's at 20k on the original fields. The count is the number of banks in which it is positive.

| Comparator | A(Ring8) | A(W25) | A(W50) | A(G30) | W verdict | G verdict |
|---|---:|---:|---:|---:|---|---|
| Stage | +0.024 (4/4) | −0.007 (1/4) | +0.013 (4/4) | +0.003 (4/4) | mixed | equivariance-specific |
| Stage0 | +0.013 (4/4) | −0.008 (0/4) | +0.008 (4/4) | −3.637e−04 (2/4) | mixed | mixed |
| FreeISRU | +0.022 (4/4) | −0.021 (0/4) | +0.024 (4/4) | +0.020 (4/4) | general | general |
| SwiGLU | +0.029 (4/4) | −0.002 (1/4) | +0.038 (4/4) | +0.009 (4/4) | general | mixed |

- **Mass breaking does not follow H.** The advantage reverses at W25 against all four comparators and returns at W50, at 53% to 133% of its Ring8 size. It does not shrink as the breaking grows.
- **Placement breaking partly follows H.** On G30 the advantage over Stage falls to 15% of its Ring8 size, and Shared's breaking error is higher than Stage's (66.873 against 55.385, ×1,000). FreeISRU does not show this.
- G has one breaking level, so the rule's ordering condition reduces to A(Ring8) > A(G30). This reading of the rule is mine and is coded in `decide.py`.

Breaking error at 20k (×1,000) and the projection penalty (projected minus original SW2):

| Law | Quantity | Shared | Stage | Stage0 | FreeISRU | SwiGLU |
|---|---|---:|---:|---:|---:|---:|
| W50 | Breaking error | 7.489 | 7.555 | 7.314 | 7.184 | 9.116 |
| W50 | Projection penalty | +0.668 | +0.654 | +0.659 | +0.643 | +0.629 |
| G30 | Breaking error | 66.873 | 55.385 | 67.034 | 54.762 | 51.415 |
| G30 | Projection penalty | +0.334 | +0.332 | +0.335 | +0.316 | +0.323 |

- H predicted that an over-symmetric shared model loses the least from projection. The penalties differ by at most 7% across models, and Shared has the largest on W50.
- On G30 every model's field is less asymmetric than the target. Shared and Stage0, the two models that keep one common operator, under-fit the asymmetric part the most and have the highest breaking error. This is the one place where the data matches H's mechanism (descriptive).

![Advantage over Shared at 20k against breaking level](figures/endpoint-advantage.png)

## Answers to the professor's three suggestions

1. **Equivariance error throughout training.** Shared is lowest on average and at the endpoint, but not consistently: it is below the independent-stage model at 11 of 16 checkpoints. It is consistently below SwiGLU only.
2. **Projection of all models.** The generation differences disappear after projection at the endpoint, as predicted. Projection helps every model by a similar factor.
3. **Broken symmetry.** The advantage does not shrink with mass breaking. With placement breaking it shrinks against the independent-stage model and Shared fits the asymmetric part worse, but not against FreeISRU.

Taken together: sharing is associated with a slightly lower symmetry error, but at this budget the evidence does not establish an equivariance bias as the explanation of its Ring8 result, and that result is itself not stable across late checkpoints.

### Every point of the professor's feedback, with its final status (1 December)

The feedback is quoted in full in the [protocol](protocol.md). Each of its claims and suggestions maps to one registered test.

| The professor's point | Test | Result | Evidence |
|---|---|---|---|
| Repeated application of a shared operator may give an inductive bias toward more consistent, more equivariant transformations | Q1: model asymmetry of Shared against Stage, Stage0, FreeISRU and SwiGLU at 16 checkpoints (5k–20k) | Shared is lowest on average and at 20k, but below Stage at only 11 of 16 checkpoints (rule: 13). Mixed against all three ODE comparators; supported against SwiGLU only | [Q1](#q1-equivariance-error-during-training-ring8), [decision.json](decision.json) |
| Weight sharing might reduce symmetry-breaking error compared with independently parameterized FFNs | Breaking error at 20k on Ring8, and on the broken laws | Lowest for Shared on Ring8 (4.682 against 5.926 for Stage, ×1,000); not lowest on W50 or G30 | [Q2](#q2-projection-ring8), [Q3](#q3-targets-with-broken-symmetry) |
| Compare equivariance error of shared iteration, independent-stage iteration and SwiGLU throughout training | Q1 trajectories, with Stage0 and FreeISRU as extra controls | Reported for all five models at every 1,000 updates | [figure](figures/asymmetry.png), [results.csv](results.csv) |
| Apply C8 projection to all models and check whether the generation differences disappear | Q2 on every second checkpoint | At 20k they disappear: all five projected models lie within 0.005 SW2, and Shared's +0.024 lead over Stage becomes −0.003 in every bank | [Q2](#q2-projection-ring8) |
| If sharing lowers equivariance error and its advantage disappears after projection, that explains its benefit | Combined reading, registered in advance | Not met: Q1 is mixed. In addition, the benefit itself is not robust. From 10k to 16k the Stage − Shared gap is zero or negative, and scored at every late checkpoint at matched compute the Ring8 lead reverses against SwiGLU64 and is mixed against Free ISRU | [combined reading](#decision-under-the-registered-rules), [late checkpoints](../late-checkpoints/README.md) |
| Targets with deliberately broken symmetry show whether the advantage is specific to equivariance or a general regularization effect | Q3 on W25, W50 (mass breaking) and G30 (placement breaking) | Against Stage: no shrinkage with mass breaking (−0.007 at W25, +0.013 at W50), so not equivariance-specific; with placement breaking the advantage shrinks to 15% and Shared fits the asymmetric part worse. Against FreeISRU and SwiGLU the mass-breaking verdict is general: the 20k advantage persists | [Q3](#q3-targets-with-broken-symmetry) |

**Answer to the professor.** Sharing is associated with a slightly lower symmetry error, and projection removes the endpoint differences as predicted. But the equivariance error is not consistently lower through training, and against the independent-stage model the advantage does not shrink as mass symmetry is broken. Medians over the 16k, 18k and 20k checkpoints did suggest the predicted shrinkage, so we registered that pattern and tested it on the never-sampled 15k, 17k and 19k checkpoints ([follow-up](../sharing-late/README.md)). It did not replicate: on those checkpoints the shared model has no Ring8 advantage over the other ODE models at all, and its advantage over SwiGLU persists on every law. At this budget and with one seed, the evidence does not support an equivariance bias from sharing; the one consistent advantage, over SwiGLU, is general rather than symmetry-specific.

## Limitations

- One training seed. Bank-level agreement measures sampling noise, not seed-to-seed variation.
- Checkpoint-to-checkpoint variation of SW2 is larger than the gaps between models, so every 20k-only comparison is fragile.
- Synthetic width-64, depth-3 velocity MLPs. Nothing here is an image-model claim.
- SwiGLU keeps its registered Muon optimizer.
- W and G laws keep the reflection about the x-axis. Product16 was not rerun.

## Checks

- Codex's four acceptance checks pass ([execution record](execution.md), [results.json](results.json)):
  - the archived Ring8 arrays are reproduced bitwise;
  - the decomposition residual is at most 4.637e−16 relative;
  - the five Ring8 20k checkpoints equal the archived ones bit for bit;
  - 16 independent NumPy SW2 values agree to 1.110e−16.
- Claude reran `check_targets.py`, `check_replicas.py` and the read-only `verify_collection.py`. All passed, and the table and figures were reproduced byte for byte.
- Claude also compared four table rows with their raw receipts and recomputed one W50 pooled SW2 from the saved samples with separate code (difference 1.249e−16).

## Files and reproduction

- [results.csv](results.csv): one row per law, model and step, at full precision.
- [results.json](results.json): hashes, configuration and acceptance results.
- [decision.json](decision.json): the output of the decision rules.
- Code: `studies/muon_pd_20261102/sharing_trajectory_20261130/`.

```bash
python -B studies/muon_pd_20261102/sharing_trajectory_20261130/decide.py
```

The raw checkpoints, samples and logs are on the Mac mini under `local-archive/workspace/sharing-trajectory-20261130/`, outside Git.
