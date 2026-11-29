# Does sharing bias the ODE FFN toward equivariant fields?

Registered 30 November 2026, before any new training. It answers the professor's feedback on Report3. Engineering is by Codex ([handoff](../../../handoffs/20261130-sharing-equivariance/BRIEF.md)); planning, review and interpretation are by Claude.

## The professor's feedback (verbatim)

> The Ring8 symmetry results are particularly interesting. One hypothesis worth investigating is whether the ODE-inspired architecture, through repeated application of a shared operator, provides an inductive bias toward learning more consistent and potentially more equivariant transformations. Although linear ODEs do not inherently guarantee rotational equivariance, weight sharing might reduce symmetry-breaking errors compared with independently parameterized FFNs. It might be worth comparing the rotational-equivariance errors of shared ODE iteration, independent-stage iteration, and conventional SwiGLU throughout training. It would also be useful to apply C8 projection to all three models and check whether their generation-performance differences disappear. If sharing reduces equivariance error and its advantage diminishes after projection, this would provide a concrete explanation for its benefit. Testing distributions with deliberately broken symmetry could further determine whether the advantage is specific to equivariance or reflects a more general regularization effect.

## Hypothesis and its competitor

**H (equivariance bias).** Repeating one shared operator inside the FFN biases training toward C8-equivariant velocity fields. The shared model's generation advantage on Ring8 comes from its lower symmetry-breaking error.

**G (general regularization).** Sharing helps for a reason that does not depend on the target's symmetry, for example fewer effective degrees of freedom or smoother optimization.

H and G make different predictions:

| Test | H predicts | G predicts |
|---|---|---|
| Q1: equivariance error during training, symmetric Ring8 | Shared is lowest throughout training | No particular ordering is required |
| Q2: C8 projection of every model, symmetric Ring8 | The shared model's SW2 advantage largely disappears | The advantage survives projection |
| Q3: targets with deliberately broken C8 symmetry | The advantage shrinks as the breaking grows; the shared model under-fits the asymmetric part | The advantage persists at a similar size |

## What the record already shows

These are the 20k-update endpoints on Ring8 from the [sharing-symmetry study](../../research-assessments/2026-11-16-ode-mechanism/sharing-symmetry/analysis-report.md): seed 0, four orbit banks of 4,096 base points × 8 rotations, Heun128.

| Model | Original SW2 | C8-projected SW2 | Breaking MSE ×1,000 | Preserved MSE ×1,000 | Mode-mass L1 |
|---|---:|---:|---:|---:|---:|
| Shared P, four-step midpoint | **0.072** | 0.024 | **4.682** | 5.595 | **0.031** |
| Released stage P | 0.096 | 0.021 | 5.926 | 5.072 | 0.039 |
| Free ISRU | 0.094 | **0.019** | 6.404 | 4.971 | 0.045 |
| SwiGLU64 | 0.101 | 0.022 | 7.426 | 4.884 | 0.049 |

- At this one endpoint, both parts of H already hold on Ring8:
  - sharing has the lowest breaking error;
  - after projection the stage-minus-shared gap goes from +0.024 to −0.003, with all four banks reversing;
  - the shared model is also the worst on the symmetry-preserving part of the error.
- Product16 does not fit H at its endpoint. With the selected eight-element sign-flip subgroup, the stage-minus-shared gap stays at +0.008 after projection (four of four banks).
- Released stages with zero-sum offsets ([coordinate control](../../research-assessments/2026-11-16-ode-mechanism/coordinate-control/analysis-report.md)) weaken the Ring8 sharing gap. The stage parameterization therefore matters.

The new work supplies the three things the record lacks: trajectories over training (Q1, Q2), projection of every model at every checkpoint (Q2), and targets without the symmetry (Q3).

## Models

Five existing registered cells, unchanged in architecture, initialization, optimizer and recipe. No new operator is introduced.

| Label | Cell family | Role |
|---|---|---|
| Shared | `state_midpoint4` (AdamW 3e-4) | Shared ODE iteration: one P reused across four midpoint steps |
| Stage | `stage_operator_midpoint4` (AdamW 3e-4) | Independent-stage iteration: each stage has P plus its own offset |
| Stage0 | `contrast_operator_midpoint4` (AdamW 3e-4) | Independent stages with zero-sum offsets, so P stays the mean stage matrix |
| FreeISRU | `free_isru` (AdamW 3e-4) | The same response with two independent maps and no iteration |
| SwiGLU | `swiglu64` (Muon 0.02, its registered configuration) | Conventional FFN |

The professor named Shared, Stage and SwiGLU. Stage0 and FreeISRU are the two existing controls that already change the reading of the endpoint results.

## Target distributions

All targets are 2D mixtures of eight Gaussians with variance 0.04 per coordinate, on a circle of radius 3. Write φₖ = 2πk/8.

| Label | Mode angle | Mode weight (before normalization) | Symmetry |
|---|---|---|---|
| Ring8 | φₖ | 1 | C8 rotations (the archived law) |
| W25 | φₖ | 1 + 0.25 cos φₖ | Reflection about the x-axis only |
| W50 | φₖ | 1 + 0.50 cos φₖ | Reflection about the x-axis only |
| G30 | φₖ + 0.30 sin φₖ | 1 | Reflection about the x-axis only |

- W25 and W50 break the symmetry in mode mass, which is where the trained models fail: they misallocate probability among modes. W50 has a 3:1 ratio between its heaviest and lightest modes.
- G30 breaks the symmetry in mode placement. Neighbouring modes are 31.5° to 58.5° apart instead of 45°.
- All four laws are `GaussianMixture` instances of the pinned synthetic code, so their oracle velocity is exact.
- **Common random numbers**: every training and evaluation array uses the archived Ring8 seeds and procedure, with only the law's parameters changed.
  - Mode labels come from inverse-CDF sampling of the same uniforms, and the Gaussian noise is the same.
  - Samples therefore move between laws as little as the change in law allows. This reduces noise in comparisons across laws.

## Training

- Seed 0, 20,000 updates, batch 512, the archived data stream and recipe of each cell.
- A full checkpoint is kept every 1,000 updates.
- Ring8 runs retrain the archived cells. Their 20k checkpoints must reproduce the archived ones, which verifies that saving checkpoints did not change training.
- Five models × four laws = 20 runs, all on Mac mini.

## Measurements

**Field**, at every checkpoint (1k, 2k, …, 20k), on one fixed field bank per law:
- base path states x_t = (1−t)x₀ + t x₁, with x₁ from the law and t uniform on [0, 1];
- each base point is expanded to its full C8 orbit.

For model velocity v and oracle u, pull each orbit element back with g⁻¹ and average over the orbit (v̄, ū):

```text
total MSE         = mean ‖v_g − u_g‖²
preserved error   = mean ‖v̄ − ū‖²
breaking error    = mean ‖(v_g − v̄) − (u_g − ū)‖²
model asymmetry   = mean ‖v_g − v̄‖²     (the professor's rotational-equivariance error; needs no oracle)
target asymmetry  = mean ‖u_g − ū‖²     (zero for Ring8; fixed for each broken law)
```

- total MSE = preserved error + breaking error holds exactly on complete orbits. The code asserts it at every evaluation.
- On Ring8 the breaking error equals the model asymmetry, so these definitions reproduce the earlier table.
- Per-time-bin profiles use the same five bins as before.

**Generation**, at every second checkpoint (2k, 4k, …, 20k):
- Four banks of 4,096 base sources, each expanded to its eight rotations. The Ring8 sources are stream 2026112200, and every law reuses the same source arrays.
- Heun128 for the original field and its C8 projection.
- Bank-level and pooled SW2 against each law's own target bank, which is sampled with common random numbers.
- Mode-mass L1 error: Σₖ |p̂ₖ − wₖ|, where each sample counts toward its nearest mode mean.

On the broken laws, the projected field is symmetric and the target is not. Projection must therefore hurt there.

- **Projection penalty** = projected SW2 − original SW2, reported descriptively.
- Under H, an over-symmetric shared model loses the least from projection.

### Amendment 1 (30 November 2026, before any training or new evaluation)

Codex found that the historical evaluator builds each target bank by rotating every target sample eight times. For a broken law this symmetrizes the target: every W50 bank would hold exactly 4,096 points per mode instead of the 3:1 masses, which would reward a symmetric model.

The target replicas are therefore built per law:
- Replay each base target's mode uniform u and Gaussian noise n.
- For rotation index j = 0, …, 7, use the uniform (u + j/8) mod 1 and the noise rotated by jπ/4.
- Map these through the law's own inverse CDF over modes, its means and its standard deviation.

Each replica has the law's exact marginal, and the eight shifts stratify the mode uniform. For Ring8 this reproduces the historical orbit coupling, and the Ring8 banks keep their archived bytes. The construction must match those banks before it is used for the broken laws.

Only the generation target banks change. Sources stay orbit-expanded, because the Gaussian source is C8-invariant. Field-bank inputs also stay orbit-expanded, because the decomposition needs complete orbits.

The archived Stage0 20k checkpoint is also scored on the four Ring8 banks. This gives the fifth historical reference.

## Decision rules, fixed before any new result

Comparator c is one of Stage, Stage0, FreeISRU and SwiGLU. Every comparison is the shared model against each comparator separately.

**Q1: does sharing lower the equivariance error throughout training?** Use symmetric Ring8, model asymmetry, checkpoints 5k–20k (16 points).
- Supported against c: Shared is lower at ≥ 13 of the 16 checkpoints and in their average.
- Reversed: c is lower at ≥ 13 and on average.
- Otherwise mixed.

**Q2: does projection remove the advantage?** Use symmetric Ring8. Let D_o = SW2(c) − SW2(Shared) on the original fields and D_p the same on the projected fields, both at 20k.
- Applicable only if D_o > 0 in all four banks.
- Diminishes: pooled D_p ≤ 0.25·D_o. A negative D_p is a reversal and counts as diminishing.
- Persists: pooled D_p ≥ 0.75·D_o, with all four banks positive.
- Otherwise partial.
- The 10k–20k trajectory of D_o and D_p is reported alongside, without a separate gate.

**Q3: is the advantage specific to equivariance?** Let A(law) = pooled SW2(c) − SW2(Shared) at 20k on the original fields, with the number of banks in which it is positive.
- **Equivariance-specific** against c, if all three hold:
  - A(W50) ≤ 0.25·A(Ring8), or A(W50) is negative;
  - A(Ring8) > A(W25) > A(W50);
  - on W50, Shared's breaking error exceeds c's.
- **General**: A(W50) ≥ 0.75·A(Ring8) with all four W50 banks positive.
- Otherwise mixed.
- G30 is judged by the same thresholds in place of W50. Mass breaking (W) and placement breaking (G) are reported separately and are allowed to disagree.

**Combined reading** (stated in advance):

| Q1 | Q2 | Q3 | Conclusion |
|---|---|---|---|
| Supported | Diminishes | Equivariance-specific | Sharing helps on Ring8 through a bias toward C8-equivariant fields. This is the professor's concrete explanation. |
| Supported | Diminishes | General | Sharing lowers symmetry error, but its advantage also appears without the symmetry. Equivariance is one route, not the whole explanation. |
| Supported | Persists or partial | any | Sharing lowers symmetry error, but that does not account for its generation advantage. |
| Mixed or reversed | any | any | H is not supported at this budget. |

A conclusion holds against a comparator only when that comparator's row satisfies it. The headline uses Stage, the professor's independent-stage model. The other three comparators are reported in full.

## Limitations, stated in advance

- One training seed. Bank-level agreement measures sampling noise, not seed-to-seed variation.
- Synthetic width-64, depth-3 velocity MLPs. Nothing here is an image-model claim.
- SwiGLU keeps its registered Muon optimizer, so its row mixes architecture and optimizer.
- Product16 is not rerun. Its endpoint already shows a projected gap that the selected subgroup does not remove, and that stays a stated limit of H.
- W and G laws keep the reflection about the x-axis. "Broken symmetry" here means the rotations are broken, not every symmetry.

## Budget and stopping

- Mac mini only. No 145 GPU, no Torch.
- Codex profiles one run before the queue and projects the total wall time.
- If the projection exceeds 48 hours, projected SW2 is computed only at 4k, 8k, 12k, 16k and 20k. Everything else stays.
- If it still exceeds 48 hours, Codex stops and reports.
- A run that fails is reported, not silently retried. Completed outputs are never overwritten.
