# Progress Report 4: working outline

Author: Zhizhe Zhang. Status: working outline, 30 November 2026. This is not a final report, and no new training is implied. Reports 1–3 remain unchanged. Every number below links to its committed evidence. The CelebA W1–W3 runs are still training; their slots stay empty until the registered rule has been applied at epoch 160.

## Project description and main progress

We study whether ODE-inspired feature transformations are a useful architectural constraint for flow-matching models. Since Report 3 there are four pieces of progress:

1. **The professor's sharing question.** Does repeated application of one shared operator bias the FFN toward C8-equivariant fields? We tested it with trajectories over training, C8 projection of every model and targets with deliberately broken symmetry.
2. **Report 3's hypothesis.** Does the shared state flow keep its Ring8 advantage when ordinary FFNs receive the same training compute?
3. **The CelebA gap.** At epoch 160 the parameter-matched ODE block (K1) trails native SwiGLU by 3.485 FID. Is that gap caused by the ODE response or by the narrower hidden width?
4. **Three width-buying restrictions of K1** (W1–W3, in training) test whether the ODE block closes the gap once its operator budget is spent on width.

Working finding: on Ring8 the shared ODE block is associated with a slightly lower symmetry error, but the registered rules do not support an equivariance bias as the explanation of its advantage. On CelebA the whole K1 gap is reproduced by narrowing SwiGLU to K1's width, and removing the ODE response changes nothing measurable.

## Page 1: the professor's sharing question

Protocol registered before any training: five existing cells (shared ODE, independent-stage, independent-stage with zero-sum offsets, Free ISRU, SwiGLU) on Ring8 and three broken laws (mass breaking W25 and W50, placement breaking G30), seed 0, checkpoints every 1,000 updates. [Protocol](../../docs/report4/sharing-equivariance/protocol.md) · [results and reading](../../docs/report4/sharing-equivariance/README.md)

Headline comparison, shared against independent-stage (the professor's comparison):

| Question | Measurement | Result | Registered verdict |
|---|---|---|---|
| Q1: lower equivariance error throughout training? | Ring8 model asymmetry at 16 checkpoints, 5k–20k | Shared lower at 11 of 16 (rule needs 13); mean 8.148 vs 8.665 (×1,000) | Mixed |
| Q2: does projection remove the advantage? | Ring8 SW2 gap at 20k, original vs C8-projected | +0.024 → −0.003; all four banks reverse | Diminishes |
| Q3: specific to equivariance? | 20k SW2 gap on broken laws | Mass: −0.007 at W25, +0.013 at W50. Placement: +0.004 at G30 | Mixed (mass); equivariance-specific (placement) |

Points to make, in this order:
- At the 20k endpoint every prediction of the professor's hypothesis holds: shared has the lowest asymmetry (4.682 vs 5.926 ×1,000), and after projection all five models lie within 0.005 SW2.
- Over training it does not hold consistently, and the Ring8 advantage itself appears only at 18k and 20k. Each model's SW2 swings between about 0.07 and 0.24 across late checkpoints, several times the gap between models.
- Mass breaking does not shrink the advantage; placement breaking does, against the independent-stage model only. On G30 the two models that keep one common operator under-fit the asymmetric part the most.
- Conclusion: sharing is associated with lower symmetry error, but the evidence does not establish an equivariance bias as the explanation, and Report 3's Ring8 sharing result depends on its single 20k endpoint.

Figure: model asymmetry against step for Ring8 and the three broken laws ([asymmetry.png](../../docs/report4/sharing-equivariance/figures/asymmetry.png)).

## Page 2: Report 3's hypothesis, compute-matched synthetic controls

Report 3 proposed matching cumulative training compute. [Equal-compute results](../../docs/report4/equal-compute/README.md)

| Model at the matched training budget | Ring8 SW2 | Product16 SW2 |
|---|---:|---:|
| Free ISRU | 0.091 | **0.043** |
| SwiGLU | 0.085 | 0.047 |
| Four-step midpoint (shared state flow) | **0.071** | 0.052 |

- The Ring8 lead survives matched compute (five of eight banks). Product16 still favours the ordinary models.
- Supporting results, one line each, with links: two-step training is the better use of the Product16 budget ([reduced state](../../docs/report4/reduced-state/README.md)); eight tied Euler updates trail midpoint ([tied residual](../../docs/report4/tied-residual/README.md)); a bounded sign-equivariant readout helps midpoint, but ordinary SwiGLU with the identical readout scores better on fresh samples on both tasks ([midpoint refresh](../../docs/report4/midpoint-refresh/README.md)).
- Read together with page 1: the synthetic advantage of the ODE block is real at matched compute on Ring8, but neither its mechanism (equivariance) nor its generality (Product16, the readout control) is established.

## Page 3: where the CelebA gap comes from

Same JiT-B/16 recipe, seed 0, FID50k with single-branch Heun50 every 20 epochs. [Plan](../../refine-logs/EXPERIMENT_PLAN.md) · [R1/R4 results](../../docs/celeba128-ablation-20261130/README.md#results-at-epoch-160)

| Epoch | Native SwiGLU (width 2048) | K1 (ODE, width 1200) | R1 (K1 without ISRU response) | R4 (SwiGLU, width 1200) |
|---:|---:|---:|---:|---:|
| 120 | 29.476 | 32.502 | 31.806 | 32.911 |
| 140 | 25.986 | 29.629 | 29.029 | 29.869 |
| 160 | 24.304 | 27.789 | 27.038 | 28.001 |

- Q1, R1 − K1: negligible (−0.696, −0.600, −0.751). The ISRU response adds nothing measurable inside the width-1200 shell.
- Q2, R4 − native: a difference, 3.698 at 160 against the full K1 gap of 3.485 (A/D = 1.061). Narrowing SwiGLU to K1's width reproduces the whole gap.

**W1–W3 (training; slots to fill).** Each keeps K1's ODE, flow and shell and restricts P to buy width at K1's parameter count. [Arms and launch record](../../docs/celeba128-width-20261130/README.md)

| Run | Restriction of P | Width | FID at 120 / 140 / 160 | I = X − K1 | G = X − native |
|---|---|---:|---|---|---|
| W1 | One dense P shared by both flows | 1536 | | | |
| W2 | Rank 192 | 2048 | | | |
| W3 | Diagonal | 3071 | | | |

Registered readings (plan Addendum 1), to be applied as written:
- G negligible for W2 or W3: the gap came from spending the budget on a dense operator.
- I a negative difference but G still a positive difference: width helps the ODE shell, and something else remains.
- I negligible for every run: the width explanation does not transfer to the ODE shell.

## Hypothesis for the next two weeks

To be written after W1–W3 are judged. The branch depends on their outcome:
- If a cheap-operator ODE block matches SwiGLU at matched parameters, the next control is its response-removed twin, as R1 was for K1.
- If width helps but a gap remains, the remaining candidates are the gate and the product of two projections in SwiGLU.
- If no restriction helps, the image result is that the ODE block offers no advantage at this scale, and the synthetic Ring8 result is the only positive finding.

## Limitations to state

- One training seed throughout. Bank-level agreement measures sampling noise, not seed variation.
- CelebA FID jobs run on mixed GPU types. The same K1 checkpoint scores 27.784 on an L40S and 27.833 on an H200; the decision margin is 1.0.
- W1 matches K1's parameters but uses 1.5 times its FFN arithmetic.
- Synthetic models are width-64, depth-3 velocity MLPs; nothing there is an image claim.
