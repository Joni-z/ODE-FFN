# Project status

Updated 8 December 2026. The project is paused and nothing runs on Torch. Report 4 and the talk are final. The open questions are in [task_plan.md](task_plan.md), and the evidence index is [docs/README.md](docs/README.md).

## Conclusion

1. **The ODE ingredients add nothing on CelebA 128.** Taylor order 8 ties order 1. Removing the ISRU response ties at the base and at the fourfold FFN rate. Sharing one operator is worse. Low-rank and diagonal operators beat the dense one only through the extra width they allow.
2. **What remains is a reparameterized plain MLP.** Without the response, one Euler step is I + P. The block W_out (I + P₂) SiLU((I + P₁) W_in x) merges exactly into W̃_out SiLU(W̃_in x).
3. **Its training advantage is a larger effective step.** The factors make each update about 3.0 times larger, and random gradients give the same factor ([E7](docs/report4/ode-properties/README.md#e7-the-operator-is-a-step-size-amplifier-and-the-amplification-is-geometry)). A plain MLP trained directly at 12 times the FFN learning rate ties R1-4x, as Report 4's hypothesis H1 predicted ([Addendum 11](refine-logs/EXPERIMENT_PLAN.md#addendum-11-8-december-the-plain-mlp-at-the-factored-models-effective-rates)).
4. **A plain MLP with a larger FFN learning rate ties native SwiGLU.** It has 95.8M inference parameters against 130.4M. Native SwiGLU was trained to epoch 160 only at the base rate. At four times the rate it was worse at epoch 100 and was stopped.
5. **Trained one-step blocks are often not ODE flows.** 12 of K1's 24 hidden maps fold at epoch 160, and 22 of 24 in K1-4x at epoch 100, without hurting FID.
6. **Synthetic tasks.** No robust ODE lead survives learning-rate tuning. On Ring8 the error is symmetry breaking common to every model. Sharing's gain there is not an equivariance effect, because sharing had lower rotation error at only 11 of 16 checkpoints, short of the 13 required.

All runs use seed 0. FID is not converged at epoch 160.

## CelebA128, epoch 160

JiT-B/16 with the authors' recipe, seed 0, EMA 0.9999, FID50k. A difference needs at least 1.000 FID at epoch 160 with the same sign at 120 and 140. It is negligible when the gap stays below 1.000 at all three. Bold marks a 4 to 12 times larger learning rate on the FFN only.

| Model | Block | FID50k |
|---|---|---:|
| [R1-4x](docs/celeba128-lr-controls-20261203/README.md) | linear factors, **FFN rate 4x** | 24.234 |
| **Native SwiGLU** | baseline, width 2048 | **24.304** |
| [N1i-12x](docs/celeba128-steplr-20261208/README.md) | plain MLP, width 1200, **FFN rate 12x** | 24.445 |
| [K1-4x](docs/celeba128-k1-4x-20261203/README.md) | K1, **FFN rate 4x** | 24.586 |
| [G2](docs/celeba128-gate-20261202/README.md) | SwiGLU's gate as an ODE, two Euler steps | 24.953 |
| [W3](docs/celeba128-width-20261130/README.md) | diagonal P, width 3071 | 25.323 |
| [W3 twin](docs/celeba128-twin-20261201/README.md) | W3 without ISRU | 25.502 |
| [N1i-4x](docs/celeba128-overparam-20261203/README.md) | plain MLP, width 1200, **FFN rate 4x** | 25.721 |
| [W2](docs/celeba128-width-20261130/README.md) | rank-192 P, width 2048 | 26.253 |
| [N1i-3x](docs/celeba128-steplr-20261208/README.md) | plain MLP, width 1200, **FFN rate 3x** | 26.450 |
| [R1](docs/celeba128-ablation-20261130/README.md) | linear factors, K1 without ISRU | 27.038 |
| [M4](docs/report4/celeba128-midpoint/README.md) | four midpoint steps | 27.681 |
| [K1](docs/celeba128-wide-20261114/continuation-160/matched-results.md) | dense P, width 1200, one Euler step | 27.789 |
| [R4](docs/celeba128-ablation-20261130/README.md) | SwiGLU narrowed to width 1200 | 28.001 |
| [K8](docs/celeba128-wide-20261114/continuation-160/matched-results.md) | dense P, width 1200, Taylor order 8 | 28.083 |
| [W1](docs/celeba128-width-20261130/README.md) | one shared P, width 1536 | 28.800 |
| [N1](docs/celeba128-n1-20261202/README.md) | plain MLP, width 1200 | 30.852 |

N1i is N1 started from R1's merged initial function. Six arms stopped at their epoch-100 screens and have no epoch-160 result. They are N1i, N1i-2x and N2 ([overparam](docs/celeba128-overparam-20261203/README.md)), S4 ([lr-controls](docs/celeba128-lr-controls-20261203/README.md)), the [W2 twin](docs/celeba128-twin2-20261201/README.md) and Gexp ([gate](docs/celeba128-gate-20261202/README.md)).

## Key contrasts

| Contrast | 120 / 140 / 160 | Reading | Evidence |
|---|---|---|---|
| K8 − K1, Taylor order | +0.349 / +0.453 / +0.295 | negligible | [matched results](docs/celeba128-wide-20261114/continuation-160/matched-results.md) |
| R1 − K1, ISRU removed | −0.696 / −0.600 / −0.751 | negligible | [ablation](docs/celeba128-ablation-20261130/README.md) |
| K1-4x − R1-4x, ISRU at rate 4x | −0.117 / +0.317 / +0.352 | negligible | [Addendum 10](refine-logs/EXPERIMENT_PLAN.md#addendum-10-5-december-continue-k1-4x-and-r1-4x-to-epoch-160-deviation) |
| R1 − N1, factors at the base rate | −4.646 / −3.635 / −3.814 | difference, R1 better | [N1](docs/celeba128-n1-20261202/README.md) |
| R1-4x − N1i-4x, factors at rate 4x | −1.205 / −1.448 / −1.487 | difference, R1-4x better | [Addendum 10](refine-logs/EXPERIMENT_PLAN.md#addendum-10-5-december-continue-k1-4x-and-r1-4x-to-epoch-160-deviation) |
| N1i-12x − R1-4x, matched effective rate | −0.432 / −0.238 / +0.211 | negligible | [Addendum 11](refine-logs/EXPERIMENT_PLAN.md#addendum-11-8-december-the-plain-mlp-at-the-factored-models-effective-rates) |
| N1i-3x − R1, matched effective rate | −1.351 / −0.740 / −0.588 | inconclusive, never worse | [Addendum 11](refine-logs/EXPERIMENT_PLAN.md#addendum-11-8-december-the-plain-mlp-at-the-factored-models-effective-rates) |
| N1i-12x − native SwiGLU | −0.838 / −0.015 / +0.141 | negligible | [steplr results](docs/celeba128-steplr-20261208/results.csv) |

## Mechanism and synthetic questions

| Question | Answer | Evidence |
|---|---|---|
| Why do linear factors help a merged MLP? | They enlarge the effective step about threefold. The factor is set by the matrix shapes, not by the learned gradient | [ODE properties](docs/report4/ode-properties/README.md) |
| Are the trained blocks ODE flows? | K1 works only as a one-step map and folds. M4 stays consistent under a finer solve | [ODE insight](docs/report4/ode-insight/README.md) |
| Does sharing bias the FFN toward C8 equivariance, as the professor asked? | Not supported | [sharing](docs/report4/sharing-equivariance/README.md), [follow-up](docs/report4/sharing-late/README.md) |
| Does any ODE lead on synthetic data survive tuning? | No. Ring8 depends on how the best cells are chosen, and ordinary models lead on Product16 | [S2 and S2b](docs/report4/ode-properties/README.md#s2-and-s2b-no-robust-ode-lead-once-the-learning-rate-is-tuned) |

Earlier status text is archived in [docs/history/2026-12-08-pause](docs/history/2026-12-08-pause/STATUS.md).
