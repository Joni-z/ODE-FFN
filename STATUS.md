# Project status

Updated 3 December 2026. A snapshot: each row links its evidence. Work order is in [task_plan.md](task_plan.md), durable facts in [notes.md](notes.md), all evidence in [docs/README.md](docs/README.md).

**Running:** nothing. **Report4:** the [final report](reports/report4/report4.pdf), due 4 December, is written and independently audited ([audit](handoffs/20261203-report4-audit/report.md), [review](handoffs/20261203-report4-final/REVIEW.md)). It is a draft until the user finalizes it. **Reports 1 to 3:** final, do not edit.

## Conclusion so far

On CelebA128, at the common FFN learning rate of 5e-5, no ODE variant tested beats native SwiGLU at epoch 160 and matched parameters. The measured gap to SwiGLU comes from the width of the block and, by the registered reading, from SwiGLU's gate. On synthetic data the ODE's Ring8 lead at matched compute does not hold across late checkpoints. **Caution, 3 December:** every comparison below except N1i-4x uses one learning rate (5e-5). The plain MLP of width 1200 with a 4 times larger FFN learning rate (N1i-4x) reaches 25.721 at epoch 160: better than every block trained at 5e-5 except native SwiGLU, G2, W3 and the W3 twin, with 27% fewer parameters than native ([result](docs/celeba128-overparam-20261203/README.md#n1i-4x-at-epoch-160-3-december)). Differences between blocks may therefore partly be differences in how well 5e-5 suits them, and the readings on width, gate and operator hold at that learning rate only. The same factor does not help native SwiGLU (S4, 36.476 against 35.918 at epoch 100) and removes R1's advantage over the plain MLP (R1-4x 35.694, N1i-4x 35.624) ([controls](docs/celeba128-lr-controls-20261203/README.md#screen-at-epoch-100-3-december)).

## CelebA128, epoch 160

JiT-B/16, seed 0, EMA 0.9999, FID50k. A difference needs at least 1.0 FID at epoch 160 and the same sign at 120 and 140. It is negligible when below 1.0 at all three.

| Model | Block | FID50k |
|---|---|---:|
| **Native SwiGLU** | baseline | **24.304** |
| [G2](docs/celeba128-gate-20261202/README.md) | SwiGLU's gate as an ODE, two Euler steps | 24.953 |
| [W3](docs/celeba128-width-20261130/README.md) | diagonal P, width 3071 | 25.323 |
| [W3 twin](docs/celeba128-twin-20261201/README.md) | W3 without ISRU | 25.502 |
| [N1i-4x](docs/celeba128-overparam-20261203/README.md#n1i-4x-at-epoch-160-3-december) | plain MLP, width 1200, **FFN learning rate 4x** | 25.721 |
| [W2](docs/celeba128-width-20261130/README.md) | rank-192 P, width 2048 | 26.253 |
| [R1](docs/celeba128-ablation-20261130/README.md) | K1 without ISRU | 27.038 |
| [M4](docs/report4/celeba128-midpoint/README.md) | trained with four midpoint steps | 27.681 |
| [K1](docs/celeba128-wide-20261114/continuation-160/matched-results.md) | dense P, width 1200, one step | 27.789 |
| [R4](docs/celeba128-ablation-20261130/README.md) | SwiGLU at width 1200 | 28.001 |
| [K8](docs/celeba128-wide-20261114/continuation-160/matched-results.md) | dense P, width 1200, Taylor order 8 | 28.083 |
| [W1](docs/celeba128-width-20261130/README.md) | shared P, width 1536 | 28.800 |
| [N1](docs/celeba128-n1-20261202/README.md#results-at-epoch-160) | the width-1200 shell without P | 30.852 |

Stopped at the epoch-100 screen: [W2 twin](docs/celeba128-twin2-20261201/README.md) (no measurable difference from W2) and [Gexp](docs/celeba128-gate-20261202/README.md) (not better than native).

## Questions and answers

| Question | Answer | Evidence |
|---|---|---|
| Does the ISRU response help? | Not measurably at width 1200 (to epoch 160) or 2048 (epoch-100 screen). Uninformative at 3071, where W3's flows are near the identity | [R1](docs/celeba128-ablation-20261130/README.md), [W2 twin](docs/celeba128-twin2-20261201/README.md), [W3 twin](docs/celeba128-twin-20261201/README.md) |
| Does width close the gap? | Partly. W2 and W3 beat K1 and still trail SwiGLU | [W1 to W3](docs/celeba128-width-20261130/README.md) |
| Does integrating SwiGLU's gate as an ODE help? | No. G2 is negligible against native at 120, 140 and 160 | [Gate](docs/celeba128-gate-20261202/README.md) |
| What does a hidden ODE add to an FFN? | Linear flows are absorbed exactly. R1 is 3.814 below N1 at epoch 160, and a larger FFN learning rate explains it: the MLP without P then beats R1 by 1.317. Trained one-step blocks can fold, four-step ones did not. Contraction is a by-product. On synthetic data, models trained with four or eight midpoint steps stay consistent under refinement and showed no fold | [ODE properties](docs/report4/ode-properties/README.md) |
| What do the trained ODE blocks do? | Dense and low-rank flows are active. K1 works only as a one-step map, and at least 12 of its 24 trained maps are not the flow of any ODE. M4 is consistent under a finer solve, which is generic. Contraction grows with training in every dense model measured. No ODE block makes the generative flow clearly easier to integrate | [ODE insight](docs/report4/ode-insight/README.md) |
| Does sharing bias the FFN toward C8-equivariance (professor)? | Not supported against the independent-stage model | [Sharing](docs/report4/sharing-equivariance/README.md), [follow-up](docs/report4/sharing-late/README.md) |
| Are the shared ODE model's Ring8 trajectories straighter or smoother? | No clear advantage: mixed against all four comparators | [Ring8 trajectories](docs/report4/ring8-trajectories/README.md) |
| Does the Ring8 lead at matched compute hold? | No. It reverses against SwiGLU64 and is mixed against Free ISRU | [Late checkpoints](docs/report4/late-checkpoints/README.md) |

## Waiting for the user

**Finalize Report4?** Also decide whether its sentence "One independent AI agent checked the proofs" stays.

**Continue K1-4x to epoch 160?** Treated as no unless the user says so. It has the best epoch-100 FID so far (34.688, native 35.918) but missed the registered limit by 0.064 and stopped ([result](docs/celeba128-k1-4x-20261203/README.md#screen-at-epoch-100-3-december)). Continuing is a deviation from the rule and costs about 1.3 GPU-hours, or 2.5 with R1-4x as the matched control.

Earlier status text: [2 December snapshot](docs/history/2026-12-02-before-compaction/STATUS.md).
