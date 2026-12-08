# Project status

Updated 5 December 2026. A snapshot: each row links its evidence. Work order is in [task_plan.md](task_plan.md), durable facts in [notes.md](notes.md), all evidence in [docs/README.md](docs/README.md).

**Running:** nothing. **Addendum 11 (8 December):** a plain MLP trained at 12 times the FFN rate ties R1-4x (+0.211 at epoch 160) and native SwiGLU (+0.141): the linear factors' gain is a larger effective step ([results](docs/celeba128-steplr-20261208/results.csv), [plan](refine-logs/EXPERIMENT_PLAN.md#addendum-11-8-december-the-plain-mlp-at-the-factored-models-effective-rates)). **Report4:** the [final report](reports/report4/report4.pdf), rewritten on 5 December to the professor's six requirements for the final bi-weekly report ([review](handoffs/20261205-report4-requirements/REVIEW.md)). Finalized by the user on 6 December 2026 ([record](reports/report4/finalization.json)). **Talk:** [presentations/talk.pptx](presentations/talk.pptx), final. **Reports 1 to 4:** final, do not edit.

## Conclusion so far

On CelebA128 no ODE block beats native SwiGLU (24.304) at epoch 160. At the base FFN rate 5e-5 the gap to SwiGLU comes from the block's width and from SwiGLU's gate (T − native +1.199). At a 4 times larger FFN rate, K1-4x ties native and its linear twin R1-4x, so the ISRU response adds nothing there either ([Addendum 10](docs/celeba128-k1-4x-20261203/README.md#continuation-to-epoch-160-addendum-10-5-december)). The linear factors help training: R1-4x beats the plain MLP at the same rate by 1.487 and ties native with 95.8M inference parameters. Their order N1, R1, N1i-4x, R1-4x matches a roughly threefold effective step (E7c), but no MLP was trained at R1-4x's effective rate. Two epoch-100 screens reversed by epoch 160, so the six stopped arms are open. On synthetic data no robust ODE lead survives rate tuning.

## CelebA128, epoch 160

JiT-B/16, seed 0, EMA 0.9999, FID50k. A difference needs at least 1.0 FID at epoch 160 and the same sign at 120 and 140. It is negligible when below 1.0 at all three.

| Model | Block | FID50k |
|---|---|---:|
| [R1-4x](docs/celeba128-lr-controls-20261203/README.md#continuation-to-epoch-160-addendum-10-5-december) | R1, **FFN learning rate 4x** | 24.234 |
| **Native SwiGLU** | baseline | **24.304** |
| [K1-4x](docs/celeba128-k1-4x-20261203/README.md#continuation-to-epoch-160-addendum-10-5-december) | K1, **FFN learning rate 4x** | 24.586 |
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

Stopped at the epoch-100 screen, epoch-160 result unknown: N1i, N1i-2x, N2, S4 ([table](docs/celeba128-overparam-20261203/README.md#screen-at-epoch-100-3-december), [S4](docs/celeba128-lr-controls-20261203/README.md#screen-at-epoch-100-3-december)), [W2 twin](docs/celeba128-twin2-20261201/README.md) and [Gexp](docs/celeba128-gate-20261202/README.md).

## Questions and answers

| Question | Answer | Evidence |
|---|---|---|
| Does the ISRU response help? | Not measurably at width 1200 (to epoch 160, at the base and the 4x rate) or 2048 (epoch-100 screen). Uninformative at 3071, where W3's flows are near the identity | [R1](docs/celeba128-ablation-20261130/README.md), [W2 twin](docs/celeba128-twin2-20261201/README.md), [W3 twin](docs/celeba128-twin-20261201/README.md) |
| Does width close the gap? | Partly. W2 and W3 beat K1 and still trail SwiGLU | [W1 to W3](docs/celeba128-width-20261130/README.md) |
| Does integrating SwiGLU's gate as an ODE help? | No. G2 is negligible against native at 120, 140 and 160 | [Gate](docs/celeba128-gate-20261202/README.md) |
| What does a hidden ODE add to an FFN? | Linear flows are absorbed exactly. R1 is 3.814 below N1 at epoch 160. The MLP at a 4x rate beats R1 by 1.317, but R1-4x beats it again by 1.487: consistent with a larger effective step, not established. Trained one-step blocks can fold, four-step ones did not. Contraction is a by-product. On synthetic data, models trained with four or eight midpoint steps stay consistent under refinement and showed no fold | [ODE properties](docs/report4/ode-properties/README.md) |
| What do the trained ODE blocks do? | Dense and low-rank flows are active. K1 works only as a one-step map, and at least 12 of its 24 trained maps are not the flow of any ODE. M4 is consistent under a finer solve, which is generic. Contraction grows with training in every dense model measured. No ODE block makes the generative flow clearly easier to integrate | [ODE insight](docs/report4/ode-insight/README.md) |
| Does sharing bias the FFN toward C8-equivariance (professor)? | Not supported against the independent-stage model | [Sharing](docs/report4/sharing-equivariance/README.md), [follow-up](docs/report4/sharing-late/README.md) |
| Are the shared ODE model's Ring8 trajectories straighter or smoother? | No clear advantage: mixed against all four comparators | [Ring8 trajectories](docs/report4/ring8-trajectories/README.md) |
| Does the Ring8 lead at matched compute hold? | No. It reverses against SwiGLU64 and is mixed against Free ISRU | [Late checkpoints](docs/report4/late-checkpoints/README.md) |

## Waiting for the user

Nothing. Report4 and the talk are final. Optional last control, not launched: a plain MLP at about 12 times the FFN rate to epoch 160 (about 6 GPU-h) would test whether R1-4x's lead is only its effective step.

Earlier status text: [2 December snapshot](docs/history/2026-12-02-before-compaction/STATUS.md).
