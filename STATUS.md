# Project status

Updated 2 December 2026. A snapshot: each row links its evidence. Work order is in [task_plan.md](task_plan.md), durable facts in [notes.md](notes.md), all evidence in [docs/README.md](docs/README.md).

**Running:** four epoch-100 screens on Torch (Addendum 7: N1i, N1i-2x, N1i-4x, N2), 40 jobs launched on 3 December. **Report4:** draft, not final. **Reports 1 to 3:** final, do not edit.

## Conclusion so far

On CelebA128 no ODE variant tested beats native SwiGLU at matched parameters. The measured gap to SwiGLU comes from the width of the block and, by the registered reading, from SwiGLU's gate. On synthetic data the ODE's Ring8 lead at matched compute does not hold across late checkpoints. New on 3 December: the dense operator P adds no function to the block, yet training the same MLP without it is 3.814 FID worse ([N1](docs/celeba128-n1-20261202/README.md#results-at-epoch-160)). Initialization and learning-rate controls are registered, and the cause is open.

## CelebA128, epoch 160

JiT-B/16, seed 0, EMA 0.9999, FID50k. A difference needs at least 1.0 FID at epoch 160 and the same sign at 120 and 140. It is negligible when below 1.0 at all three.

| Model | Block | FID50k |
|---|---|---:|
| **Native SwiGLU** | baseline | **24.304** |
| [G2](docs/celeba128-gate-20261202/README.md) | SwiGLU's gate as an ODE, two Euler steps | 24.953 |
| [W3](docs/celeba128-width-20261130/README.md) | diagonal P, width 3071 | 25.323 |
| [W3 twin](docs/celeba128-twin-20261201/README.md) | W3 without ISRU | 25.502 |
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
| What does a hidden ODE add to an FFN? | Linear flows are absorbed exactly, yet help training (R1 is 3.814 below N1). Trained one-step blocks can fold, four-step ones did not. Contraction is a by-product. Training through enough steps gives a true ODE on synthetic data | [ODE properties](docs/report4/ode-properties/README.md) |
| What do the trained ODE blocks do? | Dense and low-rank flows are active. K1 works only as a one-step map, and at least 12 of its 24 trained maps are not the flow of any ODE. M4 is consistent under a finer solve, which is generic. Contraction grows with training in every dense model measured. No ODE block makes the generative flow clearly easier to integrate | [ODE insight](docs/report4/ode-insight/README.md) |
| Does sharing bias the FFN toward C8-equivariance (professor)? | Not supported against the independent-stage model | [Sharing](docs/report4/sharing-equivariance/README.md), [follow-up](docs/report4/sharing-late/README.md) |
| Are the shared ODE model's Ring8 trajectories straighter or smoother? | No clear advantage: mixed against all four comparators | [Ring8 trajectories](docs/report4/ring8-trajectories/README.md) |
| Does the Ring8 lead at matched compute hold? | No. It reverses against SwiGLU64 and is mixed against Free ISRU | [Late checkpoints](docs/report4/late-checkpoints/README.md) |

## Waiting for the user

**Log in to Torch once** (`ssh torch` in a terminal). The shared SSH session ended on 3 December between 04:16 and 06:02, and a new login needs the user. The four Addendum 7 screens keep running on Slurm without it. Their results cannot be read, and the 18 GPU-hour cap cannot be enforced, until the session is back. Last reading at 04:15: 7.196 GPU-hours, no failed job.

Earlier status text: [2 December snapshot](docs/history/2026-12-02-before-compaction/STATUS.md).
