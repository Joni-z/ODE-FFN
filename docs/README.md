# Research index

Each question below links to the folder that holds its evidence. Results are summarized in [STATUS.md](../STATUS.md), and every CelebA run is registered in the [experiment plan](../refine-logs/EXPERIMENT_PLAN.md). Evidence keeps its original paths, so report links and replay scripts still resolve.

## CelebA128 ablations, late November to December

All runs use the authors' JiT-B/16 recipe, seed 0, FID50k every 20 epochs to epoch 160, launched through `scripts/submit_celeba_ablation.py`.

| Question | Study | Arms |
|---|---|---|
| Does the ISRU response matter, and does width explain the gap? | [ablation](celeba128-ablation-20261130/README.md) | R1, R4 |
| Does a cheaper or shared operator help at matched parameters? | [width](celeba128-width-20261130/README.md) | W1, W2, W3 |
| Does ISRU matter at the wider widths? | [twin](celeba128-twin-20261201/README.md), [twin2](celeba128-twin2-20261201/README.md) | W3 and W2 without ISRU |
| Does SwiGLU's gate help when integrated as an ODE? | [gate](celeba128-gate-20261202/README.md) | G2, Gexp |
| What does the shell do without its operator? | [n1](celeba128-n1-20261202/README.md) | N1 |
| Is R1's gain its initialization or its learning rate? | [overparam](celeba128-overparam-20261203/README.md) | N1i, N1i-2x, N1i-4x, N2 |
| Does a fourfold FFN rate change the picture? | [lr-controls](celeba128-lr-controls-20261203/README.md), [k1-4x](celeba128-k1-4x-20261203/README.md) | S4, R1-4x, K1-4x |
| Is the factors' gain only a larger step? | [steplr](celeba128-steplr-20261208/README.md) | N1i-3x, N1i-12x |

## Mechanism, derivations and synthetic follow-ups (Report 4)

| Question | Evidence |
|---|---|
| What does a hidden ODE add to an FFN, by derivation and by test? | [results](report4/ode-properties/README.md), [derivations](report4/ode-properties/derivations.md), [registered experiments](report4/ode-properties/protocol.md), [literature](report4/ode-properties/literature.md) |
| What do the trained ODE blocks do? | [ODE insight](report4/ode-insight/README.md) |
| Does sharing bias the FFN toward C8 equivariance? | [results](report4/sharing-equivariance/README.md), [follow-up](report4/sharing-late/README.md) |
| Are the shared model's Ring8 trajectories straighter? | [Ring8 trajectories](report4/ring8-trajectories/README.md) |
| Does the Ring8 lead hold at matched compute? | [equal compute](report4/equal-compute/README.md), [late checkpoints](report4/late-checkpoints/README.md) |
| How does four-step midpoint do on CelebA128? | [midpoint](report4/celeba128-midpoint/README.md) |
| Which synthetic solver and state variants were tried? | [midpoint refresh](report4/midpoint-refresh/README.md), [reduced state](report4/reduced-state/README.md), [efficient solvers](report4/efficient-solvers/README.md), [tied residual](report4/tied-residual/README.md) |

## CelebA128 baseline, K1 and K8, November

| Topic | Evidence |
|---|---|
| Native, K1 and K8 to epoch 160 | [matched table](celeba128-wide-20261114/continuation-160/matched-results.md), [K1 and K8 continuation](celeba128-wide-20261114/continuation-160/results.md), [native continuation](celeba128-wide-20261114/continuation-160/baseline/README.md), [first 100 epochs](celeba128-wide-20261114/results.md) |
| Method and evaluation | [protocol](celeba128-20261112/protocol.md), [FID50k settings](celeba128-20261112/evaluation.md), [periodic FID](celeba128-20261112/periodic-fid.md) |
| Running it on Torch | [commands and checks](celeba128-20261112/validation.md), [servers and paths](development.md), [upstream changes](../UPSTREAM.md) |
| Why K8 and this recipe | [candidate](research-assessments/2026-11-11-image-candidate.md), [Taylor order](research-assessments/2026-11-11-taylor-order.md), [recipe review](research-assessments/2026-11-12-training-recipe/assessment.md) |

## Synthetic mechanism research, November

| Topic | Evidence |
|---|---|
| Hidden solvers, bias transport, sharing and density | [mechanism study](research-assessments/2026-11-16-ode-mechanism/README.md) |
| Everything run up to 17 November | [project review](research-assessments/2026-11-17-project-review/README.md) |
| The professor's comments of 15 November | [evidence and priorities](research-assessments/2026-11-15-professor-comments.md), [findings](research-assessments/2026-11-15-professor-execution/findings.md), [spectra](research-assessments/2026-11-15-professor-execution/spectrum-findings.md) |
| Taylor order with ISRU and tanh | [findings](research-assessments/2026-11-15-order-response/findings.md) |
| Eight-response screen | [comparison](research-assessments/2026-11-15-response-screen/current-comparison.md), [CelebA decision](research-assessments/2026-11-15-response-screen/analysis-report.md) |
| Muon, P spectra and input-dependent diagonals | [research map](autoresearch/professor-20261103/research-map.md) |

## Reports, talk and history

- [Reports](../reports/README.md). Reports 1 to 4 are final, each bound by its `finalization.json`.
- [Talk deck and script](../presentations/README.md).
- [History index](history/README.md) for archived status, plans and notes. Earlier work is under `autoresearch/`, `research-*/` and `literature-*/`, and the earlier framework is on the [research-archive-20261101](https://github.com/Joni-z/ODE-FFN/tree/research-archive-20261101) branch. Active training imports none of it.
