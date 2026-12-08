# Research index

Current results are in [STATUS.md](../STATUS.md). This page maps questions to evidence. Historical evidence keeps its original paths, so report links and replay scripts still resolve.

## Report4 research, since 21 November

| Question | Evidence |
|---|---|
| What do the trained ODE blocks do? | [ODE insight](report4/ode-insight/README.md), [protocol](report4/ode-insight/protocol.md) |
| Are the shared ODE model's Ring8 trajectories straighter or smoother? | [Ring8 trajectories](report4/ring8-trajectories/README.md), [protocol](report4/ring8-trajectories/protocol.md) |
| What does a hidden ODE add to an FFN, by derivation and by test? | [Results](report4/ode-properties/README.md), [derivations](report4/ode-properties/derivations.md), [registered experiments](report4/ode-properties/protocol.md), [literature](report4/ode-properties/literature.md) |
| Does integrating SwiGLU's gate as an ODE help? | [G2 and Gexp](celeba128-gate-20261202/README.md) |
| Does the ISRU response matter? | [R1, with R4 for width](celeba128-ablation-20261130/README.md), [W3 twin](celeba128-twin-20261201/README.md), [W2 twin](celeba128-twin2-20261201/README.md) |
| Does width close K1's gap? | [W1, W2 and W3](celeba128-width-20261130/README.md) |
| Does sharing bias the FFN toward C8-equivariance? | [Results](report4/sharing-equivariance/README.md), [follow-up on unused checkpoints](report4/sharing-late/README.md) |
| Does the Ring8 lead at matched compute hold? | [Equal compute](report4/equal-compute/README.md), [late checkpoints](report4/late-checkpoints/README.md) |
| How does four-step midpoint do on CelebA128? | [Results and timings](report4/celeba128-midpoint/README.md) |
| Which synthetic solver and state variants were tried? | [Midpoint refresh](report4/midpoint-refresh/README.md), [reduced state](report4/reduced-state/README.md), [efficient solvers](report4/efficient-solvers/README.md), [tied residual](report4/tied-residual/README.md) |

CelebA experiments are registered in the [experiment plan](../refine-logs/EXPERIMENT_PLAN.md). The [final report](../reports/report4/README.md) was finalized by the user on 6 December 2026 ([record](../reports/report4/finalization.json)).

## CelebA128 baseline, K1 and K8

| Topic | Evidence |
|---|---|
| Native, K1 and K8 to epoch 160 | [Matched table and curves](celeba128-wide-20261114/continuation-160/matched-results.md), [K1/K8 continuation](celeba128-wide-20261114/continuation-160/results.md), [native continuation](celeba128-wide-20261114/continuation-160/baseline/README.md), [first 100 epochs](celeba128-wide-20261114/results.md) |
| Method and evaluation | [Protocol](celeba128-20261112/protocol.md), [FID50k settings](celeba128-20261112/evaluation.md), [periodic FID](celeba128-20261112/periodic-fid.md) |
| Running it on Torch | [Commands and checks](celeba128-20261112/validation.md), [budget](celeba128-20261112/budget-20261112.md), [launch record](celeba128-20261112/launch.json), [configuration](celeba128-20261112/configuration.json), [source and server layout](development.md), [upstream changes](../UPSTREAM.md) |
| Original narrow pair | [Results](celeba128-20261112/results.md), [order and capacity audit](celeba128-20261112/next-step-audit.md) |
| Choice of K8 and the recipe | [Candidate](research-assessments/2026-11-11-image-candidate.md), [Taylor order](research-assessments/2026-11-11-taylor-order.md), [recipe review](research-assessments/2026-11-12-training-recipe/assessment.md) |

JSON files in the dated folders record execution. Active flags live in [the Slurm wrapper](../slurm/celeba.slurm).

## Synthetic mechanism research, November

| Topic | Evidence |
|---|---|
| What the ODE structure contributes: hidden solvers, bias transport, sharing, density | [Mechanism study index](research-assessments/2026-11-16-ode-mechanism/README.md) |
| Everything run up to 17 November | [Project review](research-assessments/2026-11-17-project-review/README.md) |
| Professor's comments of 15 November | [Evidence and priorities](research-assessments/2026-11-15-professor-comments.md), [findings](research-assessments/2026-11-15-professor-execution/findings.md), [registered tests](research-assessments/2026-11-15-professor-execution/protocol.md), [weight and update spectra](research-assessments/2026-11-15-professor-execution/spectrum-findings.md), [allocation](research-assessments/2026-11-15-professor-execution/launch.md) |
| K1/K8 with ISRU and tanh | [Findings](research-assessments/2026-11-15-order-response/findings.md) |
| Eight-response screen | [Comparison](research-assessments/2026-11-15-response-screen/current-comparison.md), [CelebA decision](research-assessments/2026-11-15-response-screen/analysis-report.md), [paired-bank statistics](research-assessments/2026-11-15-response-screen/stats-appendix.md), [selection rules](research-assessments/2026-11-14-next-architecture/response-screen-proposal.md) |
| Frozen or evolving ISRU response | [Plan](research-assessments/2026-11-14-next-architecture/execution-plan.md), [derivation](research-assessments/2026-11-14-next-architecture/recommendation.md) |
| Muon, P spectra and input-dependent diagonals | [Research map](autoresearch/professor-20261103/research-map.md) |
| ISRU-D against ordinary controls | [Common-bank comparison](autoresearch/professor-20261103/cycle14-results-complete/analysis-report.md) |
| Field fitting or generated mode allocation | [Transport diagnosis](autoresearch/professor-20261103/cycle15-results/analysis-report.md) |

## Reports and history

- [Reports](../reports/README.md) and the [Report2 attempt ledger](../reports/report2/attempts.md).
- Earlier work: [synthetic audit](synthetic-audit-2026-11-01/EXPERIMENT_AUDIT.md), [CelebA64](celeba-k8-20261111/README.md), [Lenovo CIFAR baseline](lenovo-baseline/README.md). Other detailed experiments and readings are in `autoresearch/`, `research-*/` and `literature-*/`. Active training does not import them.
- [History index](history/README.md) for archived status, plans and notes.
- Old workspace layout: [overview](legacy-overview.md), [workspace](workspace.md), [manifest](organization-manifest.json). The earlier framework is on [research-archive-20261101](https://github.com/Joni-z/ODE-FFN/tree/research-archive-20261101).
