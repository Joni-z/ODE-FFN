# ODE-FFN

Does an ODE inside the feedforward network (FFN) of a flow-matching image model improve generation? This repository tests ODE blocks inside the [JiT authors' model](https://github.com/LTH14/JiT/tree/cbc743a2ada5e9762697da2c83f8c4f8379e8c17) on CelebA 128, against the model's native SwiGLU FFN.

The project has been paused since 8 December 2026. [STATUS.md](STATUS.md) holds the results and [task_plan.md](task_plan.md) explains how to resume.

## Answer in brief

| Question | Answer |
|---|---|
| Do the ODE ingredients help? | No. A higher Taylor order, the nonlinear response q and a shared operator give no FID gain. A cheaper operator helps only because the saved parameters buy width. |
| What remains without them? | One Euler step of y′ = P y is (I + P) y. The block becomes linear factors around SiLU, which multiply out exactly into a plain MLP. |
| Why do these factors train better than the same MLP? | They make each update about three times larger. A plain MLP trained with a 12 times larger FFN learning rate ties them. |
| Is anything practical left? | A plain MLP of width 1200, trained with a larger FFN learning rate, ties native SwiGLU at epoch 160 with 26.5% fewer inference parameters. SwiGLU itself was fully trained only at the base rate. |

The evidence for each answer is linked in [STATUS.md](STATUS.md).

## Code

| Task | Entry point |
|---|---|
| Change an FFN block or inspect native SwiGLU | [ffn.py](ffn.py) · [model_jit.py](model_jit.py) |
| Train or evaluate on images | [main_jit.py](main_jit.py) · [engine_jit.py](engine_jit.py) · [denoiser.py](denoiser.py) |
| Launch and collect a CelebA study on Torch | [scripts/submit_celeba_ablation.py](scripts/submit_celeba_ablation.py) · [scripts/collect_celeba_ablation.py](scripts/collect_celeba_ablation.py) · [study registry](util/celeba_ablation.py) |
| Run a synthetic study | [studies/](studies/) |
| Servers, paths and environments | [docs/development.md](docs/development.md) |

## Reports, talk and records

- Reports [1](reports/report1/report1.pdf), [2](reports/report2/report2.pdf), [3](reports/report3/report3.pdf) and [4](reports/report4/report4.pdf) are all final and must not be edited.
- The final talk and its script are described in [presentations/README.md](presentations/README.md).
- [Experiment plan](refine-logs/EXPERIMENT_PLAN.md) with every registered CelebA run and its reading · [research index](docs/README.md) · [durable notes](notes.md) · [working rules](AGENTS.md).
- [UPSTREAM.md](UPSTREAM.md) records the JiT revision and the local changes. The earlier framework is kept on the [research-archive-20261101](https://github.com/Joni-z/ODE-FFN/tree/research-archive-20261101) branch.
