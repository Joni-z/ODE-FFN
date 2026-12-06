# ODE-FFN

Does evolving each token under a shared ODE improve generation in a flow-matching model? This repository tests feedforward layers inside the [JiT authors’ image model](https://github.com/LTH14/JiT/tree/cbc743a2ada5e9762697da2c83f8c4f8379e8c17), with native SwiGLU as the baseline.

## Final findings

The project is complete. The final report is [Report 4](reports/report4/report4.pdf), finalized on 6 December 2026; the talk deck is [presentations/talk.pptx](presentations/talk.pptx). It answers three questions on CelebA128, with seed 0 and a registered decision rule (a difference needs 1.000 FID50k at epoch 160 with the same sign at 120 and 140).

1. **Does an ODE block improve image quality?** No. Native SwiGLU scored 24.304. The best ODE block, the one-step Euler block K1 at four times the FFN learning rate, scored 24.586: negligible by the rule. [All models](STATUS.md#celeba128-epoch-160)
2. **What does the ODE part contribute?** Its nonlinear response nothing measurable, at the base and at the fourfold rate. The useful part is linear: factors that merge exactly into an ordinary MLP after training, yet improve training (3.814 FID at the base rate, 1.487 at four times the rate). They enlarge the effective training step about threefold; whether that explains the whole benefit is not established. [Evidence](docs/report4/ode-properties/README.md)
3. **Is the trained hidden map an ODE flow?** One-step blocks often are provably not: 12 of 24 maps fold in K1 at epoch 160, without hurting FID. The four-step midpoint model showed no fold.

On the synthetic tasks no ODE advantage survives learning-rate tuning, and the professor's equivariance explanation for weight sharing is not supported. [Plan and registered readings](refine-logs/EXPERIMENT_PLAN.md)

## Code

| Task | Entry point |
|---|---|
| Change an ODE block or inspect the native baseline | [FFN implementations](ffn.py) · [JiT backbone](model_jit.py) |
| Train or evaluate on images | [Training entry point](main_jit.py) · [Epoch loop](engine_jit.py) · [Objective and sampler](denoiser.py) |
| Reproduce the CelebA runs | [Environment and validation](docs/celeba128-20261112/validation.md) · [Midpoint training and evaluation](docs/report4/celeba128-midpoint/README.md) |
| Run a synthetic study | [Study code](studies/) · [Equal-compute experiments](docs/report4/equal-compute/README.md) |

## Reports and records

[Report 1](reports/report1/report1.pdf) · [Report 2](reports/report2/report2.pdf) · [Report 3](reports/report3/report3.pdf) · [Report 4 (final)](reports/report4/report4.pdf) · [Project status](STATUS.md) · [Research index](docs/README.md) · [Development paths](docs/development.md)

[Upstream provenance](UPSTREAM.md) records the JiT source revision and local changes. The [research archive branch](https://github.com/Joni-z/ODE-FFN/tree/research-archive-20261101) preserves the earlier framework.
