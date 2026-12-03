# ODE-FFN

Does evolving each token under a shared ODE improve generation in a flow-matching model? This repository tests feedforward layers inside the [JiT authors’ image model](https://github.com/LTH14/JiT/tree/cbc743a2ada5e9762697da2c83f8c4f8379e8c17), with native SwiGLU as the baseline.

## Findings

- **CelebA128.** At the common FFN learning rate, no ODE variant tested beats native SwiGLU at epoch 160 and matched parameters. At epoch 160, SwiGLU reaches FID50k 24.304. The best block with a learned operator P reaches 25.323, and it behaves like a plain wide MLP. Four-step midpoint reaches 27.681. [All models](STATUS.md#celeba128-epoch-160)
- **Synthetic data.** With the same bounded readout and training budget, SwiGLU has lower SW2 than four-step midpoint on Ring8 (0.054 vs. 0.076) and Product16 (0.023 vs. 0.028). [Matched comparisons](docs/report4/midpoint-refresh/README.md)
- **Inside the trained blocks.** The one-step ODE block fails under a finer hidden solve. The block trained with four midpoint steps stays consistent, because four midpoint steps resolve any such trained P well. [ODE insight](docs/report4/ode-insight/README.md)

## Code

| Task | Entry point |
|---|---|
| Change an ODE block or inspect the native baseline | [FFN implementations](ffn.py) · [JiT backbone](model_jit.py) |
| Train or evaluate on images | [Training entry point](main_jit.py) · [Epoch loop](engine_jit.py) · [Objective and sampler](denoiser.py) |
| Reproduce the CelebA runs | [Environment and validation](docs/celeba128-20261112/validation.md) · [Midpoint training and evaluation](docs/report4/celeba128-midpoint/README.md) |
| Run a synthetic study | [Study code](studies/) · [Equal-compute experiments](docs/report4/equal-compute/README.md) |

## Reports and records

[Report 1](reports/report1/report1.pdf) · [Report 2](reports/report2/report2.pdf) · [Report 3](reports/report3/report3.pdf) · [Final report (draft)](reports/report4/report4.pdf) · [Project status](STATUS.md) · [Research index](docs/README.md) · [Development paths](docs/development.md)

[Upstream provenance](UPSTREAM.md) records the JiT source revision and local changes. The [research archive branch](https://github.com/Joni-z/ODE-FFN/tree/research-archive-20261101) preserves the earlier framework.
