# E7 effective step size on CelebA checkpoints

All measurements use live seed-0 JiT-B/16 weights. The [CSV](stepsize.csv) contains each evaluation-time and pooled FFN change, each measured gradient and each Gaussian draw. The [JSON](stepsize.json) binds the checkpoint and stream hashes, records the inputs to the readings and lists the Slurm allocations. The coordinator applies the [registered readings](protocol.md#e7-revised-3-december-before-any-e7-measurement).

## E7a · gradient and geometry

Each milestone contributes 192 observations (12 blocks, two sides, eight fixed batches). The two component columns are the medians of the W and P gradient L1 norms divided by the effective gradient L1 norm. κ₀ is the median of 20 Gaussian-gradient draws for the same factors. The last two columns summarize those geometry baselines and the per-observation ratios.

| Epoch | W part | P part | κ | κ₀ | κ / κ₀ |
|---|---:|---:|---:|---:|---:|
| 20 | 1.190 | 1.343 | 2.493 | 2.547 | 0.982 |
| 40 | 1.190 | 1.470 | 2.586 | 2.567 | 1.011 |
| 60 | 1.212 | 1.403 | 2.598 | 2.591 | 1.006 |
| 80 | 1.201 | 1.545 | 2.756 | 2.617 | 1.058 |
| 100 | 1.224 | 1.486 | 2.837 | 2.644 | 1.075 |
| 120 | 1.230 | 1.572 | 2.812 | 2.669 | 1.059 |
| 140 | 1.229 | 1.596 | 2.831 | 2.697 | 1.058 |
| 160 | 1.243 | 1.576 | 2.866 | 2.725 | 1.055 |
| pooled | 1.209 | 1.515 | 2.648 | 2.622 | 1.027 |

Across the 1,536 trained-gradient rows, G contains 6 exact zeros in 1,415,577,600 entries. Per-row counts are in the CSV for G and both factor gradients. The float64 two-sided sign-step check used η = 1e−5. Absolute errors were 8.622e-10 (input) and 1.058e-09 (output).

## E7c · paired restarts from R1

F keeps R1’s factors. D1, D2 and D4 use the effective projections formed in float64 and stored in float32. All trainable parameters restart with empty AdamW state. The base rate is 5e−5. D2 and D4 scale only the 24 FFN matrices. All four arms take the same 50 batches, then discard the updates. Each u below is the median of 12 blockwise changes on the readout bank. The loss columns average the four held-out recipe batches.

| Epoch | Arm | u₁ | u₈ | u₅₀ | Loss before | Loss after | Decrease |
|---:|---|---:|---:|---:|---:|---:|---:|
| 20 | F | 0.044 | 0.097 | 0.157 | 0.038 | 0.039 | -8.397e-04 |
| 20 | D1 | 0.015 | 0.037 | 0.060 | 0.038 | 0.038 | -2.236e-04 |
| 20 | D2 | 0.030 | 0.072 | 0.121 | 0.038 | 0.038 | -5.823e-04 |
| 20 | D4 | 0.060 | 0.143 | 0.243 | 0.038 | 0.039 | -1.326e-03 |
| 60 | F | 0.030 | 0.064 | 0.086 | 0.032 | 0.032 | 1.041e-05 |
| 60 | D1 | 0.009 | 0.022 | 0.028 | 0.032 | 0.031 | 1.882e-04 |
| 60 | D2 | 0.018 | 0.042 | 0.055 | 0.032 | 0.031 | 1.059e-04 |
| 60 | D4 | 0.036 | 0.085 | 0.119 | 0.032 | 0.032 | -1.395e-04 |
| 100 | F | 0.022 | 0.050 | 0.056 | 0.030 | 0.030 | 8.161e-05 |
| 100 | D1 | 0.007 | 0.016 | 0.021 | 0.030 | 0.030 | 1.185e-04 |
| 100 | D2 | 0.015 | 0.032 | 0.038 | 0.030 | 0.030 | 1.165e-04 |
| 100 | D4 | 0.029 | 0.067 | 0.075 | 0.030 | 0.030 | -4.843e-05 |
| 160 | F | 0.017 | 0.035 | 0.051 | 0.029 | 0.029 | 7.929e-06 |
| 160 | D1 | 0.006 | 0.011 | 0.019 | 0.029 | 0.029 | 9.750e-05 |
| 160 | D2 | 0.011 | 0.021 | 0.034 | 0.029 | 0.029 | 5.095e-05 |
| 160 | D4 | 0.022 | 0.041 | 0.061 | 0.029 | 0.029 | -4.772e-05 |

| Epoch | u₈(F) / u₈(D1) | Equivalent rate multiplier | Loss decrease F / D1 | Initial FFN difference¹ | Initial velocity difference¹ |
|---:|---:|---|---:|---:|---:|
| 20 | 2.662 | 2.702 | 3.756 | 1.234e-06 | 2.771e-06 |
| 60 | 2.917 | 3.003 | 0.055 | 1.428e-06 | 2.576e-06 |
| 100 | 3.102 | 3.034 | 0.689 | 1.416e-06 | 2.430e-06 |
| 160 | 3.155 | 3.382 | 0.081 | 1.446e-06 | 2.455e-06 |

¹ Maximum per-image relative L2 difference in strict float32 on the 256 readout images at five times. The FFN column also takes the maximum across blocks. D1, D2 and D4 had identical initial FFN hashes within each epoch.

The median interpolated multiplier across the four epochs was 3.018.

## E7b · restored AdamW updates

Each cell gives median u after one / eight updates. Readouts pool squared norms in float64 across all tokens and all five times within each block. An em dash marks an unavailable measurement.

| Model | Epoch 20 | Epoch 60 | Epoch 100 | Epoch 160 |
|---|---:|---:|---:|---:|
| native | — | — | 0.002 / 0.013 | 0.002 / 0.012 |
| K1 | 0.004 / 0.016 | 0.004 / 0.018 | 0.005 / 0.020 | 0.004 / 0.021 |
| K8 | 0.005 / 0.017 | 0.005 / 0.025 | 0.006 / 0.029 | 0.005 / 0.029 |
| R1 | 0.006 / 0.019 | 0.004 / 0.023 | 0.004 / 0.023 | 0.004 / 0.020 |
| R4 | 0.004 / 0.013 | 0.002 / 0.012 | 0.002 / 0.011 | 0.002 / 0.011 |
| W1 | 0.005 / 0.017 | 0.005 / 0.024 | 0.005 / 0.025 | 0.005 / 0.026 |
| W2 | 0.004 / 0.017 | 0.005 / 0.021 | 0.004 / 0.024 | 0.004 / 0.024 |
| W3 | 0.003 / 0.015 | 0.003 / 0.015 | 0.003 / 0.014 | 0.002 / 0.013 |
| T | 0.005 / 0.014 | 0.003 / 0.016 | 0.003 / 0.015 | 0.002 / 0.015 |
| T2 | 0.006 / 0.020 | 0.005 / 0.023 | 0.004 / 0.024 | — |
| M4 | 0.006 / 0.017 | 0.005 / 0.022 | 0.005 / 0.028 | 0.005 / 0.026 |
| N1 | 0.002 / 0.008 | 0.002 / 0.010 | 0.002 / 0.010 | 0.002 / 0.010 |
| N1i | 0.003 / 0.007 | 0.002 / 0.009 | 0.002 / 0.009 | — |
| N1i-2x | 0.004 / 0.013 | 0.003 / 0.015 | 0.003 / 0.015 | — |
| N1i-4x | 0.006 / 0.025 | 0.004 / 0.024 | 0.004 / 0.020 | 0.003 / 0.019 |

| Epoch | u₈(R1) / u₈(N1) | u₈(R1) / u₈(N1i) |
|---:|---:|---:|
| 20 | 2.555 | 2.827 |
| 60 | 2.393 | 2.654 |
| 100 | 2.333 | 2.535 |
| 160 | 1.890 | — |

Available numbered checkpoints were inventoried before production. Missing model–epoch pairs were T2 160, native 20, native 60, N1i 160, N1i-2x 160.

## Verification and compute

At N1i-2x epoch 60, the first fixed batch produced identical loss (0.031480700), CUDA RNG state, and 951/951 model, AdamW and EMA tensors using the measurement update and the repository’s train_one_epoch. The restored group rates were 5e−5, 5e−5 and 1e−4. Each restored optimizer used the recorded AdamW age of 635 updates per completed epoch.

The readout bank uses the first 256 Part B images at t = 0.1, 0.3, 0.5, 0.7 and 0.9 with their recorded noise. FFN inputs and reference outputs were captured before any update. The 50 training batches are disjoint from the readout and the four held-out loss batches. E7a and E7b share the first eight training batches with E7c. Native recipe RNG draws were replayed from the recorded per-batch CUDA states. The JSON records indices and SHA256 digests for images, sampled times, scaled noise and labels.

All readouts and collapsed-model gradients use strict float32. Factor products and reductions use float64. Updates and held-out loss evaluation use recipe bf16 autocast. Each live model and both shadow EMAs were discarded.

All jobs used one NVIDIA H200 each under `torch_pr_637_tandon_advanced`. Including both probes, the projected cost was 0.605 GPU-hours, the combined wall limit including elapsed probe time was 0.960, and Slurm charged 0.391. Jobs were 25486210, 25486374, 25490728, 25490729, 25490730, 25490731, 25490732, 25490733.

Raw rows, stream manifests, job outputs and source are under `/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/stepsize/` on Torch. The [verifier](../../../studies/ode_properties_20261202/stepsize/verify.py) recomputes the published rows and reading inputs from those records.
