# S1 solver ladder execution

All ten seed-0 runs completed 20,000 updates. Each score is the median of three pooled confirmation SW2 values, at 16k, 18k and 20k. Each checkpoint uses eight 4,096-source banks, the fixed 256 directions and outer Heun128. The Euler-trained models use Euler at every inference depth. All midpoint-trained models use midpoint.

| Task | Training solver | N=1 | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Ring8 | euler1 | 0.109 | 0.230 | 0.280 | 0.303 | 0.314 | 0.319 |
| Ring8 | midpoint1 | 0.098 | 0.133 | 0.142 | 0.144 | 0.144 | 0.144 |
| Ring8 | midpoint2 | 0.111 | 0.115 | 0.124 | 0.127 | 0.127 | 0.127 |
| Ring8 | midpoint4 | 0.114 | 0.090 | 0.090 | 0.091 | 0.091 | 0.091 |
| Ring8 | midpoint8 | 0.120 | 0.091 | 0.089 | 0.089 | 0.089 | 0.089 |
| Product16 | euler1 | 0.058 | 0.382 | 0.517 | 0.578 | 0.607 | 0.621 |
| Product16 | midpoint1 | 0.056 | 0.095 | 0.120 | 0.127 | 0.129 | 0.129 |
| Product16 | midpoint2 | 0.093 | 0.058 | 0.063 | 0.065 | 0.066 | 0.066 |
| Product16 | midpoint4 | 0.107 | 0.067 | 0.061 | 0.060 | 0.059 | 0.059 |
| Product16 | midpoint8 | 0.113 | 0.070 | 0.062 | 0.060 | 0.060 | 0.060 |

## Native-depth fold counts and operator norms

The counts pool six hidden flows, 1,024 inputs per flow and three checkpoints, for 18,432 flow inputs per row. Each input counts once if any solver step reverses orientation. Full-map reversal uses the product of all step signs. The reported norms are the maxima across the same flows and checkpoints.

| Task | Training solver | Any negative step | Fraction | Negative full map | Fraction | Max ‖P‖₂ | Max h‖P‖₂ |
|---|---|---:|---:|---:|---:|---:|---:|
| Ring8 | euler1 | 1,914 | 0.104 | 1,914 | 0.104 | 2.845 | 2.845 |
| Ring8 | midpoint1 | 0 | 0.000 | 0 | 0.000 | 3.070 | 3.070 |
| Ring8 | midpoint2 | 0 | 0.000 | 0 | 0.000 | 3.120 | 1.560 |
| Ring8 | midpoint4 | 0 | 0.000 | 0 | 0.000 | 3.071 | 0.768 |
| Ring8 | midpoint8 | 0 | 0.000 | 0 | 0.000 | 3.043 | 0.380 |
| Product16 | euler1 | 3,598 | 0.195 | 3,598 | 0.195 | 4.497 | 4.497 |
| Product16 | midpoint1 | 0 | 0.000 | 0 | 0.000 | 3.059 | 3.059 |
| Product16 | midpoint2 | 0 | 0.000 | 0 | 0.000 | 3.216 | 1.608 |
| Product16 | midpoint4 | 0 | 0.000 | 0 | 0.000 | 3.219 | 0.805 |
| Product16 | midpoint8 | 0 | 0.000 | 0 | 0.000 | 3.220 | 0.403 |

The first 128 sources of each bank contribute one corrected outer state each. Source i supplies the hidden-flow inputs at the first field call of Heun step i (i = 0, …, 127). The sampler runs in float32. Step Jacobians are evaluated in float64 from those observed hidden inputs and the checkpoint operators.

Both native midpoint-4 endpoints reproduce the archived model tensors, runtime buffers, data-generator state and all eight generated banks exactly. The retained live weights use the pinned seed-0 synthetic trainer and archived training splits.

The [CSV](ladder.csv) gives all 60 matrix entries and pooled fold fractions. The [JSON](ladder.json) includes the 180 checkpoint evaluations, per-flow norms and determinant counts, checkpoint hashes and raw array bindings. See the [worker report](../../../handoffs/20261202-odeprop-ladder/round-1-report.md) for commands and verification.
