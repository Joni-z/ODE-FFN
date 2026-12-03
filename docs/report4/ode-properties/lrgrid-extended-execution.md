# S2b extended synthetic learning-rate grid

S2b completed 42 of 42 new seed-0 trainings. The eight-factor grid includes the 70 S2 configurations. Each entry is the median pooled SW2 over live checkpoints at 16k, 18k and 20k. Each stream pools eight 4,096-sample banks at native depth, with outer Heun128 and 256 directions. Bold marks the selection-stream choice in both tables.

## Selection SW2

| Task | Model | Parameters | ×0.0625 | ×0.125 | ×0.25 | ×0.5 | ×1 | ×2 | ×4 | ×8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ring8 | S-N1 | 56,706 | 0.211 | 0.118 | 0.103 | **0.101** | 0.122 | 0.141 | 0.144 | 0.149 |
| Ring8 | S-R1 | 81,282 | 0.161 | 0.109 | **0.107** | 0.122 | 0.153 | 0.178 | 0.175 | 0.188 |
| Ring8 | midpoint4 | 56,706 | 0.234 | 0.124 | **0.083** | 0.097 | 0.099 | 0.120 | 0.111 | 0.102 |
| Ring8 | euler1 | 56,706 | 0.223 | 0.115 | **0.072** | 0.104 | 0.120 | 0.108 | 0.097 | 0.113 |
| Ring8 | linear | 56,706 | 0.219 | 0.105 | **0.088** | 0.103 | 0.115 | 0.150 | 0.168 | 0.152 |
| Ring8 | plain | 56,706 | 0.192 | **0.088** | 0.093 | 0.096 | 0.132 | 0.157 | 0.153 | 0.147 |
| Ring8 | swiglu64 | 56,766 | **0.088** | 0.092 | 0.098 | 0.099 | 0.109 | 0.137 | 0.140 | 0.142 |
| Product16 | S-N1 | 58,512 | 0.058 | **0.055** | 0.063 | 0.068 | 0.072 | 0.076 | 0.066 | 0.067 |
| Product16 | S-R1 | 83,088 | 0.120 | **0.051** | 0.068 | 0.067 | 0.070 | 0.066 | 0.071 | 0.088 |
| Product16 | midpoint4 | 58,512 | 0.122 | 0.099 | 0.055 | **0.043** | 0.060 | 0.068 | 0.063 | 0.061 |
| Product16 | euler1 | 58,512 | 0.129 | 0.076 | 0.051 | **0.044** | 0.061 | 0.069 | 0.064 | 0.058 |
| Product16 | linear | 58,512 | 0.125 | 0.068 | **0.053** | 0.070 | 0.064 | 0.086 | 0.079 | 0.074 |
| Product16 | plain | 58,512 | 0.056 | 0.052 | **0.049** | 0.070 | 0.071 | 0.074 | 0.058 | 0.063 |
| Product16 | swiglu64 | 58,572 | 0.045 | 0.042 | **0.040** | 0.045 | 0.052 | 0.052 | 0.048 | 0.054 |

## Confirmation SW2

| Task | Model | Parameters | ×0.0625 | ×0.125 | ×0.25 | ×0.5 | ×1 | ×2 | ×4 | ×8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ring8 | S-N1 | 56,706 | 0.203 | 0.110 | 0.081 | **0.079** | 0.117 | 0.137 | 0.139 | 0.143 |
| Ring8 | S-R1 | 81,282 | 0.149 | 0.083 | **0.092** | 0.108 | 0.148 | 0.167 | 0.167 | 0.183 |
| Ring8 | midpoint4 | 56,706 | 0.224 | 0.114 | **0.064** | 0.093 | 0.090 | 0.112 | 0.105 | 0.100 |
| Ring8 | euler1 | 56,706 | 0.215 | 0.094 | **0.076** | 0.091 | 0.109 | 0.098 | 0.097 | 0.111 |
| Ring8 | linear | 56,706 | 0.210 | 0.090 | **0.083** | 0.087 | 0.109 | 0.148 | 0.166 | 0.148 |
| Ring8 | plain | 56,706 | 0.183 | **0.076** | 0.078 | 0.081 | 0.130 | 0.153 | 0.145 | 0.138 |
| Ring8 | swiglu64 | 56,766 | **0.077** | 0.076 | 0.076 | 0.088 | 0.097 | 0.116 | 0.124 | 0.130 |
| Product16 | S-N1 | 58,512 | 0.058 | **0.055** | 0.057 | 0.060 | 0.071 | 0.072 | 0.063 | 0.064 |
| Product16 | S-R1 | 83,088 | 0.114 | **0.050** | 0.062 | 0.063 | 0.070 | 0.062 | 0.067 | 0.086 |
| Product16 | midpoint4 | 58,512 | 0.117 | 0.093 | 0.047 | **0.045** | 0.061 | 0.063 | 0.058 | 0.060 |
| Product16 | euler1 | 58,512 | 0.124 | 0.076 | 0.047 | **0.045** | 0.058 | 0.063 | 0.061 | 0.053 |
| Product16 | linear | 58,512 | 0.119 | 0.069 | **0.053** | 0.067 | 0.058 | 0.087 | 0.076 | 0.067 |
| Product16 | plain | 58,512 | 0.055 | 0.052 | **0.051** | 0.064 | 0.067 | 0.070 | 0.057 | 0.062 |
| Product16 | swiglu64 | 58,572 | 0.046 | 0.039 | **0.038** | 0.042 | 0.049 | 0.051 | 0.048 | 0.054 |

## Confirmation comparisons

O is the better of the two ISRU cells by confirmation score. C is the best of plain, linear and SwiGLU at their respective rates. The two shell controls are listed separately.

| Task | Rates | O (model, factor) | C (model, factor) | S-N1 (factor) | S-R1 (factor) |
|---|---|---|---|---|---|
| Ring8 | base | 0.090 (midpoint4, ×1) | 0.097 (swiglu64, ×1) | 0.117 (×1) | 0.148 (×1) |
| Ring8 | tuned | 0.064 (midpoint4, ×0.25) | 0.076 (plain, ×0.125) | 0.079 (×0.5) | 0.092 (×0.25) |
| Product16 | base | 0.058 (euler1, ×1) | 0.049 (swiglu64, ×1) | 0.071 (×1) | 0.070 (×1) |
| Product16 | tuned | 0.045 (euler1, ×0.5) | 0.038 (swiglu64, ×0.25) | 0.055 (×0.125) | 0.050 (×0.125) |

## Euler folds

Each count is the number of negative step determinants among 18,432 confirmation flow inputs across three checkpoints. The linear Jacobian is constant within a flow and checkpoint.

| Task | Model | ×0.0625 | ×0.125 | ×0.25 | ×0.5 | ×1 | ×2 | ×4 | ×8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ring8 | linear | 0 | 0 | 0 | 0 | 2,048 | 0 | 6,144 | 7,168 |
| Ring8 | euler1 | 0 | 174 | 1,324 | 797 | 1,914 | 4,061 | 3,668 | 6,011 |
| Product16 | linear | 0 | 0 | 0 | 0 | 0 | 5,120 | 4,096 | 11,264 |
| Product16 | euler1 | 0 | 0 | 0 | 41 | 3,598 | 268 | 918 | 8,398 |

The grid is still truncated for 1 of 14 choices. These selected the lowest factor (×0.0625): Ring8 swiglu64.

[Full-precision CSV](lrgrid-extended.csv) · [Checkpoint bindings](lrgrid-extended.json) · [Round 2 report](../../../handoffs/20261203-synthetic-lr-grid/round-2-report.md)
