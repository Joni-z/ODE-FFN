# S2 synthetic learning-rate grid

Each entry gives selection / confirmation pooled SW2. Bold entries mark the factor with the lowest selection median for that architecture and task. Each median uses live weights at 16k, 18k and 20k updates. Lower is better.

| Task | Cell | Parameters | ×0.5 | ×1 | ×2 | ×4 | ×8 |
|---|---|---:|---:|---:|---:|---:|---:|
| Ring8 | S-N1 | 56,706 | **0.101 / 0.079** | 0.122 / 0.117 | 0.141 / 0.137 | 0.144 / 0.139 | 0.149 / 0.143 |
| Ring8 | S-R1 | 81,282 | **0.122 / 0.108** | 0.153 / 0.148 | 0.178 / 0.167 | 0.175 / 0.167 | 0.188 / 0.183 |
| Ring8 | midpoint4 | 56,706 | **0.097 / 0.093** | 0.099 / 0.090 | 0.120 / 0.112 | 0.111 / 0.105 | 0.102 / 0.100 |
| Ring8 | euler1 | 56,706 | 0.104 / 0.091 | 0.120 / 0.109 | 0.108 / 0.098 | **0.097 / 0.097** | 0.113 / 0.111 |
| Ring8 | linear | 56,706 | **0.103 / 0.087** | 0.115 / 0.109 | 0.150 / 0.148 | 0.168 / 0.166 | 0.152 / 0.148 |
| Ring8 | plain | 56,706 | **0.096 / 0.081** | 0.132 / 0.130 | 0.157 / 0.153 | 0.153 / 0.145 | 0.147 / 0.138 |
| Ring8 | swiglu64 | 56,766 | **0.099 / 0.088** | 0.109 / 0.097 | 0.137 / 0.116 | 0.140 / 0.124 | 0.142 / 0.130 |
| Product16 | S-N1 | 58,512 | 0.068 / 0.060 | 0.072 / 0.071 | 0.076 / 0.072 | **0.066 / 0.063** | 0.067 / 0.064 |
| Product16 | S-R1 | 83,088 | 0.067 / 0.063 | 0.070 / 0.070 | **0.066 / 0.062** | 0.071 / 0.067 | 0.088 / 0.086 |
| Product16 | midpoint4 | 58,512 | **0.043 / 0.045** | 0.060 / 0.061 | 0.068 / 0.063 | 0.063 / 0.058 | 0.061 / 0.060 |
| Product16 | euler1 | 58,512 | **0.044 / 0.045** | 0.061 / 0.058 | 0.069 / 0.063 | 0.064 / 0.061 | 0.058 / 0.053 |
| Product16 | linear | 58,512 | 0.070 / 0.067 | **0.064 / 0.058** | 0.086 / 0.087 | 0.079 / 0.076 | 0.074 / 0.067 |
| Product16 | plain | 58,512 | 0.070 / 0.064 | 0.071 / 0.067 | 0.074 / 0.070 | **0.058 / 0.057** | 0.063 / 0.062 |
| Product16 | swiglu64 | 58,572 | **0.045 / 0.042** | 0.052 / 0.049 | 0.052 / 0.051 | 0.048 / 0.048 | 0.054 / 0.054 |

## Confirmation comparisons

O is the lower confirmation score of the two ISRU cells. C is the lowest of plain, linear and SwiGLU. The two Xavier-initialized controls use the same six W draws.

| Task | Rates | O (cell, factor) | C (cell, factor) | S-N1 (factor) | S-R1 (factor) |
|---|---|---|---|---|---|
| Ring8 | base | 0.090 (midpoint4, ×1) | 0.097 (swiglu64, ×1) | 0.117 (S-N1, ×1) | 0.148 (S-R1, ×1) |
| Ring8 | tuned | 0.093 (midpoint4, ×0.5) | 0.081 (plain, ×0.5) | 0.079 (S-N1, ×0.5) | 0.108 (S-R1, ×0.5) |
| Product16 | base | 0.058 (euler1, ×1) | 0.049 (swiglu64, ×1) | 0.071 (S-N1, ×1) | 0.070 (S-R1, ×1) |
| Product16 | tuned | 0.045 (euler1, ×0.5) | 0.042 (swiglu64, ×0.5) | 0.063 (S-N1, ×4) | 0.062 (S-R1, ×2) |

## Euler folds on the confirmation stream

Counts sum negative step determinants over six flows and three checkpoints. Each flow uses 1,024 indexed states per checkpoint, giving 18,432 trials per cell. The linear Jacobian is constant within a flow and checkpoint.

| Task | Cell | ×0.5 | ×1 | ×2 | ×4 | ×8 |
|---|---|---:|---:|---:|---:|---:|
| Ring8 | linear | 0 | 2,048 | 0 | 6,144 | 7,168 |
| Ring8 | euler1 | 797 | 1,914 | 4,061 | 3,668 | 6,011 |
| Product16 | linear | 0 | 0 | 5,120 | 4,096 | 11,264 |
| Product16 | euler1 | 41 | 3,598 | 268 | 918 | 8,398 |

New completed trainings: 66. Reused S1 trainings: 4. Failed trainings: 0.
Each task uses model seed 0, batch size 512, and AdamW at 3e-4 times the listed factor for every parameter. Each stream uses eight banks of 4,096 samples, 256 directions and Heun128. SwiGLU uses the pinned nominal width 64 (42 gate channels). The plain and linear controls use the original P draws. S-R1 adds two residual linear maps to each S-N1 block.

Full precision and checkpoint-level bindings are in [lrgrid.csv](lrgrid.csv) and [lrgrid.json](lrgrid.json). Commands and verification are in the [worker report](../../../handoffs/20261203-synthetic-lr-grid/round-1-report.md).
