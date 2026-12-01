STATUS: DONE

G2 和 Gexp 均已通过 CPU 检查、Torch CUDA 预检和 E0。两组都保留了原生 SwiGLU 的 **130,405,632 个参数、全部 183 个初始张量和相同的 RNG 状态**。两条门控公式的 float64 最大误差均为 0。

**Gexp 的隐藏值更大。** 在各自的 8 次更新中，G2 的最大 `|h|` 为 **6.412**，Gexp 为 **10.529**。两组每一步的 loss 都有限。正式训练尚未提交，因此目前只有预检结果，还没有 G2 或 Gexp 的生成 FID。[运行说明与启动命令](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-celeba-gate-m0/docs/celeba128-gate-20261202/README.md)

## Changes

| 范围 | 文件 |
|---|---|
| 门控实现与 CLI | `ffn.py`、`main_jit.py` |
| 实验注册与收据验证 | `util/celeba_ablation.py`、`util/ablation_proof.py` |
| 调度与收集 | `scripts/celeba_ablation_stage.py`、`scripts/submit_celeba_ablation.py`、`scripts/collect_celeba_ablation.py`、`slurm/celeba_ablation.slurm`、新增 `slurm/celeba_gate.slurm` |
| CPU、CUDA 与收集器测试 | 修改 `tests/check_celeba_ablation.py`、`tests/check_celeba_width_results.py`；新增 `tests/check_celeba_gate.py`、`tests/check_celeba_gate_results.py` |
| 新增证据 | `docs/celeba128-gate-20261202/` 下的 `README.md`、`cpu.json`、`readiness.json`、`timing.json`、`E0.json` |

## Checks

**Torch 四个作业均以 `0:0` 完成**，使用账户 `torch_pr_637_tandon_advanced`。两组预检均为 batch 256，每个 block 的 8 次训练前向全部纳入隐藏值测量。

| 预检 | Job | GPU | 有限 loss | 最大 `\|h\|` | 秒/更新 | 峰值训练显存 | Heun50 秒/批 |
|---|---:|---|---:|---:|---:|---:|---:|
| G2 | 25334247 | H200 | 8/8 | 6.412 | 0.050 | 13.043 GiB | 1.547 |
| Gexp | 25334248 | A100 80 GB | 8/8 | 10.529 | 0.115 | 13.002 GiB | 3.622 |

**E0 两项均通过 0.300 容差。** checkpoint 哈希、seed、EMA、采样器、图像数和参考数据均与历史复评一致。[E0 收据](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-celeba-gate-m0/docs/celeba128-gate-20261202/E0.json)

| Epoch-160 checkpoint | Job | GPU | FID50k | 相对历史值 | 耗时 |
|---|---:|---|---:|---:|---:|
| 原生 SwiGLU | 25334249 | A100 80 GB | 24.341 | +0.037 | 1,019 秒 |
| Dense K1 | 25334250 | A100 80 GB | 27.830 | +0.041 | 1,007 秒 |

**本地 15 个检查脚本全部退出 `0`。** 12 个旧模型或阶数组合的初始状态、固定批次损失和梯度均复现。三个已有完整结果的研究共六份 JSON/CSV 逐字节一致。Torch 源码副本与 CPU 收据的 30 个哈希全部相符。[CPU 收据](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-celeba-gate-m0/docs/celeba128-gate-20261202/cpu.json)

| 命令 | 退出码 | 关键输出 |
|---|---:|---|
| `python -B tests/check_celeba_gate.py --device cpu --output docs/celeba128-gate-20261202/cpu.json` | 0 | `GATE_M0 cpu PASS` |
| `python -B tests/check_celeba_gate_results.py` | 0 | `Ran 4 tests`，`OK` |
| `python -B scripts/collect_celeba_ablation.py --study gate preflight` | 0 | `{'swiglu_ode2': 9.409, 'swiglu_exp': 9.798}` GPU-h 至 epoch 160，含八次 FID |
| `python -B scripts/collect_celeba_ablation.py --study gate e0` | 0 | `{'swiglu': 24.3405882742332, 'isru_d': 27.82952271751472}` |
| `python -B scripts/submit_celeba_ablation.py --study gate --dry-run` | 0 | `16 training allocations, 16 FID50k allocations; dry run` |
| `python -B scripts/collect_celeba_ablation.py --study gate status` 和同命令的 `results` 阶段 | 各 1，符合预期 | `gate launch commit is not registered; status and results are unavailable` |
| `git diff --check`、`git status --short --untracked-files=all` | 各 0 | 无格式错误，仅列出上表 18 个文件 |

## Questions

无。

## Notes

按各自实测卡型，跑到 epoch 100 并完成五次 FID，预计 G2 用 **5.881 GPU-h**，Gexp 用 **6.124 GPU-h**。两组卡型不同，不能据此比较架构速度。正式训练交由 Claude 审阅后启动，所有改动均留在指定工作树，尚未提交。[计时依据](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-celeba-gate-m0/docs/celeba128-gate-20261202/timing.json)