STATUS: BLOCKED

**Part A 已完成。Part C 的编译版 K=1 未能逐元素复现原模型，触发停止条件。** 同一份 K1 epoch-160 EMA、同一批 8 个输入、同一组标签，在 `t=0.5` 时，显式一步 Euler 与原模型的速度预测最大绝对差为 **0.03125**。未编译的 CUDA/BF16 探针在 K1 和 W3 上均逐元素相等。

Part A 已交付 **7 个模型、54 个训练里程碑和 7 组初始化，共 1,356 条算子记录**。完整 Part B、Part C 和两项 FID10k 均未产出。[算子表](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/operators.csv) · [描述图](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/figures/operators.png)

## Changes

全部为新增文件，位于指定 worktree。

| 目录 | 文件 |
|---|---|
| `docs/report4/ode-insight/` | `operators.csv`、`results.json`、`execution.md`、`figures/operators.png` |
| `studies/ode_insight_20261202/` | `common.py`、`operators.py`、`bank.py`、`flow.py`、`consistency.py`、`fid.py`、`probe.py`、`check.py`、`collect.py`、`figures.py`、`submit.py`、`watch.py`、`job.sh` |

## Checks

| 命令 | 退出码 | 关键输出 |
|---|---:|---|
| `PYTHONPATH=. /Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python -B studies/ode_insight_20261202/check.py` | 0 | 三类算子的谱统计、BF16/FP32 精确中位数、逐 token 更新比率、Euler 和 RK4 对照均通过 |
| `bash studies/ode_insight_20261202/job.sh probe`，作业 `25379433` | 0 | K1、W3 的 epoch-160 哈希匹配历史记录；未编译 K=1 速度逐元素相等 |
| `bash studies/ode_insight_20261202/job.sh fid 1 pilot`，作业 `25379672` | 1 | `ValueError: Compiled K=1 velocity differs: 0.03125` |
| `PYTHONPATH=. /scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python -B studies/ode_insight_20261202/collect.py --at-stop` | 0 | `PARTIAL PASS: 1356 A rows; 61 model/epoch identities; compiled K=1 max abs 0.03125` |
| `python3 -B studies/ode_insight_20261202/figures.py --operators-only` | 0 | 已生成算子描述图 |
| `git diff --check`、`git status --short --untracked-files=all` | 0 | 只列出上述 17 个新增文件 |

## Questions

1. 是否批准先用**两个独立进程**，在相同输入、batch 形状和编译设置下重放原模型与显式 K=1，逐块定位首个差异？建议保留逐元素相等的判据，通过后再继续 B、C 和 FID10k。

## Notes

失败日志在报错前记录了 `JiTBlock.forward` 达到 Dynamo 的 8 次重编译上限，最后一次触发条件涉及 BF16 与 Float 输入。这个警告提供了复查方向，尚不足以确定差异原因。

本任务的 16 个 Slurm 作业均已结束，合计 **1,471 GPU 秒（0.409 GPU 小时）**。每个作业的 ID、终态、用时和失败日志路径均已记录。[执行记录](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/execution.md) · [哈希与探针结果](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/results.json)