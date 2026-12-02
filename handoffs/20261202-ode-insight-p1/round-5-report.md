STATUS: DONE

**W3 在 FP32 下的求解器效应很小，而且能分辨出步数差异。** 在 L40S 上，W3 从一步 Euler 改为八步，最终速度变化 **0.046%**。固定一步、只切换 BF16 和 FP32，速度变化为 **1.048%**。K1 的结果不同：在 H100 上，八步 Euler 带来 **37.474%** 的变化，同卡一步精度差为 **1.073%**。

下表是 2,048 张图像、五个时间点合并后的速度变化。每列都以该卡、该精度的原模型一步输出为基准。

| 隐藏求解器 | W3 BF16 · A100 | W3 FP32 · L40S | K1 BF16 · A100 | K1 FP32 · H100 |
|---|---:|---:|---:|---:|
| Euler 1 步 | 0.000% | 0.000% | 0.000% | 0.000% |
| Euler 2 步 | 0.691% | 0.027% | 21.165% | 21.099% |
| Euler 4 步 | 0.697% | 0.040% | 32.203% | 32.177% |
| Euler 8 步 | 0.699% | 0.046% | 37.478% | 37.474% |
| RK4，8 步 | 0.703% | 0.052% | 43.266% | 43.284% |

两个模型的 FP32 一步 Euler 都与存储模型**逐元素完全相等**，覆盖全部 12 个 FFN 输出和最终速度。

## Changes

第 4–5 轮共涉及六个文件。

- 测量与校验代码：[precision.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/studies/ode_insight_20261202/precision.py)、[precision_export.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/studies/ode_insight_20261202/precision_export.py)、[verify_export.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/studies/ode_insight_20261202/verify_export.py)
- 数据与执行记录：[consistency-fp32.csv](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/consistency-fp32.csv)、[results.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/results.json)、[execution.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/execution.md)

## Checks

| 命令 | 退出码 | 结果 |
|---|---:|---|
| `python3 -B studies/ode_insight_20261202/precision_export.py submit` | 0 | K1 `25387584`、W3 `25387585` 分别在 H100、L40S 上完成 |
| `python3 -B studies/ode_insight_20261202/precision_export.py collect` | 0 | 936 行通过，包含 780 行求解器对照和 156 行同卡纯精度对照 |
| `python3 -B studies/ode_insight_20261202/verify_export.py` | 0 | 逐行核对卡型、分母差异、一步等价性、合并统计及 SHA256，全部通过 |
| `git status --short --untracked-files=all` | 0 | 所有文件均在任务允许的目录内，改动留在工作树中 |

## Questions

无。

## Notes

- 两组都触发了跨卡分母检查。相比 A100 的 BF16 参考值，K1 在 H100 上的最大相对差为 **0.504%**，出现在 `t=0.9` 的最终速度；W3 在 L40S 上为 **0.272%**，出现在 `t=0.9` 的第 0 个 FFN。两者均低于 **1.000%** 上限。
- 原作业 `25387149`、`25387151` 均在排队时撤回，各用时 0 GPU 秒，旧台账已保留。计时作业和两次正式测量共用 **438 GPU 秒（0.122 GPU 小时）**。本轮没有新增 FID 评估。