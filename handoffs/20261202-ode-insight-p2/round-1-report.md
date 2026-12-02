**Part 2 已完成。** M4 的八个训练里程碑全部找到。六个模型 × 四种采样步数的 **24 项 FID10k**、每个模型的 **512 条生成轨迹**，以及 M4 的隐藏流测量均已导出。独立验证器从原始记录重算了全部汇总统计和 D(N)。实际用量为 **2.205 GPU 小时**，含两次失败尝试，低于 8 小时上限。

**M4 隐藏流。** 在 2,048 张固定图像和五个时间点上，24 个流各自的相对位移中位数介于 **0.604–1.486**。对同一组 256 个 token 做 float64 前向再反向积分，4、16、64 步的相对往返误差中位数分别为 **4.287×10⁻³、6.732×10⁻⁵、1.052×10⁻⁶**。

**生成流。** 下表均为同一 H100 卡型、同一初始噪声下的 FID10k。D(N) 是该模型 N 步的 FID 减去其自身 50 步的 FID，差值在舍入前计算。

| 模型 | 5 步 | 10 步 | 20 步 | 50 步 | D(10) | D(20) |
|---|---:|---:|---:|---:|---:|---:|
| Native SwiGLU | 55.194 | 36.612 | 28.241 | 25.558 | 11.054 | 2.683 |
| K1 | 56.899 | 39.839 | 31.208 | 29.079 | 10.760 | 2.130 |
| W3 | 57.602 | 37.966 | 28.716 | 26.486 | 11.480 | 2.230 |
| W3 twin | 56.786 | 37.643 | 28.563 | 26.832 | 10.810 | 1.731 |
| G2 | 54.395 | 36.730 | 28.649 | 26.259 | 10.471 | 2.390 |
| M4 | 56.541 | 39.326 | 30.573 | 28.788 | 10.538 | 1.785 |

STATUS: DONE

## Changes

| 文件 | 内容 |
|---|---|
| [m4-flow.csv](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/docs/report4/ode-insight/m4-flow.csv) | 新增 1,203 行算子、隐藏流和往返测量 |
| [generative-fid.csv](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/docs/report4/ode-insight/generative-fid.csv) | 新增 24 项 FID10k 和 D(N) |
| [generative-trajectory.csv](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/docs/report4/ode-insight/generative-trajectory.csv) | 新增 3,072 条逐样本记录和 6 行模型均值，包含直线度、转角和速度 Jacobian 范数估计 |
| [results.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/docs/report4/ode-insight/results.json)、[execution.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/docs/report4/ode-insight/execution.md) | 更新证据清单、测量公式、采样种子、作业编号、GPU 用时和复现记录 |
| [generative.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/studies/ode_insight_20261202/generative.py)、[m4_paths.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/studies/ode_insight_20261202/m4_paths.py)、[part2_measure.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/studies/ode_insight_20261202/part2_measure.py) | 新增模型身份检查、测量实现和探针 |
| [part2_job.sh](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/studies/ode_insight_20261202/part2_job.sh)、[part2_queue.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/studies/ode_insight_20261202/part2_queue.py)、[part2_export.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/studies/ode_insight_20261202/part2_export.py) | 新增预算检查、分批提交和导出 |
| [verify_export.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p2/studies/ode_insight_20261202/verify_export.py) | 扩展了原始记录重算和本地结果校验 |

## Checks

| 命令 | 退出码 | 关键结果 |
|---|---:|---|
| `python3 -B studies/ode_insight_20261202/part2_queue.py plan` | 0 | 初始预计 3.600 GPU 小时 |
| `python3 -B studies/ode_insight_20261202/part2_queue.py checks` | 0 | 六个模型的观测前向均已逐元素复现原模型，提交首批测量 |
| `python3 -B studies/ode_insight_20261202/part2_queue.py rest` | 0 | 两项 50 步复核通过，放行其余 22 项 FID |
| `python -B studies/ode_insight_20261202/part2_export.py` | 0 | 三张表分别为 1,203、24、3,078 行 |
| `python -B studies/ode_insight_20261202/verify_export.py --part2-raw .. --part2-tables ../curated` | 0 | `PASS recomputation from raw token, round-trip, trajectory and FID records` |
| `python3 -B studies/ode_insight_20261202/verify_export.py` | 0 | 本地 Part 1、Part 2 检查全部通过 |
| `bash -n studies/ode_insight_20261202/part2_job.sh`、`git diff --check`、`git status --short --untracked-files=all` | 各 0 | 仅上述 12 个范围内文件有改动，均未提交 |

## Questions

无。

## Notes

- **50 步复现。** M4 本轮 H100 与历史 H100 相差 **0.000070 FID**。K1 本轮 H100 与历史 A100-SXM4-80GB 相差 **0.095427 FID**。两项均通过预设的 0.1 容差。
- 首次探针在参数解析时退出。首次 K1 评分完成后，重复字段导致完整精度回执写入失败。两处均已修正，K1 使用同一 EMA 和噪声重新评分。失败日志、作业编号及用时均已保留。
- 本地验证器分别核验原 Part 1 协议和追加 Amendment 2 后的完整协议。重新导出的三张表均与首次导出逐字节一致。