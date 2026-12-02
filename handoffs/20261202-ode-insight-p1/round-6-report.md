四步中点训练的 CelebA 模型在 epoch 160 完成了全部测量。**四步推理逐元素复现了保存模型的 12 个 FFN 输出和最终速度，最大绝对误差为 0。** 从四步改为十六步，合并全部输入后的速度相对变化为 **0.781%**，FID10k 从 **28.788** 变为 **28.233**，差值为 **−0.555**。

| 隐层求解器 | 步数 | 相对四步的速度变化 | FID10k |
|---|---:|---:|---:|
| 中点 | 2 | 3.588% | 34.836 |
| 中点 | 4 | 0.000% | 28.788 |
| 中点 | 8 | 0.628% | 28.333 |
| 中点 | 16 | 0.781% | 28.233 |
| RK4 | 8 | 0.832% | — |

速度比较在同一个 FP32 作业中完成，覆盖 Part B 的 2,048 张固定图像和五个时间点。四项 FID10k 均使用 H100 80GB HBM3、未编译 BF16、seed 0、相同初始噪声和 Heun50 采样器。

STATUS: DONE

## Changes

| 文件 | 改动 |
|---|---|
| [midpoint-consistency.csv](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/midpoint-consistency.csv) | 新增 360 行 FFN 输出、30 行速度、4 行 FID10k，保留完整精度 |
| [results.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/results.json) | 加入 checkpoint、输入、GPU、作业记录及两项判读所需数值 |
| [execution.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/execution.md) | 记录测量设置、命令、结果及每个作业的 GPU 用时 |
| [midpoint_control.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/studies/ode_insight_20261202/midpoint_control.py) | 新增求解器比较与配对 FID 测量 |
| [midpoint_job.sh](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/studies/ode_insight_20261202/midpoint_job.sh) | 新增单卡测量作业入口 |
| [midpoint_export.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/studies/ode_insight_20261202/midpoint_export.py) | 新增耗时估算、预算检查和结果导出 |
| [verify_export.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/studies/ode_insight_20261202/verify_export.py) | 加入逐元素复现、结果完整性、合并范数和 FID 配对检查 |

## Checks

| 命令 | 退出码 | 关键输出 |
|---|---:|---|
| `python3 -B studies/ode_insight_20261202/midpoint_export.py plan` | 0 | 预计 1.772 GPU-hours，低于 5 GPU-hours 上限 |
| `python3 -B studies/ode_insight_20261202/midpoint_export.py collect` | 0 | `PASS 390 FP32 comparisons, exact midpoint4, four matched BF16 FID10k, six completed allocations` |
| `python3 -B studies/ode_insight_20261202/verify_export.py` | 0 | `PASS midpoint EMA, budget, 390 strict FP32 comparisons, exact midpoint4, four paired FID10k on NVIDIA H100 80GB HBM3` |
| `bash -n studies/ode_insight_20261202/midpoint_job.sh` | 0 | Shell 语法通过 |
| `git diff --check` | 0 | 无输出 |
| `git status --short --untracked-files=all` | 0 | 仅列出上述七个文件，均未提交 |

## Questions

无。

## Notes

六个单卡作业均以 `0:0` 完成，包含探针在内实际使用 **5,755 GPU 秒（1.599 GPU-hours）**。六个作业均核验了 epoch-160 checkpoint 的 SHA256，并使用 EMA 0.9999。既有 Part 1 测量通过回归检查。