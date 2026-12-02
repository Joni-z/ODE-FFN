STATUS: DONE

Part A、B、C 已全部完成。在同一个 epoch-160 K1 checkpoint 上，把每个隐藏流从一步 Euler 改为八步，**FID10k 从 29.174 升至 358.237，差值为 +329.063**。两次评估的权重、随机数初态、Heun50 采样器、CUDA/BF16 精度和参考集均已核对一致。

| 模型 | 一步 Euler 对存储模型的最大绝对误差 | 八步 Euler 对最终速度的相对改变量 | 一步 FID10k | 八步 FID10k |
|---|---:|---:|---:|---:|
| K1，稠密算子 | 0 | 37.478% | 29.174 | 358.237 |
| W3，对角算子 | 0 | 0.699% | — | — |

逐元素检查覆盖 2,048 张固定图像、5 个时间点、12 个 FFN 输出和最终速度。协议只要求对 K1 测 FID。[完整求解器结果](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/consistency.csv)

## Changes

本任务共 22 个未提交文件。

| 目录 | 文件 |
|---|---|
| [测量与执行记录](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/execution.md) | `operators.csv`、`flow.csv`、`consistency.csv`、`results.json`、`execution.md` |
| [图表](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/figures) | `operators.png`、`flow.png`、`consistency.png` |
| [分析代码](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/studies/ode_insight_20261202) | `bank.py`、`check.py`、`collect.py`、`common.py`、`consistency.py`、`fid.py`、`figures.py`、`flow.py`、`job.sh`、`operators.py`、`probe.py`、`submit.py`、`verify_export.py`、`watch.py` |

## Checks

| 命令 | 退出码 | 关键输出 |
|---|---:|---|
| `PYTHONPATH=. /Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python -B studies/ode_insight_20261202/check.py` | 0 | 算子统计、BF16/FP32 中位数、逐 token 比值、Euler 和 RK4 独立数值检查通过 |
| `PYTHONPATH=. python -B studies/ode_insight_20261202/collect.py`（Torch） | 0 | `PASS 1356 A rows, 2161 B rows including N/A, 782 C rows` |
| `python3 -B studies/ode_insight_20261202/verify_export.py` | 0 | 61 组权重身份、源码和表格 SHA256、两个模型的一步等价性、两项 FID 的随机数初态全部通过 |
| `python3 -B studies/ode_insight_20261202/figures.py` | 0 | 生成三张描述性图，PNG 均可读取 |
| `git status --short --untracked-files=all` | 0 | 22 个文件全部位于授权目录 |

## Questions

无。

## Notes

- Part B 完成 15 组模型与 epoch 组合，共 2,160 行实测。W2 与其 twin 均测了 epoch 120。W2 twin 的 epoch 160 单列为 `N/A — run ended at epoch 120`。[激活测量](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/flow.csv)
- B、C 和两项 FID10k 均使用未编译路径，以存储模型的逐元素输出为基准。FID10k 只用于本研究内的配对比较；已发表的 FID50k 使用编译路径和不同样本数。
- 本轮 27 个作业均以 `0:0` 完成，合计 **1.018 GPU 小时**。一步和八步 FID 的作业号分别为 `25381165`、`25381293`。两轮全部 43 个作业的编号、节点和用时已逐项记录。[执行记录](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/report4/ode-insight/execution.md)