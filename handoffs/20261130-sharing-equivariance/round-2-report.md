STATUS: BLOCKED

**Stage0 的第五个历史参考值已完成。** 在四个归档 Ring8 库上，20k checkpoint 的 pooled SW2 为 **0.086**，C8 投影后为 **0.024**。从保存的样本用 NumPy 独立重算，两项与原评分器的最大差为 `1.388e-17`。

**20 组训练尚未启动。** Amendment 1 的模式标签和噪声均已复现。直接公式与未取整的 Ring8 旋转结果只差 `1.416e-15`，但与实际归档字节最大差 `1.668e-7`，超过指定的 `1e-12`。原因已定位：历史代码先把基点存为 float32，再旋转。按历史基坐标系取整，四个库的最大差全部为 **0**。

## Changes

- 更新 [execution.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/execution.md)，记录逐库误差、Stage0 评分、耗时和复现命令。
- 新增 [results.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/results.json)，包含完整精度的 Stage0 参考值、哈希，以及 W25、W50、G30 各库的模式标签计数和期望值。
- 新增 [check_replicas.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/studies/muon_pd_20261102/sharing_trajectory_20261130/check_replicas.py)、[stage0_reference.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/studies/muon_pd_20261102/sharing_trajectory_20261130/stage0_reference.py)、[collect_reference.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/studies/muon_pd_20261102/sharing_trajectory_20261130/collect_reference.py)。`check_targets.py` 沿用第一轮版本。
- 在授权的 [Stage0 原始输出目录](/Users/mr.z/Projects/ODEFFN/local-archive/workspace/sharing-trajectory-20261130/stage0-reference) 新建八个样本文件 `original-bank{0..3}.npy`、`projected-bank{0..3}.npy`，以及 `progress.jsonl` 和 `reference.json`。

## Checks

以下命令均在指定 worktree 执行。`execution.md` 保留了完整环境变量和调用。

```sh
W=/Users/mr.z/Projects/ODEFFN/local-archive/workspace
P="$W/.venv-test/bin/python"
S=studies/muon_pd_20261102/sharing_trajectory_20261130
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

/usr/bin/time -p "$P" -B "$S/check_targets.py" --workspace "$W"
"$P" -B "$S/check_replicas.py" --workspace "$W"
/usr/bin/nice -n 12 "$P" -Bu "$S/stage0_reference.py" --workspace "$W"
/usr/bin/nice -n 12 "$P" -B "$S/collect_reference.py" --workspace "$W"
git status --short --branch --untracked-files=all && git diff --check
```

| 检查 | 退出码 | 关键输出 |
|---|---:|---|
| Ring8 历史数据 | 0 | 四个压缩文件及 26 个评估数组全部匹配 |
| Amendment 1 直接公式 | 1 | 四库最大误差 `1.668e-7`，要求 `≤1e-12` |
| Stage0 参考评估 | 0 | 8/8 组采样完成，单 CPU 线程，779.736 秒 |
| 独立复算 | 0 | 八个逐库 SW2 和两个 pooled SW2 均通过 |
| Git 检查 | 0 | 工作树仅列出范围内的六个文件 |

## Questions

1. **是否批准对所有 law 使用历史基坐标系的 float32 取整顺序，并保留 `1e-12` 门槛？** 推荐这个选项。它已在 Ring8 四个库上逐点复现归档坐标，也保留了已批准的模式配对。W50 第一库最重和最轻模式分别有 6,186 和 2,006 个标签，期望为 6,144 和 2,048。

## Notes

当前 `results.json` 记录的是冻结参考值。训练轨迹完成 **0/20**。整批耗时和 48 小时回退方案须在目标库通过后实测。