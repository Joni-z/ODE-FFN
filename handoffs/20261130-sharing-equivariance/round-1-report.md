STATUS: BLOCKED

Ring8 的数据可以逐字节复现。阻塞点是 **SW2 用什么目标分布打分**。旧评估器把每个目标样本旋转八次。把 W50 代进去后，四个评估库的八个模式都恰好各有 4,096 个点，而 W50 要求最重和最轻的模式为 **3:1**。这样打分会奖励模型生成均匀分布，恰好掩盖教授要测的现象。按 brief 的停止条件，20 组训练均未启动。

## Changes

新增两个文件：

- [check_targets.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/studies/muon_pd_20261102/sharing_trajectory_20261130/check_targets.py) 可在内存中重建 Ring8 数组，并复现三个破缺分布的目标库问题。
- [execution.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/execution.md) 记录了命令、哈希核查、各分布的实测偏差和待决定事项。

## Checks

在指定 worktree 执行，退出码 `0`，耗时 `1.08 s`：

```sh
/usr/bin/time -p env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python -B studies/muon_pd_20261102/sharing_trajectory_20261130/check_targets.py --workspace /Users/mr.z/Projects/ODEFFN/local-archive/workspace
```

- Ring8 的 `train`、`validation`、`test`、`probe` 四个压缩文件 SHA256 全部匹配。历史评估库的 **26/26** 个数组逐字节匹配，oracle 的最大 C8 误差为 `1.288e-14`。
- W25、W50、G30 的真实横向均值分别为 `0.375`、`0.750`、`−0.445`。沿用旧流程后，三个分布的目标库均值绝对值都小于 `1e-15`。
- `git diff --check` 退出 `0`。`git status --short --branch --untracked-files=all` 退出 `0`，仅列出上述两个新增文件。

## Questions

1. **是否批准只调整 SW2 目标样本的构造？** 建议保留历史 Ring8 目标库和所有源样本。对 W25、W50、G30，在共同的随机数上做八份配对变换，再按各自的权重和中心生成目标点。这样保留跨分布配对，也保留 W50 的 3:1 质量差异。具体公式已写入执行记录。
2. **是否批准用归档的 Stage0 权重补算第五个历史参考值？** `comparison.json` 只有 Shared、Stage、FreeISRU、SwiGLU 四组 Ring8 结果。已找到 Stage0 的 20k checkpoint，可以用同样四个评估库补算，再与重训端点核对。

## Notes

本轮完成的是数据和评估核查。20 组训练、400 次场误差评估、200 次原始场 SW2 评估均待执行。尚无耗时估算，也没有模型结果可用于判断算子共享是否改善等变性。