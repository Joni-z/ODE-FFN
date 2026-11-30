STATUS: DONE

20 组 seed 0 训练全部达到 20,000 步。400 个检查点都有场误差和五个时间段的测量。每 2,000 步都完成了原始场和 C8 投影场的 SW2，各 200 组。**缺项为 0。**

## Changes

本轮改动 3 个文件，均留在指定 worktree，未提交。

- 新增 [verify_collection.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/studies/muon_pd_20261102/sharing_trajectory_20261130/verify_collection.py)，从原始回执独立重建 CSV 的 99 列，包括每个 bank 相对 Shared 的差值。
- 更新 [results.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/results.json)，加入验收结果、逐模型归档对照和 16 个 NumPy 复算值。
- 更新 [execution.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/execution.md)，记录命令、耗时、float32 舍入顺序、第三轮中断和各项数值误差。

[results.csv](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/results.csv) 的 400 行均与原始回执一致。三张图在临时目录重新绘制后，与交付文件逐字节相同。[场不对称性轨迹](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/figures/asymmetry.png)、[Ring8 原始与投影 SW2](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/figures/ring8-sw2.png)、[20k 各模型相对 Shared 的差值](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-sharing-equivariance/docs/report4/sharing-equivariance/figures/endpoint-advantage.png)。

## Checks

| # | 验收项 | 实测结果 |
|---|---|---|
| 1 | 数据与 oracle | Ring8 的 4 个压缩 split 和 26 个评估数组全部复现归档 SHA256。四个目标 bank 的最大坐标差均为 **0**。四种分布的独立 oracle 与 `GaussianMixture.velocity` 最大差为 **8.438e−15**。Ring8 的 C8 等变误差为 **1.288e−14**，低于 1e−9。 |
| 2 | 场误差分解 | 400 个整组和 2,000 个时间段全部通过。最大相对残差分别为 **3.474e−16** 和 **4.637e−16**，均低于 1e−10。 |
| 3 | Ring8 的 20k 终点 | 五个模型的参数、优化器和随机状态均与归档逐位相同，每个模型的最大参数差都是 **0**。原始及投影 pooled SW2 与各自参考值最大相差 **1.110e−16**。Stage0 使用单独评分的冻结权重作为参考。 |
| 4 | 独立 NumPy 复算 | 从保存的样本复算五个 Ring8 终点，以及 W25、W50、G30 各自的 Shared 10k 检查点。每个检查点均核对原始与投影两种结果。16 个 pooled SW2 的最大差为 **1.110e−16**，低于 1e−12。 |

以下四条验收命令退出码均为 `0`。

```sh
W=/Users/mr.z/Projects/ODEFFN/local-archive/workspace
P="$W/.venv-test/bin/python"
S=studies/muon_pd_20261102/sharing_trajectory_20261130
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

"$P" -B "$S/check_targets.py" --workspace "$W"
"$P" -B "$S/check_replicas.py" --workspace "$W"
/usr/bin/nice -n 8 "$P" -Bu "$S/verify_collection.py" --record
/usr/bin/nice -n 8 "$P" -Bu "$S/verify_collection.py"
```

最终只读复核输出为 `PASS 20 runs; 400 rows; 1,600 scored bank files; 3 figures redrawn identically; gaps: 0`。`git status --short --untracked-files=all` 退出码为 `0`，整个任务的 17 个待审文件均在指定范围内。

## Questions

无。

## Notes

Mac mini 队列有 418 条启动记录和 418 条成功退出记录。另一个训练和一个评估已在排队前的计时测试中完成，合计正好是 20 次训练和 400 次评估。队列于 11 月 30 日 17:50（上海时间）完成收集，耗时 15 小时 47 分钟。第四轮全部使用已保存产物完成。