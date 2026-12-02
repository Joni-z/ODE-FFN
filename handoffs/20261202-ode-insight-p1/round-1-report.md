STATUS: BLOCKED

W2 twin 的最后一个 checkpoint 是 epoch 120。Part B 要求七个模型都测 epoch 100 和 160，因此缺一组：**W2 twin × epoch 160**。其余六个模型的 160 权重均已在 Torch 找到。

## Changes

无文件变更。未提交 Slurm 作业，GPU 用时为 0。

## Checks

```sh
ssh -o BatchMode=yes torch 'cd /scratch/zz5070/ODE_FFN/runs/celeba/20261201-lowrank-linear-w2048-r192-s0 && ls checkpoint-????.pth && cat progress.json && test -f checkpoint-0160.pth'
```

退出码 `1`，来自最后的文件检查。目录中有 20、40、60、80、100、120 六个编号 checkpoint。`progress.json` 记录 `status=complete`、`completed_epochs=120`、`target_epochs=120`、`job_id=25264049`。历史记录也确认 epoch 140 和 160 的训练作业在排队时已取消。[W2 twin 执行记录](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-ode-insight-p1/docs/celeba128-twin2-20261201/README.md:91)

`git status --short` 退出码 `0`，输出为空。

## Questions

1. 是否批准将 **W2 twin 的 Part B 仅测 epoch 100**，在结果表中把 epoch 160 标为 `N/A — run ended at epoch 120`？这样 Part B 共测 13 个模型与 epoch 组合，保留同 epoch 比较。

## Notes

这项缺失只影响 Part B。Part A 可以覆盖七个模型实际保存的全部 54 个训练里程碑，另加初始权重。Part C 所需的 K1 和 W3 epoch-160 文件都在。本轮只核对了文件清单，尚未校验权重哈希或运行测量。