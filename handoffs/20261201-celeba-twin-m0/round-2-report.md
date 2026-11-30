STATUS: DONE

Twin 的 CUDA 预检和两项 E0 均通过，可以交给 PI 审阅。三个作业均使用 `torch_pr_637_tandon_advanced`，在 L40S 上以 `COMPLETED 0:0` 结束。第一轮没有遗留项。本轮训练链只做了 dry run。

| 作业 | Slurm ID | 实测结果 | 耗时 |
|---|---:|---|---:|
| Twin 预检 | `25214373` | batch 256，8 次更新，稳态 **0.173 秒/更新**，峰值 **13.016 GiB**，Heun50 **5.715 秒/批** | 7 分 12 秒 |
| Native SwiGLU E0 | `25214374` | FID **24.356**，历史值 24.304，差 **+0.052** | 22 分 58 秒 |
| Dense K1 E0 | `25214378` | FID **27.784**，历史值 27.789，差 **−0.005** | 23 分 14 秒 |

两次重测均在 **±0.300 FID** 容差内。按本次 L40S 实测，epoch 100 筛查含五次 FID 预计 **7.354 GPU-h**；完整 160 个 epoch 含八次 FID 预计 **11.766 GPU-h**，低于 15 GPU-h 上限。

## Changes

本轮在 worktree 中更新了 1 个文件，新增 3 个文件。

- 更新 [README.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin-m0/docs/celeba128-twin-20261201/README.md)，记录准确的提交命令、账户、作业号、实测结果和 epoch 100 筛查规则。
- 新增 [readiness.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin-m0/docs/celeba128-twin-20261201/readiness.json)、[timing.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin-m0/docs/celeba128-twin-20261201/timing.json) 和 [E0.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin-m0/docs/celeba128-twin-20261201/E0.json)。

Torch 源码副本和原始收据保存在 `/scratch/zz5070/ODE_FFN/operations/celeba-twin-20261201/`。

## Checks

| 命令 | 退出码 | 关键输出 |
|---|---:|---|
| `python -B scripts/collect_celeba_ablation.py --study twin preflight` | 0 | `{'diag_linear': 11.766}` |
| `python -B scripts/collect_celeba_ablation.py --study twin e0` | 0 | `{'swiglu': 24.355836860818755, 'isru_d': 27.78413865911091}` |
| `python -B scripts/submit_celeba_ablation.py --study twin --dry-run` | 0 | `8 training allocations, 8 FID50k allocations; dry run` |
| `git diff --check` | 0 | 无输出 |
| `git status --short --untracked-files=all` | 0 | 所有变更均在任务范围内，保留未提交状态。 |

独立核对确认，Torch 副本与 CPU 收据的 **26 个源码哈希全部一致**。两项 E0 的 checkpoint 哈希、seed、EMA、采样器、图像数及参考集均与历史记录一致。

## Questions

无。

## Notes

当前 dry run 会列出直到 epoch 160 的完整依赖链。**epoch 100 的停止判断需要 PI 执行**：取得 epoch 80 和 100 的 FID 后，若两次 `|T − W3|` 都小于 1.0，应取消后续阶段。