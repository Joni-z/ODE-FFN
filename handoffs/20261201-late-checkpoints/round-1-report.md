STATUS: DONE

Ring8 的 12 个 checkpoint 全部评分完成。三个已发表端点的 pooled SW2 及各自八个分库的 SW2 均精确复现，差值全部为 0。

| 模型 | 训练步数，按顺序 | Pooled SW2，按相同步数 |
|---|---|---|
| 四步中点 | 16k、17k、18k、19k、20k | 0.237、0.101、0.090、0.150、0.071 |
| Free ISRU | 70k、75k、80k、83,609 | 0.142、0.125、0.093、0.091 |
| SwiGLU64 | 60k、65k、69,061 | 0.070、0.112、0.085 |

## Changes

工作树新增五个文件，均未提交。

- [results.csv](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-late-checkpoints/docs/report4/late-checkpoints/results.csv) — 12 行全精度 pooled SW2、八个分库数值及 checkpoint SHA256。
- [results.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-late-checkpoints/docs/report4/late-checkpoints/results.json) — 配置、源文件哈希、端点对照及逐行复核结果。
- [execution.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-late-checkpoints/docs/report4/late-checkpoints/execution.md) — 命令、主机、耗时和中断恢复记录。
- [score.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-late-checkpoints/studies/muon_pd_20261102/late_checkpoints_20261201/score.py) 和 [check.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-late-checkpoints/studies/muon_pd_20261102/late_checkpoints_20261201/check.py) — 原采样器评分、独立 NumPy 复算及结果汇总。

[原始输出目录](/Users/mr.z/Projects/ODEFFN/local-archive/workspace/late-checkpoints-20261201/) 保存了每个 checkpoint 的 `generated.npy` 和 `score.json`，共 24 个文件，以及首次评分脚本的哈希快照。

## Checks

以下命令均在指定工作树执行。

```sh
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
S=studies/muon_pd_20261102/late_checkpoints_20261201

"$P" -B -u "$S/score.py" endpoints         # exit 0，三个端点的 pooled 差值均为 0
"$P" -B -u "$S/score.py" late              # exit 1，完成三个后，复用进程重复设置线程数
"$P" -B -u "$S/score.py" late --remaining  # exit 0，补齐其余六个
/usr/bin/time -p "$P" -B "$S/check.py" --write  # exit 0，11.58 秒
/usr/bin/time -p "$P" -B "$S/check.py"          # exit 0，11.39 秒
git status --short --untracked-files=all       # exit 0，仅列出上述五个文件
```

两次独立检查均输出 `PASS: 12 rows, three endpoints, CSV and JSON verified`。从保存的样本复算，12 个 pooled SW2 的最大绝对误差为 **4.16×10⁻¹⁷**，96 个分库 SW2 为 **1.11×10⁻¹⁶**，均低于 `1e−12`。

## Questions

无。

## Notes

中点 20k 使用协议指定的重训 checkpoint。它与原始 checkpoint 各自匹配对应的文件哈希，两者的 28 个模型张量和 1 个运行时缓冲区逐字节相同。线程设置修复后仅补算六个空目录对应的 checkpoint，已有评分完整保留。协议的判断留给 PI。