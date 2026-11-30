STATUS: BLOCKED

**表格、图和 PDF 均通过验证。** 正文核对了 154 处数字，148 处与证据一致。最重要的一处修正是 Ring8 的结论：Shared 在 **6k** 就已领先全部四个对照，而且对每个对照都是四个 bank 全胜。“只在最后两个检查点出现”适用于注册的 **10k–20k** 窗口，不能用于整条训练轨迹。

## Changes

新增三个文件，均留在指定 worktree，未提交。

| 文件 | 内容 |
|---|---|
| [verify_report.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-verify/reports/report4/verify_report.py) | 独立核对正文、表格、原始证据、临时构建和 PDF |
| [claims.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-verify/reports/report4/data/claims.json) | 每处数字对应的原句、源文件、键、原值、计算式和舍入结果 |
| [verification.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-verify/reports/report4/verification.json) | 本次验收记录，包含全部差异和构建检查 |

## Checks

`python3 reports/report4/verify_report.py` 退出码 **1**。完整输出如下。

```text
MAIN FAIL checked=154 matched=148 derived=83 readme_only=3 estimates=1 mismatched=6
MISMATCH M001 two | 3 @ docs/report4/sharing-equivariance/results.csv#/21/original_bank0_sw2
MISMATCH M007 20,000 | 83609 @ docs/report4/equal-compute/results.json#/rows/0/steps; 69061 @ docs/report4/equal-compute/results.json#/rows/1/steps; 81945 @ docs/report4/equal-compute/results.json#/rows/4/steps; 44089 @ docs/report4/equal-compute/results.json#/rows/5/steps; 35049 @ docs/report4/reduced-state/results.json#/rows/4/matched_steps
MISMATCH M009 eight | 4 @ docs/report4/sharing-equivariance/results.json#/checkpoint_evaluations/1/sampling/original/banks/0/bank
MISMATCH M010 4,096 | 32768 @ docs/report4/sharing-equivariance/results.json#/checkpoint_evaluations/1/sampling/original/banks/0/nearest_counts
MISMATCH M104 one | 0 @ ffn.py:line 156
MISMATCH M111 Three | 0 @ docs/celeba128-ablation-20261130/cpu.json#/models/isru_d/total
README_ONLY M146 One (1) task_plan.md
README_ONLY M147 both (2) reports/report4/README.md
README_ONLY M149 both (2) reports/report4/README.md
ESTIMATE M152 6.5 (6.460833333333333) docs/celeba128-width-20261130/results.json
table_cells PASS
  {'sharing-table.tex': 40, 'compute-table.tex': 25, 'celeba-tables.tex': 98} [] caption errors []
evidence_manifest PASS
R1_initialization_record FAIL
  R1 initialization snapshot claim; archived milestones [20, 40, 60, 80, 100, 120, 140, 160]
temporary_build PASS
  tables 3 / 3 byte-identical; warnings []
  PDF pages 6 embedded fonts 17 identical figure pixels True
RESULT FAIL
```

四张表的 **163 个单元格**和表题数字均通过。临时构建逐字节复现了三个表格文件。CelebA 图以 `pdftoppm` 在 144 dpi 渲染后逐像素一致，两张 sharing 图的 SHA256 与原图一致。PDF 作者为 Zhizhe Zhang，假设位于第 3 页，支持材料从第 4 页开始。17 个字体全部嵌入，构建日志没有排版或引用警告。

`git status --short --branch --untracked-files=all` 退出码 **0**。

```text
## codex/20261201-report4-verify
?? reports/report4/data/claims.json
?? reports/report4/verification.json
?? reports/report4/verify_report.py
```

## Questions

1. Claude 是否按下表修订正文？前四行覆盖全部六处数字差异，最后一行是单独发现的存档问题。

| 位置 | 草稿表述 | 原始记录支持的表述 |
|---|---|---|
| M001，Ring8 | 优势只在最后两个检查点出现 | 按“全部对照、全部 bank 同向”的标准，全程在 **6k、18k、20k** 出现。若只谈注册的 10k–20k 窗口，可保留“最后两个”。 |
| M007、M009、M010，合成实验设置 | 统一训练 20,000 步，使用 8 个 bank，每个生成 4,096 个样本 | 20k 是四步中点参考预算。等算力普通对照实际训练 **44,089–83,609** 步，Product16 两步中点训练 **35,049** 步。等算力评估用 **8 × 4,096** 个样本；sharing 评估用 **4** 个 bank，每个由 **4,096 × 8** 个旋转端点组成。 |
| M104，R1/R4 | 两个对照各移除一个组件 | R1 移除 ISRU 响应。R4 保留完整 SwiGLU，仅将内部宽度降至 1200。 |
| M111，参数量 | 三个限制算子都保持 K1 的参数量 | 三者遵守近似相同的参数预算。K1 为 **130,402,560**，W1/W2 各 **130,347,264**，W3 为 **130,402,536**。 |
| 下一阶段的算子分析 | R1 和 W1–W3 都保存了初始化算子 | R1 只在 epoch **20–160** 的八个里程碑保存权重。历史代码和收据支持从已验证的初始化重建 R1 起点，不能把它写成已保存的快照。 |

## Notes

- `readme_only` 共三处，都是对下一次实验的描述：计划做 **一个** twin run（M146），它承担 **两个**比较（M147），假设要求 **两项**预测同时成立（M149）。
- 唯一的 `estimate` 是 twin 的 **6.5 GPU-h**。依据是已完成的 W3 各项作业合计 **6.461 GPU-h**。文中的跨卡差异 **约 0.05 FID** 则可由同一 K1 checkpoint 的两份 E0 收据直接算出，原值为 **0.048563**。
- CelebA 表中 K1 在 epoch 60、80 的 `--` 与指定的 matched CSV 一致。更早的训练收据另有 **80.734** 和 **50.105** 两个分数；若保留横线，表注可注明它表示该比较表未收录。