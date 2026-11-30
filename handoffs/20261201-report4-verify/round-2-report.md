STATUS: DONE

Report 4 修订稿通过验证。正文 **160 处数字全部匹配**，四张表的 **163 个单元格**及表题均通过。Ring8 全部十个采样检查点中，只有 **6k、18k、20k** 满足 Shared 在每个 bank 都领先全部四个对照。

## Changes

本轮仅更新三个文件，均留在指定 worktree，未提交。

- [verify_report.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-verify/reports/report4/verify_report.py) — 逐点核对 Ring8 比较、两套评估的 bank 数与样本数，以及初始化和里程碑收据。
- [claims.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-verify/reports/report4/data/claims.json) — 将修订后的每处数字映射到原句、原始记录和计算依据。
- [verification.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-verify/reports/report4/verification.json) — 保存验收结果及本次实际检查的草稿文件 SHA256。

## Checks

`python3 reports/report4/verify_report.py` 退出码 **0**。

```text
MAIN PASS checked=160 matched=160 derived=89 readme_only=3 estimates=1 mismatched=0
README_ONLY M150 One (1) task_plan.md
README_ONLY M151 both (2) reports/report4/README.md
README_ONLY M153 both (2) reports/report4/README.md
ESTIMATE M156 6.5 (6.460833333333333) docs/celeba128-width-20261130/results.json
table_cells PASS
  {'sharing-table.tex': 40, 'compute-table.tex': 25, 'celeba-tables.tex': 98} [] caption errors []
evidence_manifest PASS
operator_snapshots PASS
  initialization W1, W2, W3 | milestone checkpoints R1=8, W1=8, W2=8, W3=8
temporary_build PASS
  tables 3 / 3 byte-identical; warnings []
  PDF pages 6 embedded fonts 17 identical figure pixels True
RESULT PASS
```

等算力实验使用 **8 × 4,096** 个生成样本，sharing 实验使用 **4 × 32,768** 个。临时构建逐字节复现三个表格文件，CelebA 图在 144 dpi 下逐像素一致。PDF 共六页，作者为 Zhizhe Zhang，第 3 页包含下一阶段假设，第 4 页从 *The sharing question* 开始。

`git diff --check` 退出码 **0**。`git status --short --branch --untracked-files=all` 退出码 **0**，只列出 Claude 原有的五个修订文件和上述三个验证文件。Claude 的五个文件在本轮前后的 SHA256 一致。

## Questions

无。

## Notes

三处 `readme_only` 均为研究计划表述：M150 指计划运行一个 twin，M151 指它承担两项比较，M153 指两项预测同时成立。唯一估算是 M156 的 **6.5 GPU-h**，依据是 W3 已完成作业合计 **6.461 GPU-h**。

算子存档依据仓库中的路径、文件大小和 SHA256 收据核对。额外的内存测试确认，若增加第四个全胜检查点、移除 W2 初始化收据，或移除 R1 的 epoch-100 收据，验证器都会报错。