STATUS: DONE

三种情况均按预期通过验收。完整工作树退出 **0**；删除提纲后仍退出 **0**，并记录缺失路径；移走等算力实验的原始证据后退出 **1**，明确指出缺少哪个文件。两个测试文件均已恢复，最终验证记录为 `PASS`。

## Changes

- [verify_report.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-verify-robust/reports/report4/verify_report.py) — 临时构建跳过已删除的无关文件，保留符号链接。通过 `evidence.json` 和 `claims.json` 的嵌套来源识别必需证据，并打印、记录 `missing_tracked`。
- [verification.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-verify-robust/reports/report4/verification.json) — 已用恢复后的工作树重新生成，`checks.temporary_build.missing_tracked` 为 `[]`。

## Checks

**1. 完整工作树。** `python3 reports/report4/verify_report.py`，退出 **0**。

```text
missing_tracked []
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

**2. 删除提纲。** 执行以下命令，验证器退出 **0**。`trap` 随后恢复提纲。

```sh
rm reports/report4/outline.md
trap 'git checkout -- reports/report4/outline.md' EXIT
python3 reports/report4/verify_report.py
python3 -c 'import json; print(json.load(open("reports/report4/verification.json"))["checks"]["temporary_build"]["missing_tracked"])'
```

验证器首行及 JSON 回读结果如下；从 `MAIN PASS` 到 `RESULT PASS` 的输出与检查 1 相同。

```text
missing_tracked ["reports/report4/outline.md"]
['reports/report4/outline.md']
```

**3. 移走必需证据。** 执行以下命令，验证器退出 **1**。`trap` 随后恢复原件。

```sh
mv docs/report4/equal-compute/results.json docs/report4/equal-compute/results.json.verify-robust-tmp
trap 'mv docs/report4/equal-compute/results.json.verify-robust-tmp docs/report4/equal-compute/results.json' EXIT
python3 reports/report4/verify_report.py
```

```text
missing_tracked ["docs/report4/equal-compute/results.json"]
temporary_build FAIL Missing required report input(s): docs/report4/equal-compute/results.json
RESULT FAIL
```

**4. 最终工作树。** 恢复后再次运行验证器，退出 **0**。`git status --short` 退出 **0**，输出如下。

```text
 M reports/report4/verification.json
 M reports/report4/verify_report.py
```

## Questions

无。

## Notes

最终记录与 `HEAD` 逐项比较，原有检查结果和计数全部一致。改动留在指定 worktree，未提交。