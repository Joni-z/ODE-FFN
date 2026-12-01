STATUS: DONE

[Report 4 PDF](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-sharing-late/reports/report4/report4.pdf) 已更新。第 2 节报告了预注册的奇数检查点结果：在 15k、17k、19k 上取中位数，Shared 相对独立阶段在 Ring8 的优势为 **−0.009**；相对 SwiGLU，在四种分布上均保持正优势。第 4 页表 2 列出了全部 16 个差值及两列判定。报告共六页，研究假设在第 3 页。

## Changes

`reports/report4/` 下共修改九个文件：

| 文件 | 改动 |
|---|---|
| `report4.tex`、`report4.pdf` | 第 2 节按原文加入两句话，仅调整断行。上下页边距从 0.75 英寸调到 0.65 英寸，保留三页正文。 |
| `make_artifacts.py`、`data/sharing-table.tex` | 新增表 2。原表 1 的说明仍紧跟表 1，措辞不变。 |
| `verify_report.py`、`data/claims.json` | 绑定新增数字，从 CSV 独立复算中位数差和两列判定，并检查表 2 位于第 4 页。 |
| `data/evidence.json`、`verification.json` | 记录证据文件的哈希和本次验证结果。 |
| `README.md` | 用一句话概括后续实验，并更新核验数量。 |

## Checks

`bash reports/report4/build.sh`，退出码 `0`，生成 `report4.pdf`。

`python3 reports/report4/verify_report.py`，退出码 `0`。完整输出：

```text
missing_tracked []
MAIN PASS checked=214 matched=214 derived=121 readme_only=0 estimates=0 mismatched=0
table_cells PASS
  {'sharing-table.tex': 75, 'compute-table.tex': 67, 'celeba-tables.tex': 132} [] caption errors []
evidence_manifest PASS
operator_snapshots PASS
  initialization W1, W2, W3 | milestone checkpoints R1=8, W1=8, W2=8, W3=8
temporary_build PASS
  tables 3 / 3 byte-identical; warnings []
  PDF pages 6 embedded fonts 17 identical figure pixels True
RESULT PASS
```

`pdftotext -layout -f 2 -l 2 reports/report4/report4.pdf - | sed -n '/Medians over/,/every law\./p'`，退出码 `0`。PDF 中的实际文字：

```text
Medians over the 16k, 18k and 20k checkpoints suggested the predicted shrinkage, so we registered it
and tested it on the never-sampled 15k, 17k and 19k checkpoints. There the shared model has no Ring8
advantage over independent stages (−0.009), and its advantage over SwiGLU persists on every law.
```

`git diff --check`，退出码 `0`，无输出。`git status --short`，退出码 `0`，仅列出上述九个文件。

## Questions

无。

## Notes

验证器还逐项确认，这 60 个奇数检查点在原研究记录中均未计算过原始向量场的 pooled SW2。所有改动留在指定工作树，尚未提交。