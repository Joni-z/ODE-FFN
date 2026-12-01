STATUS: DONE

[Report 4 PDF](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-twin2/reports/report4/report4.pdf) 已加入 W2 的 twin 实验。移除 ISRU 后，T2 相对 W2 的 FID 差值在 epoch 80 为 **−0.092**，在 epoch 100 为 **−0.346**，两次均满足预先登记的停止条件。报告共六页，研究假设在第 3 页，支持材料从第 4 页开始。验证结果为 **`RESULT PASS`**。

## Changes

改动均位于 `reports/report4/`，共 11 个 Git 文件。

| 文件 | 改动 |
|---|---|
| `report4.tex`、`report4.pdf` | 按给定措辞更新第 1、4、5 节；更新图 3 图注，分别说明两个 twin 的停止与续跑情况。正文无需删减。 |
| `make_artifacts.py`、`data/celeba-tables.tex`、`figures/celeba-fid.pdf`、`figures/celeba-fid.png` | 从原始收据生成 T2 在 epoch 20–100 的五个 FID。曲线止于 100，表中 120–160 三格标为 `–`。 |
| `verify_report.py`、`data/claims.json`、`data/evidence.json`、`verification.json` | 独立复算 T2 − W2，核对停止规则、正文上界、表格单元和来源提交 `2911e0d`。 |
| `README.md` | 用一句已完成的实验结果替换原来的下一步计划，并同步验证计数。 |

## Checks

- `bash reports/report4/build.sh` — 退出码 `0`，生成六页 PDF 和本地构建日志 `reports/report4/report4.log`。
- `python3 reports/report4/verify_report.py` — 退出码 `0`。完整输出如下。
- `pdftotext -f 1 -l 3 -layout reports/report4/report4.pdf -` — 退出码 `0`。三处修改的渲染文本见下，已合并行内换行。
- `git diff --check` — 退出码 `0`，无输出。
- `git status --short --untracked-files=all` — 退出码 `0`，仅列出上述 11 个文件。

```text
missing_tracked []
MAIN PASS checked=206 matched=206 derived=119 readme_only=0 estimates=0 mismatched=0
table_cells PASS
  {'sharing-table.tex': 40, 'compute-table.tex': 67, 'celeba-tables.tex': 132} [] caption errors []
evidence_manifest PASS
operator_snapshots PASS
  initialization W1, W2, W3 | milestone checkpoints R1=8, W1=8, W2=8, W3=8
temporary_build PASS
  tables 3 / 3 byte-identical; warnings []
  PDF pages 6 embedded fonts 17 identical figure pixels True
RESULT PASS
```

**第 1 节**

> Removing the ODE’s nonlinear response changes nothing measurable at width 1200, 2048 or 3071.

**第 4 节**

> The same screen applied to W2, whose rank-192 operator couples hidden units at SwiGLU’s width, also stopped at epoch 100: its response-removed twin, an ungated MLP of width 2048, lay within 1.0 FID of W2 at epochs 80 and 100 (−0.092, −0.346).

**第 5 节**

> At epoch 160, K1 and SwiGLU narrowed to K1’s width differ by 0.213 FID, and W3 and its response-removed twin by 0.179; removing the response changed FID by less than 0.8 at every judged epoch at width 1200, and by less than 0.4 at epochs 80 and 100 at width 2048 with a coupling operator. On Ring8 the shared state flow’s one lead does not survive the choice of checkpoint. The hypothesis would be refuted by an ODE block that beats the ordinary FFN of its own width by the 1.0 margin at epochs 120–160; none of the blocks tested here does.

## Questions

无。

## Notes

T2 的直接证据截至 epoch 100。验证器用实际完成的同宽对照检查第 5 节关于 epoch 120–160 的陈述。算子提取计划和 Limitations 段落已与任务起始版本逐字节核对。所有改动留在指定工作树，等待 Claude 审阅。