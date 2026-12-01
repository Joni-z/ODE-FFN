STATUS: DONE

[Report 4 PDF](/Users/mr.z/Projects/ODEFFN-worktrees/20261202-report4-gate/reports/report4/report4.pdf) 已加入 gate-ODE 结果。G2 在 epoch 100 比原生 SwiGLU 低 0.954 FID，但在 120、140、160 的差值分别为 −0.078、+0.841、+0.649，均在预设的 1.0 FID 范围内。Gexp 在 epoch 100 高出 0.783，按规则停止。报告共六页，假设在第 3 页，支持材料从第 4 页开始。

## Changes

三个指定段落保留了 Claude 的原文。表 6 和图 3 加入 G2 的八个评估点和 Gexp 的五个评估点。两个图表的说明均注明，G2 距继续阈值差 0.046；继续至 epoch 160 的决定已在看到后续 FID 前记入计划。

为保留三页正文，第 3 节的补充对照缩为一句，数值移至第 5 页表 5。下表依次列出 Ring8、Product16 的 pooled SW2。

| 移入表 5 的对照 | Ring8 | Product16 |
|---|---:|---:|
| 八步 tied Euler | 0.077 | 0.055 |
| 四步 midpoint | 0.071 | 0.052 |
| 两步 midpoint | 0.138 | 0.042 |
| Midpoint 加 bounded readout | 0.065 | 0.027 |
| SwiGLU 使用同一 readout | 0.054 | 0.021 |

其中两步 midpoint 的 Ring8 值从原始记录补入，使两列完整。排版调整包括合并署名与日期行、收紧正文节标题上下间距和 CelebA 表格行距，并将图源链接移入图注。字号和页边距保持原值。

共修改 12 个已有文件，均在 `reports/report4/` 下：

| 用途 | 文件 |
|---|---|
| 报告与说明 | `report4.tex`、`report4.pdf`、`README.md` |
| 图表生成与验证 | `make_artifacts.py`、`verify_report.py`、`verification.json` |
| 表格与证据绑定 | `data/celeba-tables.tex`、`data/compute-table.tex`、`data/claims.json`、`data/evidence.json` |
| CelebA 图 | `figures/celeba-fid.pdf`、`figures/celeba-fid.png` |

## Checks

`bash reports/report4/build.sh` 退出码 0。`python3 reports/report4/verify_report.py` 退出码 0。验证器完整输出：

```text
missing_tracked []
MAIN PASS checked=222 matched=222 derived=136 readme_only=0 estimates=0 mismatched=0
table_cells PASS
  {'sharing-table.tex': 75, 'compute-table.tex': 85, 'celeba-tables.tex': 150} [] caption errors []
evidence_manifest PASS
operator_snapshots PASS
  initialization W1, W2, W3 | milestone checkpoints R1=8, W1=8, W2=8, W3=8
temporary_build PASS
  tables 3 / 3 byte-identical; warnings []
  PDF pages 6 embedded fonts 17 identical figure pixels True
RESULT PASS
```

`git diff --check && git status --short` 退出码 0。改动范围与上列 12 个文件一致。

`pdftotext -layout -f 1 -l 3 reports/report4/report4.pdf -` 退出码 0。以下合并换行；纯文本把公式中的上标 `²` 提取为 `2`，PDF 中显示为上标。

**Section 1**

> Integrating SwiGLU’s gate as an ODE does not help either.

**Section 4**

> Because the remaining gap belongs to the gate, we also treated the gate as an ODE. SwiGLU’s g ⊙ v, with g = SiLU(W1 x) and v = W2 x, is one Euler step of z ′ = (g − 1) ⊙ z from z(0) = v. With native SwiGLU’s parameters and initialization, two Euler steps, ((g + 1)/2)2 ⊙ v, led native SwiGLU at epoch 100 (−0.954) but were negligible at epochs 120, 140 and 160 (−0.078, +0.841, +0.649). The exact solution, exp(g − 1) ⊙ v, was worse at its epoch-100 screen (+0.783).

**Section 5**

> Nor does integrating SwiGLU’s gate as an ODE.

## Questions

无。

## Notes

验证器从两份 gate 收据核对了启动提交 `8937d3a`、评估作业及 epoch，并用同 epoch 的原生 SwiGLU FID 独立复算差值。全部改动留在指定 worktree，待 Claude 审阅。