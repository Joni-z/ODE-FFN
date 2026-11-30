STATUS: DONE

[Report 4 PDF](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-twin/reports/report4/report4.pdf) 已纳入 twin 的 epoch-100 筛查结果。报告共 **6 页**，新假设在第 3 页，支持材料从第 4 页开始。验证器输出 **`RESULT PASS`**：171 个正文数字全部匹配，188 个表格单元全部通过复算。

## Changes

所有改动均位于 `reports/report4/`，未提交。

| 文件 | 改动 |
|---|---|
| `report4.tex`、`report4.pdf` | 将原公式 (2) 移至第 4 节末尾，加入筛查结果，替换第 5 节假设。相对 PI 初稿，唯一文字修订是已批准的 `2.5` → `3.5 GPU-hours`。段间距从 5 pt 调至 4 pt，图 3 的图注加入 twin 面板。 |
| `make_artifacts.py`、`data/celeba-tables.tex`、`figures/celeba-fid.pdf`、`figures/celeba-fid.png` | 表 3 按模型排列，twin 行列出 epoch 20–100 的五个 FID，120–160 留空。图 3 用独立面板展示 twin 与 W3 的五个实测点。 |
| `verify_report.py`、`data/claims.json`、`data/evidence.json`、`verification.json` | 加入筛查规则、FID、checkpoint 和续跑预算的证据绑定及复算。 |
| `data/twin-checkpoint.json`（新增） | 保存 Torch 只读核查记录：epoch-120 checkpoint 为 2,608,049,794 字节，对应训练作业 `25217269`，状态 `COMPLETED 0:0`。 |
| `README.md` | 更新筛查结果、下一步、验证计数，并纠正旧 README 对 Ring8 检查点的描述。 |

## Checks

`bash reports/report4/build.sh` 退出 `0`，生成 `report4.pdf`。`python3 reports/report4/verify_report.py` 退出 `0`，完整摘要如下。

```text
missing_tracked []
MAIN PASS checked=171 matched=171 derived=92 readme_only=0 estimates=1 mismatched=0
ESTIMATE M164 3.5 (3.5031372965948604) docs/celeba128-twin-20261201/timing.json
table_cells PASS
  {'sharing-table.tex': 40, 'compute-table.tex': 25, 'celeba-tables.tex': 123} [] caption errors []
evidence_manifest PASS
operator_snapshots PASS
  initialization W1, W2, W3 | milestone checkpoints R1=8, W1=8, W2=8, W3=8
temporary_build PASS
  tables 3 / 3 byte-identical; warnings []
  PDF pages 6 embedded fonts 17 identical figure pixels True
RESULT PASS
```

`git diff --check` 退出 `0`。`git status --short --untracked-files=all` 退出 `0`，只列出上述报告文件。另已逐字节核对，原公式 `eq:twin` 和 Limitations 段落均与 `HEAD` 一致。

以下取自 `pdftotext -layout -f 3 -l 3 reports/report4/report4.pdf -`，退出 `0`。仅合并 PDF 换行，并将公式下标恢复为可读形式。

**Section 4 末段**

> W3’s operator couples no hidden units, so its ISRU response can be removed as R1 removed K1’s. Each flow becomes (1 + pᵢ) ⊙ y, and both scalings fold into the projections:
>
> FFNₜwᵢₙ(x) = Wₒᵤₜ diag(1 + p₂) SiLU(diag(1 + p₁) Wᵢₙ x).　(2)
>
> This is an ungated SiLU MLP of width 3071 with W3’s parameter count and initial weights. We ran it as a screen fixed in advance: stop at epoch 100 if it lies within 1.0 FID of W3 at epochs 80 and 100. It did, at +0.026 and −0.755, and the remaining stages were cancelled. At width 3071, as at 1200, the ISRU response contributes nothing measurable, and the best ODE block on CelebA behaves as an ungated MLP of its width. At epoch 100 the twin is also level with SwiGLU (35.783 against 35.918). W3 was within the margin of SwiGLU at that epoch too (+0.620) and fell behind only later, so whether SwiGLU’s gate explains the remaining gap is still open.

**Section 5　Hypothesis for the next two weeks**

> **Hypothesis.** At matched parameters, the gap that remains between the best ODE block and SwiGLU at epoch 160 belongs to SwiGLU’s multiplicative gate. The twin is the direct test: it has neither a gate nor an ODE response, and it has W3’s width and parameter count. Its epoch-120 checkpoint is saved, so continuing it to epoch 160 costs about 3.5 GPU-hours with the unchanged recipe and seed 0. With the same rule, the prediction is that the twin minus SwiGLU is a positive difference at epochs 120–160. If it is negligible instead, the gate is not the cause, an ungated MLP matches SwiGLU at matched parameters, and W3’s remaining deficit is a cost of its ISRU response.
>
> At image scale the ODE response has now been removed at both widths without measurable loss. The remaining positive evidence for the ODE structure is the shared state flow’s Ring8 lead at matched compute (Section 3), and Section 2 shows that this lead is not explained by an equivariance bias. We will also extract the operators that W1–W3 saved at initialization and that all four runs saved at the eight milestones, to record how P evolves during training.

## Questions

无。

## Notes

`3.5 GPU-hours` 是 **L40S 续跑估算**。其依据是两段训练和三次 FID，因为 epoch-120 checkpoint 已保存，该轮 FID 尚未计算。公式、原始秒数和 GPU 型号均记录在 [claims.json 的 M164](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-twin/reports/report4/data/claims.json)。