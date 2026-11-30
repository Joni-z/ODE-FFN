STATUS: DONE

[Report 4 PDF](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-final-evidence/reports/report4/report4.pdf) 已更新，验证结果为 **`RESULT PASS`**。全文六页，研究假设在第 3 页，支持材料从第 4 页开始。

两项新结果已写入正文。Ring8 的中点模型在等算力端点领先，但按预先登记的规则检查晚期 checkpoint 后，对 SwiGLU64 的结论为 *reverses*，对 Free ISRU 为 *mixed*。CelebA 上，epoch 160 的 twin FID 为 **25.502**，比 W3 高 **0.179**，比原生 SwiGLU 高 **1.199**。三个判定 epoch 合起来，前一项为 *negligible*，后一项为 *difference*。

## Changes

工作树内共修改 12 个文件，均在 `reports/report4/` 下。

| 文件 | 改动 |
|---|---|
| `report4.tex`、`report4.pdf`、`README.md` | 更新第 1、3、4、5 节、图注和下一步假设 |
| `make_artifacts.py`、`data/compute-table.tex`、`data/celeba-tables.tex` | 加入全部 12 个晚期 checkpoint 的 SW2、两个判定，以及 twin 全部八个 epoch 的 FID |
| `figures/celeba-fid.pdf`、`figures/celeba-fid.png` | 绘出 twin 到 epoch 160 的完整轨迹，并在 100–160 的放大图中与 SwiGLU、W3 等模型比较 |
| `verify_report.py`、`data/claims.json`、`data/evidence.json`、`verification.json` | 将新数字绑定到原始记录，独立复算中位数、checkpoint 计数、FID 差值和判定 |

## Checks

- `bash reports/report4/build.sh` — 退出码 `0`，生成六页 PDF。
- `python3 reports/report4/verify_report.py` — 退出码 `0`，完整输出见下。
- `pdftotext -f 1 -l 3 -layout reports/report4/report4.pdf -` — 退出码 `0`，四处修改的实际渲染文本见下。
- `git diff --check` — 退出码 `0`，无输出。
- `git status --short --untracked-files=all` — 退出码 `0`，仅列出上述 12 个文件。

```text
missing_tracked []
MAIN PASS checked=194 matched=194 derived=110 readme_only=0 estimates=0 mismatched=0
table_cells PASS
  {'sharing-table.tex': 40, 'compute-table.tex': 67, 'celeba-tables.tex': 123} [] caption errors []
evidence_manifest PASS
operator_snapshots PASS
  initialization W1, W2, W3 | milestone checkpoints R1=8, W1=8, W2=8, W3=8
temporary_build PASS
  tables 3 / 3 byte-identical; warnings []
  PDF pages 6 embedded fonts 17 identical figure pixels True
RESULT PASS
```

**第 1 节 · 主要发现**

> There are three findings. First, sharing is associated with a slightly lower rotation-symmetry error on Ring8, but the registered tests do not support an equivariance bias as the explanation of its advantage. Second, that advantage does not survive the choice of checkpoint: at matched training compute the shared state flow leads on Ring8 at its endpoint, but scored at every late checkpoint its lead reverses against SwiGLU, and on Product16 it trails ordinary FFNs. Third, on CelebA128 the gap between the parameter-matched ODE block and native SwiGLU comes from width and from SwiGLU’s gate. Narrowing SwiGLU to the ODE block’s width reproduces the whole gap, spending the operator’s parameters on width closes 44–71% of it, and an ungated MLP at matched parameters leaves the rest. Removing the ODE’s nonlinear response changes nothing measurable at width 1200 or 3071.

**第 3 节 · 晚期 checkpoint 与节末结论**

> The endpoint, however, is one draw from a noisy trajectory. Scored on the same banks at every late checkpoint (the last 20% of each run), the midpoint model’s SW2 ranges from 0.071 to 0.237 with median 0.101, against medians of 0.109 for Free ISRU and 0.085 for SwiGLU. Under a rule fixed before scoring, the lead is mixed against Free ISRU (3 of 5 midpoint checkpoints below its median) and reverses against SwiGLU (1 of 5).

> On Ring8, then, the ODE block’s lead at matched compute holds at its endpoint but not across its late checkpoints, and Section 2 shows that an equivariance bias does not explain it.

**第 4 节 · Twin 续跑结果**

> A screen fixed in advance stopped it at epoch 100, when it lay within 1.0 FID of W3 at epochs 80 and 100 (+0.026, −0.755). Because W3 had also been within the margin of SwiGLU at epoch 100, we then registered and ran its continuation to epoch 160 from the saved epoch-120 checkpoint. Against W3 the twin is negligible (−0.129, +0.390, +0.179 at epochs 120, 140 and 160): at width 3071, as at 1200, the ISRU response contributes nothing measurable. Against SwiGLU it is a difference (+0.825, +1.597, +1.199): an ungated MLP at matched parameters trails SwiGLU, so the remaining gap belongs to SwiGLU’s gate.

**第 5 节 · 下一阶段假设**

> Hypothesis. At matched width, the ODE block computes no more than an ordinary FFN of that width, and at matched parameters it can only lose, because its operator spends parameters that the ordinary FFN spends on width. Every completed control agrees. At epoch 160, K1 and SwiGLU narrowed to K1’s width differ by 0.213 FID, and W3 and its response-removed twin by 0.179; removing the response at width 1200 changed FID by less than 0.8 at every judged epoch. On Ring8 the shared state flow’s one lead does not survive the choice of checkpoint. The hypothesis would be refuted by an ODE block that beats the ordinary FFN of its own width by the 1.0 margin at epochs 120–160. The remaining candidate is W2, whose rank-192 operator couples hidden units at SwiGLU’s width; its response-removed twin is a single run like W3’s. We will also extract the operators that W1–W3 saved at initialization and that all four runs saved at the eight milestones, to record how P evolves during training.

## Questions

无。

## Notes

四处指定正文均保留了 PI 的措辞。为使正文保持三页，上下边距从 `0.85in` 调至 `0.75in`，行距系数从 `1.035` 调至 `1.0`，正文字号保持 11 pt。第 3 节的 “Three further controls” 及其全部数值仍在正文，Limitations 段与原稿一致。所有改动留在指定工作树，未提交。