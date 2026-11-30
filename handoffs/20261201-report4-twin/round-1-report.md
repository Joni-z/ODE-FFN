STATUS: BLOCKED

Section 5 的 **“about 2.5 GPU-hours”** 与指定的计时证据不符。Torch 上已有 epoch 120 checkpoint，但还没有该轮 FID。要按注册规则比较 epoch 120、140、160，需要再训练 **2 个阶段**、计算 **3 次 FID**。按 L40S 实测外推，预算是 **3.503 GPU-h**，正文应写 **“about 3.5 GPU-hours”**。[计时证据](</Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-twin/docs/celeba128-twin-20261201/timing.json>)

## Changes

无文件改动。按 brief 的停止条件，发现数值不符后停在证据核查阶段。

## Checks

- `python3 -B -c "import json; t=json.load(open('docs/celeba128-twin-20261201/timing.json'))['arms']['diag_linear']; print((2*t['train_stage_seconds']+3*t['fid_stage_seconds'])/3600)"` 退出 `0`，输出 `3.5031372965948604`。即便只算两个完整训练与评估阶段，也是 **2.942 GPU-h**，且会漏掉 epoch 120 的 FID。
- `ssh -o BatchMode=yes -o ConnectTimeout=8 torch 'p=/scratch/zz5070/ODE_FFN/runs/celeba/20261201-diag-linear-w3071-s0; stat --format="%n %s bytes" "$p/checkpoint-0120.pth" && for e in 0120 0140 0160; do if test -s "$p/fid/epoch-$e/fid.json"; then echo "$e FID receipt present"; else echo "$e FID receipt absent"; fi; done'` 退出 `0`。checkpoint 为 `2608049794 bytes`，三个 epoch 的 FID 收据均缺失。
- 从原始收据和两份对照 CSV 重算，Section 4 的新增 FID 数字全部吻合：T − W3 在 epoch 80 和 100 分别为 **+0.026、−0.755**；epoch 100 的 T 和 SwiGLU 分别为 **35.783、35.918**，W3 − SwiGLU 为 **+0.620**。[筛查收据](</Users/mr.z/Projects/ODEFFN-worktrees/20261201-report4-twin/docs/celeba128-twin-20261201/screen.json>)
- `git status --short` 退出 `0`，输出为空。

## Questions

1. 是否同意把 Section 5 的 **“about 2.5 GPU-hours”** 改为 **“about 3.5 GPU-hours”**，并在 `claims.json` 中绑定上述算式？

## Notes

新版 PDF 尚未构建，本轮没有 `RESULT PASS` 或新增段落的渲染文本。