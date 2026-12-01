STATUS: DONE

**60/60 项奇数步评估已完成。** Ring8、W25、W50、G30 各有 15 行，覆盖五个模型的 15k、17k、19k checkpoint。每行包含 pooled SW2、四个分库 SW2、mode-mass L1 和 checkpoint SHA256，数值保留完整精度。[结果表](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-sharing-late/docs/report4/sharing-late/results.csv)

三个偶数步复现误差均为 **0**。另从五个奇数步 checkpoint 的保存样本独立复算 pooled SW2，最大绝对误差为 **`1.39e−17`**，低于 `1e−12` 门槛。

## Changes

工作树新增五个文件。

| 文件 | 内容 |
|---|---|
| [score.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-sharing-late/studies/muon_pd_20261102/sharing_late_20261201/score.py) | 核对 checkpoint 身份与哈希，复用原研究的 original-field 评分代码，执行复现和采样 |
| [check.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-sharing-late/studies/muon_pd_20261102/sharing_late_20261201/check.py) | 汇总收据，核对样本哈希、mode-mass L1，并独立复算 pooled SW2 |
| [results.csv](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-sharing-late/docs/report4/sharing-late/results.csv) | 60 行完整结果 |
| [results.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-sharing-late/docs/report4/sharing-late/results.json) | 结果、配置、来源哈希、原始收据路径和复算记录 |
| [execution.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-sharing-late/docs/report4/sharing-late/execution.md) | 命令、主机、耗时和验收记录 |

原始输出位于独立的 [sharing-late-20261201 目录](/Users/mr.z/Projects/ODEFFN/local-archive/workspace/sharing-late-20261201)，共 383 个文件，含 252 个样本数组，其中复现组 12 个、奇数步组 240 个。

## Checks

| 偶数步复现 | Step | 本次 pooled SW2 | 与已发表值的绝对差 |
|---|---:|---:|---:|
| Ring8 / `state_midpoint4` | 20,000 | 0.0724012080145496 | 0 |
| W50 / `free_isru` | 16,000 | 0.197342167598549 | 0 |
| G30 / `swiglu64` | 18,000 | 0.11330657849608788 | 0 |

以下命令均在指定工作树执行，退出码均为 `0`。

```sh
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
S=studies/muon_pd_20261102/sharing_late_20261201
RAW=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/sharing-late-20261201

/usr/bin/caffeinate -i /usr/bin/nice -n 8 "$P" -Bu "$S/score.py" gate > "$RAW/gate.log" 2>&1
/usr/bin/caffeinate -i /usr/bin/nice -n 8 "$P" -Bu "$S/score.py" odd > "$RAW/odd.log" 2>&1
/usr/bin/nice -n 8 "$P" -B "$S/check.py" --write
/usr/bin/time -p /usr/bin/nice -n 8 "$P" -B "$S/check.py"
git diff --check
git status --short --untracked-files=all
```

```text
COMPLETE gate 3
COMPLETE odd 60
PASS: 3 reproduction cases, 60 rows, 240 sample files, 5 independent pooled SW2 checks
```

只读复查耗时 11.70 秒，从收据重建的 CSV 与交付文件逐字节一致。`git status` 仅列出上述五个新增文件。

## Questions

无。

## Notes

全程在 Mac mini CPU 上运行，最多三个单线程 worker。复现耗时 6 分 31 秒，60 项正式评分耗时 2 小时 10 分 2 秒。全部首次完成，无协议偏差。注册规则的判定留给 Claude。