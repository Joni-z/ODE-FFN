STATUS: DONE

W1–W3 的 `status` 和 `results` 已实现并通过验收。Torch 实查时，三组分别完成 **12、2、2 / 160 epochs**，尚未产生首个 FID。R1/R4 从真实回执重新收集后，CSV 和 JSON 均与已提交版本逐字节一致。

## Changes

| 文件 | 改动 |
|---|---|
| [collect_celeba_ablation.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-width-results/scripts/collect_celeba_ablation.py) | 新增两次只读 SSH 即可完成的状态查询，以及 W1–W3 的完整收集、校验和 I/G 判定。 |
| [ablation_proof.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-width-results/util/ablation_proof.py) | 从启动提交读取当时的文件清单，对 Git 中的实际文件内容计算 SHA256。 |
| [check_celeba_width_results.py](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-width-results/tests/check_celeba_width_results.py) | 新增本地测试，覆盖判定、拒写、提交绑定和 `TIMEOUT` 状态。 |
| [README.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-width-results/docs/celeba128-width-20261130/README.md) | 增加两个命令、退出码和结果位置。 |

## Checks

以下命令均在指定 worktree 执行，`P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python`。

| 命令 | 退出码 | 关键输出 |
|---|---:|---|
| `"$P" -B tests/check_celeba_width_results.py` | 0 | `Ran 4 tests ... OK`。完整 fixture 验证 48 个作业、24 个 FID。 |
| `"$P" -B tests/check_celeba_ablation_schedule.py` | 0 | `Ran 3 tests ... OK` |
| `"$P" -B tests/check_celeba_width.py --device cpu` | 0 | `WIDTH_M0 cpu  PASS` |
| `"$P" -B scripts/collect_celeba_ablation.py results` | 0 | `{'Q1': 'negligible', 'Q2': 'difference'} A >= D/2 at 160: True` |
| `"$P" -B scripts/collect_celeba_ablation.py --study width status` | 0 | Torch 原始输出见下。 |
| `"$P" -B scripts/collect_celeba_ablation.py --study width results` | 1，预期 | `Not every job completed with exit 0:0: PENDING=45, RUNNING=3`。未生成 width 结果文件。 |
| `git diff --check` | 0 | 无输出。`git status --short --untracked-files=all` 仅列出上述四个文件。 |

真实 `status` 输出：

```text
W1 shared_flow: 12/160 epochs | PENDING=15, RUNNING=1
  No FID receipts yet.
W2 lowrank_flow: 2/160 epochs | PENDING=15, RUNNING=1
  No FID receipts yet.
W3 diag_flow: 2/160 epochs | PENDING=15, RUNNING=1
  No FID receipts yet.
```

R1/R4 的逐字节核对命令退出码为 0。随后 `git status --short -- docs/celeba128-ablation-20261130/` 输出为空。

```sh
for f in results.csv results.json; do
  git show "HEAD:docs/celeba128-ablation-20261130/$f" |
    cmp - "docs/celeba128-ablation-20261130/$f" || exit 1
done
```

## Questions

无。

## Notes

真实训练日志记录可训练参数。加上冻结位置嵌入的 49,152 个参数，W1、W2、W3 的总数分别为 **130,347,264、130,347,264、130,402,536**，与登记值一致。三个 `operators-0000.pt` 均已在 Torch 上只读验证。

共用 `verdict` 修正了一个边界情况：若 120 或 140 epoch 的差值恰为零，它不满足与 160 epoch 负差值「同号」的条件。R1/R4 的历史判定和输出字节均已复核。所有改动留在 worktree，未提交。