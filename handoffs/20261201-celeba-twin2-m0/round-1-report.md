STATUS: DONE

T2（`lowrank_linear`）已完成 CPU 验证、Torch CUDA 预检和两项 E0 复测。它与 W2 的 **207 个初始张量逐一相同**，每块 4,718,592 个参数，总计 130,347,264。把 W2 的 ISRU 响应换成恒等函数后，输出差为 **0**；把两个低秩算子折叠进普通 SiLU MLP 后，最大误差为 **1.51 × 10⁻¹⁴**。

训练链已通过 dry run，正式训练留给 Claude 审核后提交。目前还没有 T2 的训练 FID。[运行说明与收据](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin2-m0/docs/celeba128-twin2-20261201/README.md)

## Changes

| 类别 | 文件 |
|---|---|
| 修改模型与研究注册 | `ffn.py`、`util/celeba_ablation.py`、`util/ablation_proof.py`、`util/misc.py` |
| 修改收集器与作业路由 | `scripts/collect_celeba_ablation.py`、`slurm/celeba_ablation.slurm` |
| 新增作业包装 | `slurm/celeba_twin2.slurm` |
| 修改既有测试 | `tests/check_celeba_twin.py`、`tests/check_celeba_twin_results.py`、`tests/check_celeba_width_results.py` |
| 新增 T2 测试 | `tests/check_celeba_twin2.py`、`tests/check_celeba_twin2_results.py` |
| 新增记录 | `docs/celeba128-twin2-20261201/` 下的 `README.md`、`cpu.json`、`readiness.json`、`timing.json`、`E0.json` |

## Checks

**Torch 实测。** 三个成功作业均使用 `torch_pr_637_tandon_advanced`，Slurm 退出码均为 `0:0`。两项 E0 的 checkpoint SHA256、seed、EMA、采样器和评估设置均与历史记录相符。[E0 收据](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin2-m0/docs/celeba128-twin2-20261201/E0.json)

| 检查 | Job | GPU | 结果 | 耗时 |
|---|---:|---|---|---:|
| T2 预检 | 25260755 | A100 80 GB | batch 256，8 次更新，每次 0.121 秒，峰值 14.201 GiB | 220 秒 |
| Native E0 | 25259774 | H200 | FID **24.305**，较历史值 **+0.001** | 562 秒 |
| K1 E0 | 25259775 | A100 80 GB | FID **27.830**，较历史值 **+0.041** | 1,048 秒 |

**CPU 与回归。** 全部 13 个 `tests/check_*.py` 退出码为 `0`。11 个旧模型或阶数组合的初始状态、固定批次损失和梯度均复现。三个旧研究的六份 JSON/CSV 结果文件逐字节一致。T2 的收集器通过了 J2、G2、缺失收据、错误 job ID、错误哈希和未注册 launch commit 的检查。[CPU 收据](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin2-m0/docs/celeba128-twin2-20261201/cpu.json)

<details>
<summary>CPU 检查命令与关键输出</summary>

```sh
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
d=$(mktemp -d)

"$P" -B tests/check_celeba_twin2.py --device cpu --output docs/celeba128-twin2-20261201/cpu.json
"$P" -B tests/check_celeba_twin2_results.py
"$P" -B tests/check_celeba_twin_results.py
"$P" -B tests/check_celeba_width_results.py
"$P" -B tests/check_celeba_ablation_schedule.py
"$P" -B tests/check_celeba_twin.py
"$P" -B tests/check_celeba_width.py
"$P" -B tests/check_celeba_ablation.py --device cpu
"$P" -B tests/check_wide_ffn.py --device cpu --output "$d/wide.json"
"$P" -B tests/check_midpoint_transfer.py
"$P" -B tests/check_periodic_eval.py --output "$d/periodic.json"
"$P" -B tests/check_unconditional_sampler.py
"$P" -B -c 'import runpy,sys,torch; from unittest.mock import patch; sys.argv[0]="tests/check_upstream.py";sys.path.insert(0,"tests");patch.object(torch.backends.mps,"is_available",return_value=False).start();runpy.run_path(sys.argv[0],run_name="__main__")' --upstream /Users/mr.z/Projects/ODEFFN/local-archive/workspace/upstream-review-20261101/jit-official
```

```text
TWIN2_M0 cpu PASS
TWIN_M0 cpu PASS
WIDTH_M0 cpu PASS
M0 cpu PASS
WIDE_FFN_CPU_PASS
MIDPOINT_TRANSFER_CPU_PASS
UPSTREAM_COMPATIBILITY_PASS
```

</details>

**收集与启动检查。** Torch 源码副本的 28 个哈希与 CPU 收据一致。

| 命令 | 退出码 | 关键输出 |
|---|---:|---|
| `"$P" -B scripts/collect_celeba_ablation.py --study twin2 preflight` | 0 | `{'lowrank_linear': 10.104}` |
| `"$P" -B scripts/collect_celeba_ablation.py --study twin2 e0` | 0 | `{'swiglu': 24.30461540942568, 'isru_d': 27.82952366972208}` |
| `"$P" -B scripts/submit_celeba_ablation.py --study twin2 --dry-run` | 0 | `8 training allocations, 8 FID50k allocations; dry run` |
| `"$P" -B scripts/collect_celeba_ablation.py --study twin2 status` | 1，符合预期 | launch commit 尚未注册 |
| `"$P" -B scripts/collect_celeba_ablation.py --study twin2 results` | 1，符合预期 | launch commit 尚未注册 |
| `git diff --check` | 0 | 无输出 |
| `git status --short --untracked-files=all` | 0 | 仅列出上述 17 个文件 |

## Questions

无。

## Notes

- 首次预检 `25259773` 在写收据时因缺少 `preflight/` 目录退出（`1:0`）。补建目录后，用相同源码和参数重跑成功。计时全部取自 `25260755`。
- A100 上 Heun50 每批耗时 **4.055 秒**。计入数据加载、阶段启动和 FID 开销，到 epoch 100 并完成五次 FID 预计 **6.315 GPU-h**，高于计划初估的约 4 GPU-h。若继续至 epoch 160 并完成八次 FID，预计 **10.104 GPU-h**。[计时依据](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin2-m0/docs/celeba128-twin2-20261201/timing.json)