STATUS: DONE

`diag_linear` 已实现，8 项 CPU 验收全部通过。T 与 W3 的 **183 个初始张量逐一相同**，参数量均为 **130,402,536**。将 W3 的 ISRU 响应替换为恒等函数后，T 与它的输出完全一致。将 T 的两个对角缩放折进普通 SiLU MLP 的权重后，float64 最大误差仅为 **4.219e−15**。这验证了后续 `T − W3` 比较所需的控制条件。本轮没有生成新的 FID。

## Changes

工作分支为 `codex/20261201-celeba-twin-m0`。共修改 9 个文件，新增 5 个文件，全部留在指定 worktree 中。

| 类型 | 文件 |
|---|---|
| 修改模型和算子快照 | `ffn.py`、`util/misc.py` |
| 修改研究注册和源码校验 | `util/celeba_ablation.py`、`util/ablation_proof.py` |
| 修改阶段执行和结果收集 | `scripts/celeba_ablation_stage.py`、`scripts/collect_celeba_ablation.py`、`slurm/celeba_ablation.slurm` |
| 复用已有回归测试 | `tests/check_celeba_width.py`、`tests/check_celeba_width_results.py` |
| 新增 twin 脚本和测试 | `slurm/celeba_twin.slurm`、`tests/check_celeba_twin.py`、`tests/check_celeba_twin_results.py` |
| 新增研究记录 | [README.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin-m0/docs/celeba128-twin-20261201/README.md)、[cpu.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261201-celeba-twin-m0/docs/celeba128-twin-20261201/cpu.json) |

## Checks

下表中 `$py` 为 `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-upstream-jit/bin/python`，`$tmp` 为测试临时目录。所有测试均在指定 worktree 的 Mac mini CPU 上运行。

| 命令 | 退出码 | 关键输出 |
|---|---:|---|
| `$py -B tests/check_celeba_twin.py --device cpu --output docs/celeba128-twin-20261201/cpu.json` | 0 | `TWIN_M0 cpu PASS`。每块 4,723,198 参数。W3 恒等响应误差 `0.0`，折叠 MLP 误差 `4.218847493575595e-15`。主干和 RNG 与 native 一致，24 个初始算子存取一致，错误 FFN 和宽度均被拒绝。 |
| `$py -B tests/check_celeba_twin_results.py` | 0 | `Ran 5 tests ... OK`。模拟完整运行得到预期 J/G 判定；缺失 epoch、错误 job ID、错误源码哈希均触发拒绝。R1/R4 和 W1–W3 的四个已发布 JSON/CSV 文件逐字节复现。 |
| `$py -B tests/check_celeba_width_results.py` | 0 | `Ran 4 tests ... OK` |
| `$py -B tests/check_celeba_width.py` | 0 | `WIDTH_M0 cpu PASS` |
| `$py -B tests/check_celeba_ablation.py --device cpu` | 0 | `M0 cpu PASS`，历史 native loss `4.185904502868652`，182 个梯度一致。 |
| `$py -B tests/check_celeba_ablation_schedule.py` | 0 | `Ran 3 tests ... OK` |
| `$py -B tests/check_wide_ffn.py --device cpu --output "$tmp/wide.json"` | 0 | `WIDE_FFN_CPU_PASS` |
| `$py -B tests/check_periodic_eval.py --output "$tmp/periodic.json"` | 0 | `"status": "PASS"` |
| `$py -B tests/check_midpoint_transfer.py` | 0 | `MIDPOINT_TRANSFER_CPU_PASS` |
| `$py -B tests/check_unconditional_sampler.py` | 0 | SwiGLU、中点两步和四步均为 `198 vs 99 calls; identical final samples`。 |
| `$py -B scripts/submit_celeba_ablation.py --study twin --dry-run` | 0 | `8 training allocations, 8 FID50k allocations; dry run`。每个 FID 依赖同 epoch 的训练阶段。 |
| `$py -B scripts/collect_celeba_ablation.py --study twin status` 和 `$py -B scripts/collect_celeba_ablation.py --study twin results` | 各 1，符合预期 | `twin launch commit is not registered; status and results are unavailable`。拒绝发生在远端读取前。 |
| `bash -n slurm/celeba_ablation.slurm && bash -n slurm/celeba_twin.slurm` | 0 | 无语法错误。 |
| `git diff --check` 和 `git status --short --untracked-files=all` | 各 0 | 无空白错误，变更仅限上列 14 个文件。 |

上游兼容性检查按 CPU-only 要求关闭了可选 MPS 探针。以下命令退出 `0`，输出 `UPSTREAM_COMPATIBILITY_PASS`。

```sh
$py -B -c 'import runpy,sys,torch; from unittest.mock import patch; sys.argv[0]="tests/check_upstream.py";sys.path.insert(0,"tests");patch.object(torch.backends.mps,"is_available",return_value=False).start();runpy.run_path(sys.argv[0],run_name="__main__")' --upstream /Users/mr.z/Projects/ODEFFN/local-archive/workspace/upstream-review-20261101/jit-official
```

另已复核 CPU 记录中的全部 **26 个源码哈希**。与基准提交 `9d5c7fe95880a6334301e4fcb338e3a5a1e495f9` 相比，9 个既有配置的初始状态指纹、固定批次损失和梯度指纹均完全一致，覆盖初始输出头和启用输出头两种情况。

## Questions

无。

## Notes

旧研究结果通过本地记录复现。整个任务没有 SSH、GPU 使用、Slurm 提交或 Git 提交。CUDA preflight、E0 和正式训练留待用户批准；`COMMITS['twin']` 保持 `None`，供 PI 在实际启动后登记。

