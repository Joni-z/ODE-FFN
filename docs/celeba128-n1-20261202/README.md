# CelebA128 N1 M0

N1 evaluates what happens when R1's two dense linear operators are removed. Each of the 12 blocks computes `W_out SiLU(W_in x)` with width 1200 and two bias-free projections. The seed-0 construction draws the full R1 block, then replaces its two operators with identities before training. Each FFN contains 1,843,200 parameters. JiT-B/16 contains 95,842,560 in total. [Registered protocol](../../refine-logs/EXPERIMENT_PLAN.md#addendum-6-2-december-the-shell-without-its-operator-n1-and-a-conditional-swiglu-arm-n2)

N1 uses R1's recipe through epoch 160 and FID50k every 20 epochs. Evaluate N1 − R1 and N1 − K1 at epochs 120, 140 and 160 using the registered margin of 1.000. Nonfinite loss or FID stops training. There is no epoch-100 screen.

## Preflight and E0

From the worktree in the JiT Python environment, run the CPU proof and collector fixtures.

~~~sh
python -B tests/check_celeba_n1.py --output docs/celeba128-n1-20261202/cpu.json
python -B tests/check_celeba_n1_results.py
~~~

On Torch, run the following from the verified source copy. Each job uses one GPU.

~~~sh
cd /scratch/zz5070/ODE_FFN/operations/celeba-n1-20261202/src
export ODE_FFN_CODE="$PWD" SBATCH_ACCOUNT=torch_pr_637_tandon_advanced
mkdir -p ../preflight
sbatch --parsable --time=30 --job-name=m0n1-preflight slurm/celeba_n1.slurm preflight mlp
sbatch --parsable --time=45 --job-name=m0n1-native-e0 slurm/celeba_n1.slurm e0 swiglu 160
sbatch --parsable --time=50 --job-name=m0n1-k1-e0 slurm/celeba_n1.slurm e0 isru_d 160
~~~

Collect the completed jobs from the worktree and preview the eight training stages and eight FID allocations.

~~~sh
python -B scripts/collect_celeba_ablation.py --study n1 preflight
python -B scripts/collect_celeba_ablation.py --study n1 e0
python -B scripts/submit_celeba_ablation.py --study n1 --dry-run
~~~

## Training after review

The coordinator launches from a clean Torch checkout of the reviewed source containing the M0 evidence. The first command submits the chain. After the coordinator registers the launch commit, the next two commands read status and collect completed results.

~~~sh
SBATCH_ACCOUNT=torch_pr_637_tandon_advanced python -B scripts/submit_celeba_ablation.py --study n1 --submit
python -B scripts/collect_celeba_ablation.py --study n1 status
python -B scripts/collect_celeba_ablation.py --study n1 results
~~~

The training run directory is `/scratch/zz5070/ODE_FFN/runs/celeba/20261202-mlp-w1200-s0`. The study ledger and monitor use `operations/celeba-n1-20261202/training/`.

## M0 measurements

All 24 outer projections and all 159 retained state tensors matched R1 at seed 0. The RNG state matched, and the direct float64 formula had zero maximum error. Fourteen previous model/order settings reproduced the initial tensors and the fixed-batch losses and gradients, both at initialization and with the output head opened. All 17 CPU check scripts passed. [CPU proof](cpu.json)

The H200 preflight (job 25415483) completed 8 updates at batch 256 in a 143-second allocation. All losses were finite (0.851–1.120). The median steady update took 0.040 s, peak training memory was 10.543 GiB, and the Heun50 sampler took 1.272 s per batch. The staged estimate is 9.220 GPU-h through epoch 160, including eight FID50k evaluations. The plan expected a cost below R1's observed 5.085 GPU-h. N1's actual full-run cost is pending training. [CUDA receipt](readiness.json) · [Timing projection](timing.json)

| Epoch-160 checkpoint | Job | GPU | FID50k | Δ from historical | GPU-seconds |
|---|---:|---|---:|---:|---:|
| Native SwiGLU | 25415484 | NVIDIA L40S | 24.352 | +0.048 | 1,280 |
| Dense K1 | 25415485 | NVIDIA H200 | 27.835 | +0.046 | 573 |

Both E0 replays used the historical checkpoint hashes, sampler, seed, EMA, image count and reference split. Both passed the 0.300 tolerance. All three M0 allocations completed with exit `0:0` and used 1,996 GPU-seconds (0.554 GPU-h). The training chain remains at dry run. [E0 receipts](E0.json)

## Results at epoch 160

All 16 jobs completed with exit 0 (4.703 GPU-h: 3.223 training and 1.481 FID). Source `e420d62`. [Full precision](results.json) · [table](results.csv)

| Epoch | K1 | R1 | **N1** | N1 − R1 | N1 − K1 |
|---:|---:|---:|---:|---:|---:|
| 100 | 37.925 | 37.119 | 41.852 | +4.732 | +3.927 |
| 120 | 32.502 | 31.806 | 36.452 | +4.646 | +3.950 |
| 140 | 29.629 | 29.029 | 32.664 | +3.635 | +3.035 |
| 160 | 27.789 | 27.038 | **30.852** | +3.814 | +3.063 |

- **Registered verdict: a difference for both contrasts, N1 worse** (margin 1.0 at 120, 140 and 160).
- N1 and R1 compute the same functions (P1 in the [derivations](../report4/ode-properties/derivations.md)), and R1 has the same parameters at inference after it is collapsed. The operator P makes the training find a better function of the same class.
- **Not yet shown:** that the cause is the preconditioning of P7. R1 also starts from a larger effective initialization and may train at a larger effective learning rate. Addendum 7 of the plan tests both.
- N1's epoch-40 score (284.204 against R1's 229.584) is in the early phase and is not judged.
- One seed, one recipe. FIDs ran on mixed GPU types (card-to-card spread about 0.05).

