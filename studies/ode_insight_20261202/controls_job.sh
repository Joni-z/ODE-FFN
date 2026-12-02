#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --no-requeue
set -euo pipefail
dst=/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/controls
cd "$dst/src"
cache="$dst/cache/$SLURM_JOB_ID"
mkdir -p "$cache"
export MPLCONFIGDIR="$cache" NUMBA_CACHE_DIR="$cache" TMPDIR="$cache" XDG_CACHE_HOME="$cache" CUDA_CACHE_PATH="$cache/cuda"
export TORCH_HOME="$cache/torch" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
unset RANK WORLD_SIZE LOCAL_RANK SLURM_PROCID
exec /scratch/zz5070/ODE_FFN/envs/jit-celeba-cu128/bin/python -B studies/ode_insight_20261202/controls_measure.py "$@"
