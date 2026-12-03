#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --no-requeue
set -euo pipefail
raw=/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/stepsize
cd "$raw/src"
source scripts/activate_torch.sh
unset RANK WORLD_SIZE LOCAL_RANK SLURM_PROCID
export PYTHONPATH="$PWD:$PWD/studies/ode_insight_20261202:$PWD/studies/ode_properties_20261202/function"
export PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$raw/cache" TORCHINDUCTOR_CACHE_DIR="$raw/cache/inductor" TRITON_CACHE_DIR="$raw/cache/triton"
program=paired
if [[ "$1" == probe ]]; then program=measure; fi
python -B "studies/ode_properties_20261202/stepsize/$program.py" "$1"
