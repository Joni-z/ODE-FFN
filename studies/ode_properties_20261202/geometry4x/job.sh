#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --time=60
#SBATCH --no-requeue
set -euo pipefail
export E3B_START=$(date +%s)
cd /scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/geometry4x/src
source scripts/activate_torch.sh
export PYTHONPATH="$PWD:$PWD/studies/ode_properties_20261202/geometry:$PWD/studies/ode_insight_20261202"
export PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
unset RANK WORLD_SIZE LOCAL_RANK SLURM_PROCID
python -B studies/ode_properties_20261202/geometry4x/measure.py
