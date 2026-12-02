#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --constraint=a100|h100|h200|l40s|rtx6000|b200
#SBATCH --no-requeue
set -euo pipefail
cd /scratch/zz5070/ODE_FFN/operations/ode-insight-20261202/amendment1/src
source scripts/activate_torch.sh
unset RANK WORLD_SIZE LOCAL_RANK SLURM_PROCID
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
if [[ "$1" == fid ]]; then
    local_data=$(mktemp -d "/tmp/insight-midpoint-$SLURM_JOB_ID.XXXXXX")
    trap 'rm -rf -- "$local_data"' EXIT
    mkdir -p "$local_data/celeba"
    data=/scratch/zz5070/ODE_FFN/datasets/celeba
    cp "$data"/{list_attr_celeba.txt,identity_CelebA.txt,list_bbox_celeba.txt,list_landmarks_align_celeba.txt,list_eval_partition.txt} "$local_data/celeba/"
    python -m zipfile -e "$data/img_align_celeba.zip" "$local_data/celeba"
    export INSIGHT_DATA="$local_data" TMPDIR="$local_data"
fi
python -B studies/ode_insight_20261202/midpoint_control.py "$@"
