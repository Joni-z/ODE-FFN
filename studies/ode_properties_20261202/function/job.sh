#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --no-requeue
set -euo pipefail
root=/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/function
cd "$root/src"
source scripts/activate_torch.sh
unset RANK WORLD_SIZE LOCAL_RANK SLURM_PROCID
export PYTHONPATH="$PWD:$PWD/studies/ode_insight_20261202" PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
if [[ "$1" == fid ]]; then
    tmp_data=$(mktemp -d "/tmp/ode-function-$SLURM_JOB_ID.XXXXXX")
    trap 'rm -rf -- "$tmp_data"' EXIT
    mkdir "$tmp_data/celeba"
    data=/scratch/zz5070/ODE_FFN/datasets/celeba
    cp "$data"/{list_attr_celeba.txt,identity_CelebA.txt,list_bbox_celeba.txt,list_landmarks_align_celeba.txt,list_eval_partition.txt} "$tmp_data/celeba/"
    python -m zipfile -e "$data/img_align_celeba.zip" "$tmp_data/celeba"
    export INSIGHT_DATA="$tmp_data" TMPDIR="$tmp_data"
fi
python -B "studies/ode_properties_20261202/function/$1.py" "${@:2}"
