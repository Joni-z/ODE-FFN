#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --constraint=h100
#SBATCH --no-requeue
set -euo pipefail
root=/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/geometry
cd "$root/src"
source scripts/activate_torch.sh
export PYTHONPATH="$PWD:$PWD/studies/ode_insight_20261202" PYTHONDONTWRITEBYTECODE=1 TORCH_COMPILE_DISABLE=1 PYTHONUNBUFFERED=1
unset RANK WORLD_SIZE LOCAL_RANK SLURM_PROCID
if [[ "$1" == fid ]]; then
    data=$(mktemp -d "/tmp/odeprop-geometry-$SLURM_JOB_ID.XXXXXX")
    trap 'rm -rf -- "$data"' EXIT
    mkdir -p "$data/celeba"
    base=/scratch/zz5070/ODE_FFN/datasets/celeba
    cp "$base"/{list_attr_celeba.txt,identity_CelebA.txt,list_bbox_celeba.txt,list_landmarks_align_celeba.txt,list_eval_partition.txt} "$data/celeba/"
    python -m zipfile -e "$base/img_align_celeba.zip" "$data/celeba"
    export INSIGHT_DATA="$data" TMPDIR="$data"
fi
python -B "studies/ode_properties_20261202/geometry/$1.py" "${@:2}"
