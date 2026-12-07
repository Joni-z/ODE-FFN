#!/bin/bash
#SBATCH --account=torch_pr_637_tandon_priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200|l40s|rtx6000|b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --no-requeue
#SBATCH --output=/scratch/zz5070/ODE_FFN/operations/celeba-ablation-20261130/%x-%j.out
set -euo pipefail
cd "${ODE_FFN_CODE:?missing source path}"
source scripts/activate_torch.sh
unset RANK WORLD_SIZE LOCAL_RANK SLURM_PROCID
ops=/scratch/zz5070/ODE_FFN/operations/celeba-ablation-20261130
study=ablation
case "$1" in
    width) study=width; ops=/scratch/zz5070/ODE_FFN/operations/celeba-width-20261130; shift ;;
    steplr) study=steplr; ops=/scratch/zz5070/ODE_FFN/operations/celeba-steplr-20261208; shift ;;
    k14x) study=k14x; ops=/scratch/zz5070/ODE_FFN/operations/celeba-k1-4x-20261203; shift ;;
    lrcontrols) study=lrcontrols; ops=/scratch/zz5070/ODE_FFN/operations/celeba-lr-controls-20261203; shift ;;
    overparam) study=overparam; ops=/scratch/zz5070/ODE_FFN/operations/celeba-overparam-20261203; shift ;;
    n1)    study=n1;    ops=/scratch/zz5070/ODE_FFN/operations/celeba-n1-20261202; shift ;;
    gate)  study=gate;  ops=/scratch/zz5070/ODE_FFN/operations/celeba-gate-20261202; shift ;;
    twin2) study=twin2; ops=/scratch/zz5070/ODE_FFN/operations/celeba-twin2-20261201; shift ;;
    twin)  study=twin;  ops=/scratch/zz5070/ODE_FFN/operations/celeba-twin-20261201; shift ;;
esac
export TORCHINDUCTOR_CACHE_DIR="$ops/cache/inductor" TRITON_CACHE_DIR="$ops/cache/triton"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
local_data=$(mktemp -d "/tmp/ode-ablation-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$local_data"' EXIT
export TMPDIR="$local_data"
dataset=/scratch/zz5070/ODE_FFN/datasets/celeba
mkdir -p "$local_data/celeba"
cp "$dataset"/{list_attr_celeba.txt,identity_CelebA.txt,list_bbox_celeba.txt,list_landmarks_align_celeba.txt,list_eval_partition.txt} "$local_data/celeba/"
python -m zipfile -e "$dataset/img_align_celeba.zip" "$local_data/celeba"
if [[ $1 == preflight ]]; then
    python -u "tests/check_celeba_${study}.py" --device cuda --arm "$2" --data "$local_data" --output "$ops/preflight/$2.json"
else
    if [[ $1 != e0 ]]; then
        [[ "$(git rev-parse HEAD)" == "${ODE_FFN_COMMIT:?missing launch commit}" ]]
        [[ -z "$(git status --porcelain)" ]]
    fi
    python -u scripts/celeba_ablation_stage.py --study "$study" "$@" --data "$local_data"
fi
