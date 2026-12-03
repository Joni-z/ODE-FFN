#!/bin/bash
#SBATCH --account=torch_pr_637_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200|l40s|rtx6000|b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --no-requeue
#SBATCH --output=/scratch/zz5070/ODE_FFN/operations/celeba-lr-controls-20261203/%x-%j.out
set -euo pipefail
exec bash "${ODE_FFN_CODE:?missing source path}/slurm/celeba_ablation.slurm" lrcontrols "$@"
