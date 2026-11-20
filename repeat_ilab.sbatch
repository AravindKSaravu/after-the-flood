#!/bin/bash -l
#SBATCH --job-name=flood-seeds
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/repeat-%j.log
set -euo pipefail
cd /common/users/aks291/after-the-flood
source /common/system/venv/python313/bin/activate
export PYTHONUNBUFFERED=1
nvidia-smi
for seed in 2027 2028; do
  python finetune.py --method post --seed "$seed" --output "work/repeats/${SLURM_JOB_ID}-tuned-$seed"
done
for seed in 2026 2027 2028; do
  python finetune.py --method post --seed "$seed" --freeze-encoder --output "work/repeats/${SLURM_JOB_ID}-frozen-$seed"
done
