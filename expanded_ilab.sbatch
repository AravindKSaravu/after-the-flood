#!/bin/bash -l
#SBATCH --job-name=flood-more-data
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=logs/expanded-%j.log
set -euo pipefail
cd /common/users/aks291/after-the-flood
source /common/system/venv/python313/bin/activate
export PYTHONUNBUFFERED=1
python prepare_floodnet.py --output data/FloodNet
python finetune.py --method post --seed 2026 --aux-work data/FloodNet --aux-epochs 2 --output "work/expanded/${SLURM_JOB_ID}-floodnet"
