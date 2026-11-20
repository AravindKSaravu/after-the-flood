#!/bin/bash -l
#SBATCH --job-name=flood-finetune
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/flood-%j.log
set -euo pipefail
cd /common/users/aks291/after-the-flood
source /common/system/venv/python313/bin/activate
export PYTHONUNBUFFERED=1
nvidia-smi
python -c 'import torch, torchvision, sklearn; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
for method in post paired; do
  python finetune.py --method "$method" --work work --output "work/finetune/${SLURM_JOB_ID}-$method" --epochs 15 --patience 4 --workers 2
done
