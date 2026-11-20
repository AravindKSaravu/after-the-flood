#!/bin/bash -l
#SBATCH --job-name=flood-road-events
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/multievent-%j.log
set -euo pipefail
cd /common/users/aks291/after-the-flood
source /common/system/venv/python313/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
python -m venv --system-site-packages .venv-multievent
source .venv-multievent/bin/activate
python -m pip install --disable-pip-version-check rasterio==1.5.2 shapely==2.2.0 pyproj==3.8.0 scikit-learn==1.9.1 joblib
nvidia-smi --query-gpu=name,memory.total --format=csv
python multievent_data.py train
python multievent_data.py validation
for seed in 2026 2027 2028; do
  for method in road global; do
    python multievent_train.py train --method "$method" --seed "$seed" --output "work/multievent/runs/${SLURM_JOB_ID}/${method}-${seed}"
  done
done
python multievent_train.py freeze --output "work/multievent/runs/${SLURM_JOB_ID}"
python multievent_data.py test
python multievent_evaluate.py
echo "MULTI-EVENT TRAINING AND HELD-OUT EVALUATION COMPLETE"
