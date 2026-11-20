#!/bin/bash -l
#SBATCH --job-name=flood-road-v2
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=logs/expansion-train-%j.log
set -euo pipefail
cd /common/users/aks291/after-the-flood
export FLOOD_EXPERIMENT=event_expansion
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
source /common/system/venv/python313/bin/activate
BASE_PYTHON=/common/system/venv/python313/bin/python
"$BASE_PYTHON" multievent_runtime.py prepare
source "work/event_expansion/runtime-${SLURM_JOB_ID}.env"
trap '"$BASE_PYTHON" multievent_runtime.py cleanup' EXIT
source "${FLOOD_VENV}/bin/activate"
python -m pip install --no-cache-dir --disable-pip-version-check Pillow==12.0.0 numpy==2.3.3 rasterio==1.5.2 shapely==2.2.0 pyproj==3.8.0 scikit-learn==1.9.1 pyshp==2.3.1 joblib
python multievent_runtime.py preflight
for seed in 2026 2027 2028; do
  for method in road global; do
    python multievent_train.py train --method "$method" --seed "$seed" --output "work/event_expansion/runs/${SLURM_JOB_ID}/${method}-${seed}"
  done
done
python multievent_train.py freeze --output "work/event_expansion/runs/${SLURM_JOB_ID}"
python expanded_events.py test
python multievent_evaluate.py
echo "EXPANDED ROAD TRAINING AND FROZEN FLORENCE EXPOSURE EVALUATION COMPLETE"
