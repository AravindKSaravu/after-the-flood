#!/bin/bash -l
#SBATCH --job-name=flood-data-v2
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/expansion-data-%j.log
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
python multievent_runtime.py preflight-data
python expanded_events.py development
echo "EXPANDED DEVELOPMENT DATA COMPLETE; FLORENCE LABELS REMAIN UNUSED"
