#!/bin/bash -l
#SBATCH --job-name=flood-ai-roads
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=logs/robust-%j.log
set -euo pipefail
# sbatch --chdir selects a new isolated experiment directory.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME="$PWD/work/robust_roads/torch-cache"
BASE_PYTHON=/common/system/venv/python313/bin/python
"$BASE_PYTHON" robust_gpu_runtime.py prepare
source "work/robust_roads/runtime-env/${SLURM_JOB_ID}/bin/activate"
python -m pip install --no-cache-dir --disable-pip-version-check Pillow==12.0.0 numpy==2.3.3 rasterio==1.5.2 shapely==2.2.0 affine==3.0.1
nvidia-smi --query-gpu=name,memory.total --format=csv
python robust_gpu_runtime.py preflight
python robust_gpu_train.py --output work/robust_roads/runs
