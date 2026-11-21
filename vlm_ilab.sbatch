#!/bin/bash -l
#SBATCH --job-name=flood-vlm
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=vlm-%j.log
set -euo pipefail
# Submitted with sbatch --chdir=<isolated experiment directory>; nothing outside it is written.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HOME="$PWD/hf-cache"
/common/system/venv/python313/bin/python -m venv --system-site-packages "env-$SLURM_JOB_ID"
source "env-$SLURM_JOB_ID/bin/activate"
python -m pip freeze | grep -iE '^(torch|torchvision|numpy|pillow|scikit-learn)==' > "constraints-$SLURM_JOB_ID.txt" || true
cat "constraints-$SLURM_JOB_ID.txt"
python -m pip install --no-cache-dir --disable-pip-version-check -c "constraints-$SLURM_JOB_ID.txt" \
  open_clip_torch==2.32.0 rasterio==1.5.2 shapely==2.2.0 pyproj==3.8.0
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch, open_clip, sklearn; assert torch.cuda.is_available(); print('torch', torch.__version__, 'open_clip', open_clip.__version__, torch.cuda.get_device_name(0))"
python vlm_probe.py --threads 4
echo VLM_PROBE_DONE
