#!/bin/bash -l
#SBATCH --job-name=flood-vlm
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=vlm-%j.log
set -euo pipefail
# Submitted with sbatch --chdir=<isolated experiment directory>. Results and the model-weight cache
# (~1.4 GB) live there on /common/users; the small job venv and pip temp files use node scratch.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
SCRATCH="${TMPDIR:-/tmp}/aks291-vlm-$SLURM_JOB_ID"
mkdir -p "$SCRATCH"; trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR="$SCRATCH" HF_HOME="$PWD/hf-cache"
echo "scratch: $(df -h "$SCRATCH" | tail -1)"
BASE=/common/system/venv/python313/bin/python
"$BASE" -m venv --system-site-packages "$SCRATCH/env"
# The shared Rutgers interpreter is itself a venv, so --system-site-packages does not expose its
# torch. Point the job venv at the shared site-packages (same approach as robust_gpu_runtime.py).
PURELIB=$("$SCRATCH/env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$BASE" - "$PURELIB/rutgers_shared_packages.pth" <<'PY'
import sys
from pathlib import Path
paths = [p for p in sys.path if p and 'site-packages' in p and Path(p).is_dir()]
Path(sys.argv[1]).write_text(''.join(f'import site; site.addsitedir({p!r})\n' for p in paths))
print('inherited site-packages:', paths)
PY
source "$SCRATCH/env/bin/activate"
python -c "import torch; print('torch visible in job venv:', torch.__version__)"
python - > "$SCRATCH/constraints.txt" <<'PY'
import importlib.metadata as m
for p in ('torch', 'torchvision', 'numpy', 'pillow', 'scikit-learn'):
    try:
        print(f'{p}=={m.version(p)}')
    except m.PackageNotFoundError:
        pass
PY
cat "$SCRATCH/constraints.txt"
grep -q '^torch==' "$SCRATCH/constraints.txt"
TORCH=$(python -c 'import torch; print(torch.__version__)')
# transformers + sentencepiece: SigLIP's text tokenizer (CLIP uses open_clip's built-in BPE tokenizer).
PKGS="open_clip_torch==2.32.0 rasterio==1.5.2 shapely==2.2.0 pyproj==3.8.0 transformers>=4.40,<5 sentencepiece"
# Guard: abort before downloading anything if pip would replace torch or pull CUDA wheels.
python -m pip install --dry-run --quiet --report "$SCRATCH/plan.json" -c "$SCRATCH/constraints.txt" $PKGS
python - "$SCRATCH/plan.json" <<'PY'
import json, sys
names = [i['metadata']['name'].lower() for i in json.load(open(sys.argv[1]))['install']]
print('pip will install:', names)
bad = [n for n in names if n in ('torch', 'torchvision', 'numpy') or n.startswith(('nvidia', 'cuda', 'triton'))]
assert not bad, f'refusing to install heavy/conflicting packages: {bad}'
PY
python -m pip install --quiet -c "$SCRATCH/constraints.txt" $PKGS
python -c "import torch, open_clip, sklearn, transformers; print('transformers', transformers.__version__); assert torch.__version__ == '$TORCH'; assert torch.cuda.is_available(); print('torch', torch.__version__, 'open_clip', open_clip.__version__, torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,memory.total --format=csv
python vlm_probe.py --threads 4
echo VLM_PROBE_DONE
