#!/bin/bash -l
#SBATCH --job-name=flood-transfer
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=transfer-%j.log
set -euo pipefail
# Label-free embedding extraction only. Submitted with sbatch --chdir=<isolated experiment directory>.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
SCRATCH="${TMPDIR:-/tmp}/aks291-transfer-$SLURM_JOB_ID"
mkdir -p "$SCRATCH"; trap 'rm -rf "$SCRATCH"' EXIT
# Reuse the model-weight cache already downloaded for the Germany runs.
export TMPDIR="$SCRATCH" HF_HOME=/common/users/aks291/after-the-flood/experiments/vlm-probe-data-ddfee60ff27b/hf-cache
BASE=/common/system/venv/python313/bin/python
"$BASE" -m venv --system-site-packages "$SCRATCH/env"
# The shared interpreter is itself a venv: bridge its site-packages so its torch stays visible.
PURELIB=$("$SCRATCH/env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$BASE" - "$PURELIB/rutgers_shared_packages.pth" <<'PY'
import sys
from pathlib import Path
paths = [p for p in sys.path if p and 'site-packages' in p and Path(p).is_dir()]
Path(sys.argv[1]).write_text(''.join(f'import site; site.addsitedir({p!r})\n' for p in paths))
PY
source "$SCRATCH/env/bin/activate"
python - > "$SCRATCH/constraints.txt" <<'PY'
import importlib.metadata as m
for p in ('torch', 'torchvision', 'numpy', 'pillow'):
    try:
        print(f'{p}=={m.version(p)}')
    except m.PackageNotFoundError:
        pass
PY
grep -q '^torch==' "$SCRATCH/constraints.txt"
TORCH=$(python -c 'import torch; print(torch.__version__)')
PKGS="open_clip_torch==2.32.0 transformers>=4.40,<5 sentencepiece"
python -m pip install --dry-run --quiet --report "$SCRATCH/plan.json" -c "$SCRATCH/constraints.txt" $PKGS
python - "$SCRATCH/plan.json" <<'PY'
import json, sys
names = [i['metadata']['name'].lower() for i in json.load(open(sys.argv[1]))['install']]
print('pip will install:', names)
bad = [n for n in names if n in ('torch', 'torchvision', 'numpy') or n.startswith(('nvidia', 'cuda', 'triton'))]
assert not bad, f'refusing to install heavy/conflicting packages: {bad}'
PY
python -m pip install --quiet -c "$SCRATCH/constraints.txt" $PKGS
python -c "import torch, open_clip, timm, transformers; assert torch.__version__ == '$TORCH'; assert torch.cuda.is_available(); print('torch', torch.__version__, 'open_clip', open_clip.__version__, 'timm', timm.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
python transfer_embed.py
echo TRANSFER_EMBED_DONE
