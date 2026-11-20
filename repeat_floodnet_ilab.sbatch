#!/bin/bash -l
#SBATCH --job-name=floodnet-seeds
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/floodnet-repeat-%j.log
set -euo pipefail
cd /common/users/aks291/after-the-flood
source /common/system/venv/python313/bin/activate
export PYTHONUNBUFFERED=1
echo "Rutgers FloodNet repeat job $SLURM_JOB_ID on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'CHECK'
import hashlib
from pathlib import Path
expected = {
    "work/manifest.jsonl": "0d7e0e433a64c8093c97177903abb6b8993825750e390e4c06f0342a74ddb944",
    "data/FloodNet/manifest.jsonl": "73a4d9b4e8f35b60d1e61f54c4218df16cfbd4ff503e4181b7432ea3629ab0d6",
}
for name, digest in expected.items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Training manifest changed: {name}")
print("Both original development and auxiliary manifests verified.", flush=True)
print("Trainer SHA256", hashlib.sha256(Path("finetune.py").read_bytes()).hexdigest(), flush=True)
CHECK
for seed in 2027 2028; do
  echo "STARTING FLOODNET SEED $seed"
  python finetune.py --method post --seed "$seed" --aux-work data/FloodNet --aux-epochs 2 --output "work/expanded_repeats/${SLURM_JOB_ID}-floodnet-$seed"
  echo "COMPLETED FLOODNET SEED $seed"
done
