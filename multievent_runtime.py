"""Use quota-checked project raster storage and a small job-local environment."""
import argparse
import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EXPERIMENT = os.environ.get('FLOOD_EXPERIMENT', 'multievent')
assert EXPERIMENT in ('multievent', 'event_expansion')


def parse_quota(report, device):
    lines = report.splitlines()
    for index, line in enumerate(lines):
        fields = line.split()
        if fields and fields[0] == device:
            values = fields[1:]
            if not values and index + 1 < len(lines):
                values = lines[index + 1].split()
            try:
                used, soft, hard = [int(v.rstrip('*')) for v in values[:3]]
            except (ValueError, TypeError):
                return None
            limits = [v for v in (soft, hard) if v > 0]
            return max(0, min(limits) - used) * 1024 if limits else None
    return None


def quota_remaining(path):
    df = subprocess.check_output(['df', '-P', str(path)], text=True)
    device = df.splitlines()[-1].split()[0]
    result = subprocess.run(['quota', '-w', '-v'], text=True, capture_output=True)
    remaining = parse_quota(result.stdout, device)
    if remaining is None:
        raise RuntimeError(f'Cannot determine per-user quota for {device}; no large download started. quota output: {result.stdout} {result.stderr}')
    return remaining


def require_capacity(path, minimum):
    available = min(shutil.disk_usage(path).free, quota_remaining(path))
    if available < minimum:
        raise RuntimeError(f'Insufficient disk/quota headroom at {path}: {available} bytes, need {minimum}; no large download started.')
    return available


def prepare(base=None, job=None):
    job = job or os.environ['SLURM_JOB_ID']
    assert job.isdigit()
    home_device = ROOT.stat().st_dev
    candidates = [base] if base else [os.environ.get('SLURM_TMPDIR'), os.environ.get('TMPDIR'), '/tmp']
    parent = None
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).resolve()
        if path.is_dir() and os.access(path, os.W_OK) and (base or path.stat().st_dev != home_device):
            if require_capacity(path, 512 * 1024 ** 2) >= 512 * 1024 ** 2:
                parent = path
                break
    if parent is None:
        raise RuntimeError('Need >=512 MiB filesystem/quota headroom for a small job-local environment.')
    raw = ROOT / 'data' / EXPERIMENT
    raw.mkdir(parents=True, exist_ok=True)
    raw_available = require_capacity(raw, (32 if EXPERIMENT == 'event_expansion' else 16) * 1024 ** 3)
    scratch = Path(tempfile.mkdtemp(prefix=f'flood-multievent-{job}-', dir=parent))
    (scratch / '.owned-by-multievent').write_text(job)
    runtime = scratch / 'venv'
    # A venv created from another venv does not inherit that venv's installed packages.
    # Explicitly expose the already-working Rutgers package locations, including CUDA PyTorch.
    inherited = [p for p in sys.path if p and 'site-packages' in p and Path(p).is_dir()]
    subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(runtime)], check=True)
    python = runtime / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    purelib = subprocess.check_output([str(python), '-c', 'import sysconfig;print(sysconfig.get_path("purelib"))'], text=True).strip()
    (Path(purelib) / 'rutgers_shared_packages.pth').write_text(
        ''.join(f'import site; site.addsitedir({p!r})\n' for p in inherited), encoding='utf-8')
    record = {'job': job, 'scratch': str(scratch), 'raw': str(raw), 'venv': str(runtime),
              'python': str(python), 'base_python': sys.executable, 'inherited_package_paths': inherited,
              'scratch_free_bytes': shutil.disk_usage(parent).free,
              'raw_quota_and_disk_headroom_bytes': raw_available,
              'raw_files_on_project_filesystem': raw.stat().st_dev == home_device}
    output = ROOT / 'work' / EXPERIMENT
    output.mkdir(parents=True, exist_ok=True)
    (output / f'runtime-{job}.json').write_text(json.dumps(record, indent=2) + '\n')
    env = {'FLOOD_RAW_DIR': record['raw'], 'FLOOD_VENV': record['venv'],
           'TMPDIR': str(scratch), 'PIP_NO_CACHE_DIR': '1'}
    (output / f'runtime-{job}.env').write_text(''.join(f'export {k}={shlex.quote(v)}\n' for k, v in env.items()))
    print(json.dumps(record), flush=True)
    return record


def preflight(require_cuda=True):
    packages = ['PIL', 'numpy', 'rasterio', 'shapely', 'pyproj', 'sklearn', 'joblib', 'torch', 'torchvision']
    if EXPERIMENT == 'event_expansion':
        packages.append('shapefile')
    versions = {}
    for name in packages:
        module = importlib.import_module(name)
        versions[name] = {'version': str(getattr(module, '__version__', 'unknown')), 'file': module.__file__}
    import torch
    from multievent_data import RAW, WORK, specs, sha
    from multievent_train import RoadFocused
    from finetune import RoadModel
    assert not require_cuda or torch.cuda.is_available(), 'CUDA is required for the GPU experiment'
    device = 'cuda' if require_cuda else 'cpu'
    p, _ = specs()
    with torch.inference_mode():
        model = RoadFocused(pretrained=False).to(device).eval()
        value = model(torch.zeros(2, 3, 128, 128, device=device), torch.ones(2, 1, 128, 128, device=device))
        assert value.shape == (2,) and torch.isfinite(value).all()
    for name, original in p['prior_models'].items():
        path = WORK / 'baselines' / (name + ('.joblib' if original.endswith('.joblib') else '.pt'))
        assert sha(path) == p['prior_sha256'][name]
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(WORK / 'baselines/FloodNet_2026.pt', map_location='cpu', weights_only=True)
    RoadModel(False, pretrained=False).load_state_dict(checkpoint['model'])
    import joblib
    fitted = joblib.load(WORK / 'baselines/original_post_logistic.joblib')
    import numpy as np
    assert np.isfinite(fitted['head'].decision_function(fitted['reducer'].transform(np.zeros((1, 576), dtype=np.float32)))).all()
    assert RAW.resolve() == (ROOT / 'data' / EXPERIMENT).resolve()
    raw_available = require_capacity(RAW, (32 if EXPERIMENT == 'event_expansion' else 16) * 1024 ** 3)
    record = {'packages': versions, 'gpu': torch.cuda.get_device_name() if require_cuda else None,
              'raw_directory': str(RAW), 'raw_quota_and_disk_headroom_bytes': raw_available,
              'cuda_forward_verified': require_cuda, 'prior_checkpoint_and_logistic_load_verified': True}
    (WORK / f'preflight-{os.environ["SLURM_JOB_ID"]}.json').write_text(json.dumps(record, indent=2) + '\n')
    print('ENVIRONMENT PREFLIGHT PASSED ' + json.dumps(record), flush=True)


def cleanup():
    job = os.environ['SLURM_JOB_ID']
    record = json.loads((ROOT / 'work' / EXPERIMENT / f'runtime-{job}.json').read_text())
    scratch = Path(record['scratch'])
    assert not scratch.is_symlink()
    scratch = scratch.resolve()
    assert scratch.name.startswith(f'flood-multievent-{job}-')
    assert (scratch / '.owned-by-multievent').read_text() == job
    assert ROOT not in scratch.parents and scratch != ROOT
    shutil.rmtree(scratch)
    print(f'Removed only job-owned temporary environment for job {job}; project data preserved', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'preflight', 'preflight-data', 'cleanup'])
    args = parser.parse_args()
    {'prepare': prepare, 'preflight': preflight, 'preflight-data': lambda: preflight(False), 'cleanup': cleanup}[args.stage]()
