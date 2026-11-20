"""Prepare job-local dependencies/raw raster storage; validate the real GPU environment."""
import argparse
import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import site
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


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
            if shutil.disk_usage(path).free >= 16 * 1024 ** 3:
                parent = path
                break
    if parent is None:
        raise RuntimeError('Need >=16 GiB on writable job-local scratch outside the project filesystem; no raster download started.')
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
    record = {'job': job, 'scratch': str(scratch), 'raw': str(scratch / 'raw'), 'venv': str(runtime),
              'python': str(python), 'base_python': sys.executable, 'inherited_package_paths': inherited,
              'scratch_free_bytes': shutil.disk_usage(parent).free,
              'raw_files_outside_project_filesystem': scratch.stat().st_dev != home_device}
    record['raw'] = str(scratch / 'raw')
    (scratch / 'raw').mkdir()
    output = ROOT / 'work/multievent'
    output.mkdir(parents=True, exist_ok=True)
    (output / f'runtime-{job}.json').write_text(json.dumps(record, indent=2) + '\n')
    env = {'FLOOD_RAW_DIR': record['raw'], 'FLOOD_VENV': record['venv'],
           'TMPDIR': str(scratch), 'PIP_NO_CACHE_DIR': '1'}
    (output / f'runtime-{job}.env').write_text(''.join(f'export {k}={shlex.quote(v)}\n' for k, v in env.items()))
    print(json.dumps(record), flush=True)
    return record


def preflight():
    packages = ['PIL', 'numpy', 'rasterio', 'shapely', 'pyproj', 'sklearn', 'joblib', 'torch', 'torchvision']
    versions = {}
    for name in packages:
        module = importlib.import_module(name)
        versions[name] = {'version': str(getattr(module, '__version__', 'unknown')), 'file': module.__file__}
    import torch
    from multievent_data import RAW, WORK, specs, sha
    from multievent_train import RoadFocused
    from finetune import RoadModel
    assert torch.cuda.is_available(), 'CUDA is required for the GPU experiment'
    p, _ = specs()
    with torch.inference_mode():
        model = RoadFocused(pretrained=False).cuda().eval()
        value = model(torch.zeros(2, 3, 128, 128, device='cuda'), torch.ones(2, 1, 128, 128, device='cuda'))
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
    assert RAW.is_dir() and RAW.stat().st_dev != ROOT.stat().st_dev
    if shutil.disk_usage(RAW).free < 16 * 1024 ** 3:
        raise RuntimeError('Job-local scratch has less than 16 GiB free after environment setup')
    record = {'packages': versions, 'gpu': torch.cuda.get_device_name(),
              'raw_directory': str(RAW), 'scratch_free_bytes': shutil.disk_usage(RAW).free,
              'cuda_forward_verified': True, 'prior_checkpoint_and_logistic_load_verified': True}
    (WORK / f'preflight-{os.environ["SLURM_JOB_ID"]}.json').write_text(json.dumps(record, indent=2) + '\n')
    print('ENVIRONMENT PREFLIGHT PASSED ' + json.dumps(record), flush=True)


def cleanup():
    job = os.environ['SLURM_JOB_ID']
    record = json.loads((ROOT / f'work/multievent/runtime-{job}.json').read_text())
    scratch = Path(record['scratch'])
    assert not scratch.is_symlink()
    scratch = scratch.resolve()
    assert scratch.name.startswith(f'flood-multievent-{job}-')
    assert (scratch / '.owned-by-multievent').read_text() == job
    assert ROOT not in scratch.parents and scratch != ROOT
    shutil.rmtree(scratch)
    print(f'Removed only job-owned temporary raster/environment cache for job {job}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'preflight', 'cleanup'])
    args = parser.parse_args()
    {'prepare': prepare, 'preflight': preflight, 'cleanup': cleanup}[args.stage]()
