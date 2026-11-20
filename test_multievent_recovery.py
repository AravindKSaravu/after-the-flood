"""Regression checks for nested venv inheritance and relative checkpoint paths."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import errno
from unittest.mock import patch

import multievent_runtime as runtime
import multievent_train as training
from multievent_data import SPEC, save
from rutgers_multievent import verify_historical
import multievent_data as data


def main():
    report = '''Filesystem blocks quota limit grace files quota limit grace
/dev/nvme0n1p4 12 3145728 2097152 6 0 0
eternal.lcsr.rutgers.edu:/common/users
 13787136 104857600 104857600 29127 0 0
'''
    assert runtime.parse_quota(report, '/dev/nvme0n1p4') == (2097152 - 12) * 1024
    assert runtime.parse_quota(report, 'eternal.lcsr.rutgers.edu:/common/users') == (104857600 - 13787136) * 1024
    assert runtime.parse_quota(report, 'unknown-device') is None
    with tempfile.TemporaryDirectory(prefix='flood-quota-test-') as directory:
        with patch.object(data, 'urlopen', side_effect=OSError(errno.EDQUOT, 'Disk quota exceeded')) as opened:
            try:
                data.download({'size': 100, 'path': 'dummy', 'oid': 'dummy'}, Path(directory) / 'raw', {'dataset': 'unused', 'revision': 'unused'})
            except RuntimeError as error:
                assert 'out of quota/space' in str(error)
            else:
                raise AssertionError('Quota exhaustion must stop the download')
            assert opened.call_count == 1, 'EDQUOT must not retry or become a checksum error'
    with tempfile.TemporaryDirectory(prefix='flood-recovery-test-') as directory:
        root = Path(directory)
        project = root / 'project'
        project.mkdir()
        with patch.object(runtime, 'ROOT', project), patch.object(runtime, 'quota_remaining', return_value=48 * 1024**3), patch.object(runtime.shutil, 'disk_usage', return_value=type(shutil.disk_usage(root))(64 * 1024**3, 16 * 1024**3, 48 * 1024**3)):
            record = runtime.prepare(base=directory, job='0')
        assert Path(record['raw']) == project / 'data/multievent'
        (Path(record['raw']) / 'preserve.txt').write_text('dataset cache')
        python = record['python']
        # The child must find the parent's venv modules without downloading another torch installation.
        code = 'import PIL,torch,torchvision,rasterio;from pathlib import Path;print(PIL.__version__,torch.__version__);print(Path(torch.__file__).resolve())'
        output = subprocess.check_output([python, '-c', code], text=True).strip()
        assert output
        with patch.object(runtime, 'ROOT', project), patch.dict(os.environ, {'SLURM_JOB_ID': '0'}):
            runtime.cleanup()
        assert not Path(record['scratch']).exists()
        assert root.exists(), 'Cleanup must leave parent and project intact'
        assert (Path(record['raw']) / 'preserve.txt').read_text() == 'dataset cache'
    with tempfile.TemporaryDirectory(prefix='flood-selection-test-') as directory:
        root = Path(directory).resolve()
        work = root / 'work/multievent'
        for method in ('road', 'global'):
            for seed in (2026, 2027, 2028):
                folder = work / f'runs/1/{method}-{seed}'
                folder.mkdir(parents=True)
                (folder / 'best.pt').write_bytes(f'{method}:{seed}'.encode())
        old_cwd = Path.cwd()
        try:
            os.chdir(root)
            with patch.object(training, 'ROOT', root), patch.object(training, 'WORK', work), patch.object(training, 'specs', return_value=({'seeds': [2026, 2027, 2028]}, {})):
                training.freeze_checkpoints(Path('work/multievent/runs/1'))
            selected = json.loads((work / 'selected_checkpoints.json').read_text())
            assert len(selected) == 6
            assert all(not Path(v['path']).is_absolute() and (root / v['path']).exists() for v in selected.values())
        finally:
            os.chdir(old_cwd)
    n = verify_historical()
    save(SPEC / 'quota_recovery_verification.json', {'nested_venv_inherits_parent_packages': True,
         'child_imports': output, 'cleanup_confined_to_owned_scratch': True,
         'relative_checkpoint_freeze_regression': True, 'historical_files_unchanged': n,
         'quota_parser_handles_wrapping_and_lower_hard_limit': True,
         'raw_uses_project_volume_and_survives_environment_cleanup': True,
         'gpu_preflight': 'Must pass on Rutgers before the first raster download; not claimed locally.'})
    print('Recovery regression checks passed; historical hashes unchanged:', n)


if __name__ == '__main__':
    main()
