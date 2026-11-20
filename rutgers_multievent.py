"""Upload the frozen experiment, stream Slurm logs, and download trained models and test results."""
import argparse
import getpass
import json
from pathlib import Path
import shlex
import tarfile
import time
import traceback

import paramiko

from multievent_data import ROOT, SPEC, WORK, save, sha, specs

REMOTE = '/common/users/aks291/after-the-flood'
CODE = ['multievent_data.py', 'multievent_train.py', 'multievent_evaluate.py', 'multievent_runtime.py', 'multievent_ilab.sbatch']


def verify_historical():
    reference = json.loads((SPEC / 'historical_reference.json').read_text())
    for path, digest in reference.items():
        assert sha(ROOT / path) == digest, f'Frozen result changed: {path}'
    p, _ = specs()
    for name, path in p['prior_models'].items():
        assert sha(ROOT / path) == p['prior_sha256'][name], name
    return len(reference)


def package():
    verify_historical()
    p, _ = specs()
    assert (SPEC / 'smoke_verification.json').exists(), 'Run the real-input smoke verification first'
    assert (WORK / 'germany/manifest.jsonl').exists(), 'Export Germany training-only geometry first'
    files = [(ROOT / name, name) for name in CODE]
    files += [(ROOT / 'finetune.py', 'work/multievent/legacy/finetune.py')]
    files += [(SPEC / name, 'results/multievent/' + name) for name in
              ['protocol.json', 'supplement.json', 'source_statistics.csv', 'historical_reference.json', 'smoke_verification.json']]
    files += [(f, f.relative_to(ROOT).as_posix()) for f in (WORK / 'germany').rglob('*') if f.is_file()]
    for name, path in p['prior_models'].items():
        suffix = '.joblib' if path.endswith('.joblib') else '.pt'
        files.append((ROOT / path, f'work/multievent/baselines/{name}{suffix}'))
    inventory = {destination: sha(source) for source, destination in files}
    save(WORK / 'upload_manifest.json', inventory)
    path = WORK / 'multievent-upload.tar.gz'
    with tarfile.open(path, 'w:gz') as archive:
        for source, destination in files:
            archive.add(source, arcname=destination, recursive=False)
        archive.add(WORK / 'upload_manifest.json', arcname='work/multievent/upload_manifest.json')
    save(SPEC / 'submission_package.json', {'archive_bytes': path.stat().st_size, 'archive_sha256': sha(path),
         'files': inventory, 'historical_files_verified': verify_historical()})
    print(json.dumps({'package': str(path), 'bytes': path.stat().st_size}), flush=True)
    return path


def command(client, cmd, timeout=60):
    _, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    output, error = stdout.read().decode(), stderr.read().decode()
    if stdout.channel.recv_exit_status():
        raise RuntimeError(output + error)
    return output.strip()


def download_tree(sftp, remote, local):
    import stat
    local.mkdir(parents=True, exist_ok=True)
    for item in sftp.listdir_attr(remote):
        if stat.S_ISDIR(item.st_mode):
            download_tree(sftp, remote + '/' + item.filename, local / item.filename)
        else:
            target = local / item.filename
            if target.exists():
                raise RuntimeError(f'Refuse to overwrite downloaded result {target}')
            sftp.get(remote + '/' + item.filename, str(target))


def run(resume=None):
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / '.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    job = None
    try:
        archive = None if resume else package()
        password = getpass.getpass('Rutgers password (input hidden): ')
        client.connect('ilab1.cs.rutgers.edu', username='aks291', password=password,
                       allow_agent=False, look_for_keys=False, timeout=30, auth_timeout=90)
        del password
        client.get_transport().set_keepalive(30)
        sftp = client.open_sftp()
        if resume:
            assert str(resume).isdigit()
            job = str(resume)
        else:
            # Never replace an experiment that has started training or evaluation.
            check = command(client, f'test ! -e {REMOTE}/work/multievent/train.jsonl && test ! -e {REMOTE}/work/multievent/selected_checkpoints.json && echo READY')
            assert check == 'READY'
            # Large rasters and the isolated environment use compute-node scratch.
            # Shared filesystem free space is not the account's remaining disk quota.
            print(command(client, 'quota -s 2>/dev/null || true'), flush=True)
            print(command(client, f'df -h {REMOTE}'), flush=True)
            remote_archive = REMOTE + '/multievent-upload.tar.gz'
            sftp.put(str(archive), remote_archive)
            assert command(client, f'sha256sum {remote_archive}').split()[0] == sha(archive)
            command(client, f'cd {REMOTE} && tar -xzf multievent-upload.tar.gz')
            if command(client, f'test -f {remote_archive} && echo PRESENT') == 'PRESENT':
                # Only the launcher-created transfer archive is disposable; preserve all prior data/checkpoints.
                sftp.remove(remote_archive)
            # Validate upload bytes before submitting; .sbatch line endings must stay LF.
            verification = 'import hashlib,json,pathlib; m=json.load(open("work/multievent/upload_manifest.json")); assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in m.items()); print("VERIFIED")'
            assert command(client, f'cd {REMOTE} && /common/system/venv/python313/bin/python -c {shlex.quote(verification)}') == 'VERIFIED'
            job = command(client, f'cd {REMOTE} && sbatch --parsable multievent_ilab.sbatch').split(';')[0]
            assert job.isdigit()
        save(WORK / 'status.json', {'job': job, 'state': 'SUBMITTED' if not resume else 'RESUMED'})
        print(json.dumps({'job': job, 'state': 'SUBMITTED' if not resume else 'RESUMED'}), flush=True)
        seen = 0
        while True:
            state = command(client, f'sacct -j {job} -X -n -o State,ExitCode').strip()
            save(WORK / 'status.json', {'job': job, 'state': state})
            print(json.dumps({'job': job, 'state': state}), flush=True)
            try:
                with sftp.open(f'{REMOTE}/logs/multievent-{job}.log', 'rb') as f:
                    f.seek(seen)
                    new = f.read()
                if new:
                    with (WORK / f'multievent-{job}-live.log').open('ab') as log:
                        log.write(new)
                    print(new.decode(errors='replace'), end='', flush=True)
                    seen += len(new)
            except FileNotFoundError:
                pass
            if any(word in state for word in ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL']):
                raise RuntimeError('Slurm run failed: ' + state)
            if 'COMPLETED' in state:
                break
            time.sleep(20)
        assert '0:0' in state, state
        downloaded = WORK / 'rutgers' / job
        assert not downloaded.exists(), 'This job was already downloaded'
        download_tree(sftp, f'{REMOTE}/work/multievent/runs/{job}', downloaded / 'runs')
        download_tree(sftp, f'{REMOTE}/work/multievent/evaluation', downloaded / 'evaluation')
        for name in ['train_summary.json', 'validation_summary.json', 'test_summary.json',
                     'spatial_audit.json', 'selected_checkpoints.json', 'train.jsonl', 'validation.jsonl', 'test.jsonl']:
            sftp.get(f'{REMOTE}/work/multievent/{name}', str(downloaded / name))
        metadata = downloaded / 'scene_metadata'
        metadata.mkdir()
        for scene in specs()[0]['scenes']:
            for name in ['provenance.json', 'qa.jpg']:
                sftp.get(f'{REMOTE}/work/multievent/scenes/{scene["name"]}/{name}', str(metadata / f'{scene["name"]}-{name}'))
        sftp.get(f'{REMOTE}/logs/multievent-{job}.log', str(downloaded / 'training.log'))
        for prefix in ['runtime', 'preflight']:
            sftp.get(f'{REMOTE}/work/multievent/{prefix}-{job}.json', str(downloaded / f'{prefix}.json'))
        original = verify_historical()
        save(WORK / 'status.json', {'job': job, 'state': 'DOWNLOADED', 'directory': str(downloaded),
                                  'historical_files_unchanged': original})
        print(json.dumps({'job': job, 'state': 'DOWNLOADED', 'directory': str(downloaded)}), flush=True)
        from analyze_multievent import analyze
        analyze(job)
        print('MULTI-EVENT RUNS AND HELD-OUT RESULTS COMPLETE AND DOWNLOADED', flush=True)
    except BaseException as error:
        save(WORK / 'status.json', {'job': job, 'state': 'ERROR', 'error': str(error)})
        traceback.print_exc()
    finally:
        client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-only', action='store_true')
    parser.add_argument('--resume', help='Monitor and download an existing Slurm job without submitting again')
    args = parser.parse_args()
    if args.package_only:
        package()
    else:
        run(args.resume)
