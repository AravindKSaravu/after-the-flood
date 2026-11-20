"""Submit CPU data preparation plus dependent GPU retraining; stream and audit both jobs."""
import os
os.environ['FLOOD_EXPERIMENT'] = 'event_expansion'
import argparse
import getpass
import json
from pathlib import Path
import shlex
import tarfile
import time
import traceback

import paramiko

from multievent_data import ROOT, WORK, SPEC, specs, sha, save
from rutgers_multievent import command, download_tree, verify_historical

REMOTE = '/common/users/aks291/after-the-flood'
CODE = ['multievent_data.py', 'multievent_train.py', 'multievent_evaluate.py', 'multievent_runtime.py',
        'extent_roads.py', 'expanded_events.py', 'expansion_data_ilab.sbatch', 'expansion_train_ilab.sbatch']


def package():
    verify_historical()
    assert (SPEC / 'implementation_verification.json').exists(), 'Run local regression checks first'
    p, _ = specs()
    files = [(ROOT / name, name) for name in CODE]
    files += [(ROOT / 'finetune.py', 'work/event_expansion/legacy/finetune.py')]
    files += [(SPEC / name, 'results/event_expansion/' + name) for name in
              ['protocol.json', 'supplement.json', 'ian_inventory.json', 'historical_reference.json', 'implementation_verification.json']]
    for name, source in p['prior_models'].items():
        suffix = '.joblib' if source.endswith('.joblib') else '.pt'
        files.append((ROOT / source, f'work/event_expansion/baselines/{name}{suffix}'))
    inventory = {target: sha(source) for source, target in files}
    save(WORK / 'upload_manifest.json', inventory)
    path = WORK / 'expansion-upload.tar.gz'
    with tarfile.open(path, 'w:gz') as archive:
        for source, target in files:
            archive.add(source, arcname=target, recursive=False)
        archive.add(WORK / 'upload_manifest.json', arcname='work/event_expansion/upload_manifest.json')
    save(SPEC / 'submission_package.json', {'bytes': path.stat().st_size, 'sha256': sha(path), 'files': inventory})
    print(json.dumps({'package': str(path), 'bytes': path.stat().st_size}), flush=True)
    return path


def run(data_job=None, gpu_job=None):
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / '.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        archive = None if data_job else package()
        password = getpass.getpass('Rutgers password (input hidden): ')
        client.connect('ilab1.cs.rutgers.edu', username='aks291', password=password,
                       allow_agent=False, look_for_keys=False, timeout=30, auth_timeout=90)
        del password
        client.get_transport().set_keepalive(30)
        sftp = client.open_sftp()
        if data_job:
            assert str(data_job).isdigit() and str(gpu_job).isdigit()
        else:
            assert command(client, f'test ! -e {REMOTE}/work/event_expansion/selected_checkpoints.json && test ! -e {REMOTE}/work/event_expansion/evaluation && echo READY') == 'READY'
            print(command(client, 'quota -w -v 2>&1 || true'), flush=True)
            remote_archive = REMOTE + '/expansion-upload.tar.gz'
            sftp.put(str(archive), remote_archive)
            assert command(client, f'sha256sum {remote_archive}').split()[0] == sha(archive)
            command(client, f'cd {REMOTE} && tar -xzf expansion-upload.tar.gz')
            sftp.remove(remote_archive)
            check = 'import hashlib,json,pathlib; a=json.load(open("work/event_expansion/upload_manifest.json"));assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in a.items());print("VERIFIED")'
            assert command(client, f'cd {REMOTE} && /common/system/venv/python313/bin/python -c {shlex.quote(check)}') == 'VERIFIED'
            data_job = command(client, f'cd {REMOTE} && sbatch --parsable expansion_data_ilab.sbatch').split(';')[0]
            assert data_job.isdigit()
            gpu_job = command(client, f'cd {REMOTE} && sbatch --parsable --dependency=afterok:{data_job} expansion_train_ilab.sbatch').split(';')[0]
            assert gpu_job.isdigit()
        save(WORK / 'status.json', {'data_job': str(data_job), 'job': str(gpu_job), 'state': 'SUBMITTED'})
        print(json.dumps({'data_job': str(data_job), 'gpu_job': str(gpu_job), 'state': 'SUBMITTED'}), flush=True)
        seen = {'data': 0, 'train': 0}
        while True:
            states = {name: command(client, f'sacct -j {job} -X -n -o State,ExitCode').strip()
                      for name, job in [('data', data_job), ('train', gpu_job)]}
            save(WORK / 'status.json', {'data_job': str(data_job), 'job': str(gpu_job), 'states': states})
            print(json.dumps({'data_job': str(data_job), 'gpu_job': str(gpu_job), 'states': states}), flush=True)
            for name, job in [('data', data_job), ('train', gpu_job)]:
                try:
                    with sftp.open(f'{REMOTE}/logs/expansion-{name}-{job}.log', 'rb') as stream:
                        stream.seek(seen[name])
                        new = stream.read()
                    if new:
                        with (WORK / f'expansion-{name}-{job}-live.log').open('ab') as local:
                            local.write(new)
                        print(new.decode(errors='replace'), end='', flush=True)
                        seen[name] += len(new)
                except FileNotFoundError:
                    pass
            failures = ['FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL']
            if any(word in states['data'] for word in failures):
                command(client, f'scancel {gpu_job}')
                raise RuntimeError(f'Data preparation failed; cancelled only its dependent GPU job. {states}')
            if any(word in states['train'] for word in failures):
                raise RuntimeError(f'GPU job failed: {states}')
            if all('COMPLETED' in state and '0:0' in state for state in states.values()):
                break
            time.sleep(20)
        local = WORK / 'rutgers' / str(gpu_job)
        assert not local.exists(), 'Job already downloaded; refusing to overwrite'
        download_tree(sftp, f'{REMOTE}/work/event_expansion/runs/{gpu_job}', local / 'runs')
        download_tree(sftp, f'{REMOTE}/work/event_expansion/evaluation', local / 'evaluation')
        for name in ['train.jsonl', 'validation.jsonl', 'test.jsonl', 'train_summary.json', 'validation_summary.json',
                     'test_summary.json', 'spatial_audit.json', 'validation_deduplication.json', 'selected_checkpoints.json',
                     'source_layout.json', 'source_image_bounds.json', 'archive_provenance.json', 'development_verified.json']:
            sftp.get(f'{REMOTE}/work/event_expansion/{name}', str(local / name))
        metadata = local / 'source_metadata'
        metadata.mkdir()
        import stat
        for folder in ['extent_sites', 'scenes']:
            base = f'{REMOTE}/work/event_expansion/{folder}'
            for entry in sftp.listdir_attr(base):
                if stat.S_ISDIR(entry.st_mode):
                    for name in ['provenance.json', 'qa.jpg']:
                        sftp.get(base + '/' + entry.filename + '/' + name, str(metadata / f'{folder}-{entry.filename}-{name}'))
        for name, job in [('data', data_job), ('train', gpu_job)]:
            sftp.get(f'{REMOTE}/logs/expansion-{name}-{job}.log', str(local / f'{name}.log'))
            sftp.get(f'{REMOTE}/work/event_expansion/preflight-{job}.json', str(local / f'{name}-preflight.json'))
        assert verify_historical() == specs()[0]['historical_files']
        from analyze_multievent import analyze
        analyze(str(gpu_job))
        save(WORK / 'status.json', {'data_job': str(data_job), 'job': str(gpu_job), 'state': 'DOWNLOADED_AND_AUDITED'})
        print('EXPANDED TRAINING AND NEW-EVENT EXPOSURE TEST COMPLETE AND DOWNLOADED', flush=True)
    except BaseException as error:
        save(WORK / 'status.json', {'data_job': data_job, 'job': gpu_job, 'state': 'ERROR', 'error': str(error)})
        traceback.print_exc()
    finally:
        client.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-only', action='store_true')
    parser.add_argument('--resume', nargs=2, metavar=('DATA_JOB', 'GPU_JOB'))
    args = parser.parse_args()
    if args.package_only:
        package()
    elif args.resume:
        run(*args.resume)
    else:
        run()
