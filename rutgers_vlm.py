"""Run the VLM foundation-model comparison (vlm_probe.py) on Rutgers iLab with one interactive login.

The package (scripts, frozen Germany manifest, 12,166 road crops) is streamed straight
to iLab as a tar, so no local archive is written. It lands in an isolated directory
/common/users/aks291/after-the-flood/experiments/vlm-probe-<package hash>; the old
project root and earlier experiments are untouched. Re-running the launcher resumes:
an already submitted job is monitored rather than resubmitted, and finished results
are only downloaded.

Usage (PowerShell, from the project root):
    .\\.venv\\Scripts\\python.exe rutgers_vlm.py
The password prompt is hidden; it is never stored or printed.
"""
import getpass, hashlib, io, json, shlex, tarfile, time, traceback
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parent
BASE = '/common/users/aks291/after-the-flood/experiments'
LOCAL = ROOT / 'work/vlm_probe'
STATUS = LOCAL / 'ilab-status.json'
SCRIPTS = ['vlm_probe.py', 'benchmark.py', 'dataset.py', 'vlm_ilab.sbatch']
RESULT_FILES = ['protocol.json', 'metrics.json', 'predictions.csv']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_files():
    rows = [json.loads(x) for x in (ROOT / 'work/manifest.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    crops = sorted({n for r in rows if r['status'] == 'eligible' for c in r['crops'] for n in c['images']})
    assert len(crops) == 12166, len(crops)
    data = ['work/manifest.jsonl', 'results/manifest.jsonl'] + [f'work/crops/{n}' for n in crops]
    return {f: sha(ROOT / f) for f in data}, {f: sha(ROOT / f) for f in SCRIPTS}


def checksum_file(sftp, path, hashes):
    with sftp.open(path, 'w') as f:
        f.write(''.join(f'{h}  {n}\n' for n, h in hashes.items()))


def save_status(value):
    LOCAL.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(value, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in value.items() if k != 'files'}), flush=True)


def run_cmd(client, text, timeout=120):
    _, out, err = client.exec_command(text, timeout=timeout)
    o, e = out.read().decode(), err.read().decode()
    if out.channel.recv_exit_status():
        raise RuntimeError(f'{text}\n{o}{e}')
    return o.strip()


def exists(sftp, path):
    try:
        sftp.stat(path); return True
    except FileNotFoundError:
        return False


def upload(client, sftp, exp, hashes):
    print(f'Streaming {len(hashes)} files to {exp} ...', flush=True)
    run_cmd(client, f'mkdir -p {shlex.quote(exp)}')
    with sftp.open(exp + '/package.tar', 'wb') as remote:
        remote.set_pipelined(True)
        with tarfile.open(fileobj=remote, mode='w|') as tar:
            for i, name in enumerate(hashes):
                tar.add(str(ROOT / name), arcname=name)
                if i % 2000 == 0:
                    print(f'  {i}/{len(hashes)}', flush=True)
            listing = ''.join(f'{h}  {n}\n' for n, h in hashes.items()).encode()
            info = tarfile.TarInfo('data.sha256'); info.size = len(listing)
            tar.addfile(info, io.BytesIO(listing))
    q = shlex.quote(exp)
    run_cmd(client, f'cd {q} && tar -xf package.tar && rm package.tar && sha256sum -c --quiet data.sha256', timeout=600)
    print('Upload extracted and every file hash verified on iLab.', flush=True)


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    assert not (ROOT / 'results/vlm_probe/metrics.json').exists(), 'local results already present'
    hashes, scripts = package_files()
    package_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    exp = f'{BASE}/vlm-probe-data-{package_hash[:12]}'
    state = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    if state.get('package_sha256') != package_hash:
        state = {'package_sha256': package_hash, 'remote': exp}

    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / '.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        password = getpass.getpass('Rutgers password for aks291 (input hidden): ')
        client.connect('ilab1.cs.rutgers.edu', username='aks291', password=password, allow_agent=False,
                       look_for_keys=False, timeout=30, auth_timeout=90)
        del password
        client.get_transport().set_keepalive(30)
        sftp = client.open_sftp()
        print(run_cmd(client, 'quota -s 2>/dev/null || true; df -h /common/users/aks291 | tail -1'), flush=True)
        legacy = f'{BASE}/vlm-probe-722e7ab7dc24'  # first upload; job 1367472 failed in pip before any scoring
        if not exists(sftp, exp) and exists(sftp, legacy):
            run_cmd(client, f'mv {legacy} {exp} && cd {exp} && rm -rf env-* constraints-* hf-cache')
            print(f'Reusing uploaded data from {legacy} (renamed to {exp}).', flush=True)
        done = exists(sftp, exp + '/results/vlm_probe/metrics.json')
        job = state.get('job')
        if not done and not job:
            q = shlex.quote(exp)
            if exists(sftp, exp + '/work/manifest.jsonl'):
                print('Data already on iLab; re-verifying every file hash.', flush=True)
                checksum_file(sftp, exp + '/data.sha256', hashes)
                run_cmd(client, f'cd {q} && sha256sum -c --quiet data.sha256', timeout=600)
            else:
                upload(client, sftp, exp, hashes)
            for name in scripts:
                sftp.put(str(ROOT / name), f'{exp}/{name}')
            checksum_file(sftp, exp + '/scripts.sha256', scripts)
            run_cmd(client, f'cd {q} && sha256sum -c --quiet scripts.sha256')
            print('Current scripts uploaded and verified.', flush=True)
            state['scripts'] = scripts
            reply = run_cmd(client, f'sbatch --parsable --chdir={shlex.quote(exp)} {shlex.quote(exp)}/vlm_ilab.sbatch')
            job = reply.strip().splitlines()[-1].split(';')[0]
            if not job.isdigit():
                raise RuntimeError(f'Unexpected sbatch reply: {reply}')
            state.update(job=job, state='SUBMITTED'); save_status(state)
        seen = 0
        while not done:
            acct = run_cmd(client, f'sacct -j {job} -X -n -o State,ExitCode').strip()
            state['state'] = acct or 'PENDING'; save_status(state)
            log = f'{exp}/vlm-{job}.log'
            if exists(sftp, log):
                text = sftp.open(log).read().decode(errors='replace')
                if len(text) > seen:
                    print(text[seen:], end='', flush=True); seen = len(text)
            if any(w in acct for w in ('FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL')):
                time.sleep(5)
                if exists(sftp, log):
                    text = sftp.open(log).read().decode(errors='replace')
                    print(text[seen:], end='', flush=True)
                    (LOCAL / f'vlm-{job}-failed.log').write_text(text, encoding='utf-8')
                state.pop('job', None); save_status(state)
                raise RuntimeError(f'Job {job} ended {acct}; see log above. Re-run the launcher to resubmit.')
            if 'COMPLETED' in acct:
                break
            time.sleep(20)
        out = ROOT / 'results/vlm_probe'; out.mkdir(parents=True, exist_ok=True)
        for name in RESULT_FILES:
            sftp.get(f'{exp}/results/vlm_probe/{name}', str(out / name))
        remote_npz = LOCAL / 'ilab'; remote_npz.mkdir(exist_ok=True)
        for name in sftp.listdir(exp + '/work/vlm_probe'):
            if name.endswith('.npz'):
                sftp.get(f'{exp}/work/vlm_probe/{name}', str(remote_npz / name))
        if job:
            sftp.get(f'{exp}/vlm-{job}.log', str(LOCAL / f'vlm-{job}.log'))
        state.update(state='DOWNLOADED', results={n: sha(out / n) for n in RESULT_FILES}); save_status(state)
        print('\nVLM COMPARISON COMPLETE AND DOWNLOADED to results/vlm_probe/', flush=True)
    except BaseException as error:
        state['error'] = str(error); save_status(state)
        traceback.print_exc()
    finally:
        client.close()
    input('Press Enter to close.')


if __name__ == '__main__':
    main()
