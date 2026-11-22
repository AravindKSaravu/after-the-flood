"""Run label-free Idalia + Valencia embedding extraction (transfer_embed.py) on Rutgers iLab.

Streams the frozen event inputs (Idalia manifest + 1,005 PNG crops, Valencia test.json +
inputs.zip) to an isolated experiments/transfer-data-<hash> directory, verifies every file
hash, uploads the job scripts, submits one GPU job, streams its log and downloads
work/transfer/*.npz + DONE.json. Re-running resumes the saved job instead of resubmitting.

Usage (PowerShell, from the project root):
    .\\.venv\\Scripts\\python.exe rutgers_transfer.py
"""
import getpass, hashlib, json, shlex, time, traceback
from pathlib import Path

import paramiko

from rutgers_vlm import BASE, ROOT, checksum_file, exists, run_cmd, sha, upload

LOCAL = ROOT / 'work/transfer'
STATUS = LOCAL / 'ilab-status.json'
SCRIPTS = ['transfer_embed.py', 'foundation_embed.py', 'transfer_ilab.sbatch']


def data_files():
    idalia = [r for r in json.loads((ROOT / 'results/independent_idalia/manifest.json').read_text(encoding='utf-8'))
              if r['status'] == 'eligible']
    crops = sorted({c['image'] for r in idalia for c in r['crops']})
    assert len(crops) == 1005
    files = ['results/independent_idalia/manifest.json', 'work/valencia/test.json', 'work/valencia/inputs.zip'] + \
            [f'work/idalia/crops/{c}' for c in crops]
    return {f: sha(ROOT / f) for f in files}


def save_status(value):
    LOCAL.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(value, indent=2), encoding='utf-8')
    print(json.dumps(value), flush=True)


def main():
    data = data_files()
    exp = f"{BASE}/transfer-data-{hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]}"
    scripts = {f: sha(ROOT / f) for f in SCRIPTS}
    state = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    if state.get('scripts') != scripts:
        state = {'remote': exp, 'scripts': scripts}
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
        q = shlex.quote(exp)
        job = state.get('job')
        if not job:
            if exists(sftp, exp + '/work/valencia/inputs.zip'):
                checksum_file(sftp, exp + '/data.sha256', data)
                run_cmd(client, f'cd {q} && sha256sum -c --quiet data.sha256', timeout=900)
                print('Existing iLab event data re-verified.', flush=True)
            else:
                upload(client, sftp, exp, data)
            for name in SCRIPTS:
                sftp.put(str(ROOT / name), f'{exp}/{name}')
            checksum_file(sftp, exp + '/scripts.sha256', scripts)
            run_cmd(client, f'cd {q} && sha256sum -c --quiet scripts.sha256')
            reply = run_cmd(client, f'sbatch --parsable --chdir={q} {q}/transfer_ilab.sbatch')
            job = reply.strip().splitlines()[-1].split(';')[0]
            if not job.isdigit():
                raise RuntimeError(f'Unexpected sbatch reply: {reply}')
            state.update(job=job, state='SUBMITTED'); state.pop('error', None); save_status(state)
        seen, log = 0, f'{exp}/transfer-{job}.log'
        while True:
            acct = run_cmd(client, f'sacct -j {job} -X -n -o State,ExitCode').strip()
            state['state'] = acct or 'PENDING'; save_status(state)
            if exists(sftp, log):
                text = sftp.open(log).read().decode(errors='replace')
                if len(text) > seen:
                    print(text[seen:], end='', flush=True); seen = len(text)
            if any(w in acct for w in ('FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL')):
                time.sleep(5)
                if exists(sftp, log):
                    text = sftp.open(log).read().decode(errors='replace')
                    print(text[seen:], end='', flush=True)
                    (LOCAL / f'transfer-{job}-failed.log').write_text(text, encoding='utf-8')
                state.pop('job', None); state['error'] = f'job {job} {acct}'; save_status(state)
                raise RuntimeError(f'Job {job} ended {acct}; see log above.')
            if 'COMPLETED' in acct:
                break
            time.sleep(20)
        for name in sftp.listdir(exp + '/work/transfer'):
            if name.endswith('.npz') or name == 'DONE.json':
                sftp.get(f'{exp}/work/transfer/{name}', str(LOCAL / name))
        sftp.get(log, str(LOCAL / f'transfer-{job}.log'))
        done = json.loads((LOCAL / 'DONE.json').read_text())
        state.update(state='DOWNLOADED', models={k: v['ok'] for k, v in done['models'].items()}); save_status(state)
        print('\nTRANSFER EMBEDDINGS DOWNLOADED to work/transfer/', flush=True)
    except BaseException as error:
        state['error'] = str(error); save_status(state)
        traceback.print_exc()
    finally:
        client.close()
    input('Press Enter to close.')


if __name__ == '__main__':
    main()
