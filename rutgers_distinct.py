"""One-login, dependency-chained distinct-road experiment with resumable monitoring."""
import argparse
import getpass
import json
import re
import datetime
import hashlib
from pathlib import Path,PurePosixPath
import shlex
import tarfile
import time
import traceback

import paramiko

from distinct_common import ROOT,WORK,SPEC,read,save,sha,protocol,historical

REMOTE='/common/users/aks291/after-the-flood'
REMOTE_WORK=REMOTE+'/work/distinct_roads'
CODE=['distinct_common.py','distinct_inventory.py','distinct_data.py','distinct_porto.py','distinct_train.py',
      'distinct_evaluate.py','distinct_runtime.py','distinct_data_ilab.sbatch','distinct_train_ilab.sbatch','distinct_test_ilab.sbatch']
STAGES=[('data','distinct_data_ilab.sbatch','flood-distinct-data'),
        ('train','distinct_train_ilab.sbatch','flood-distinct-gpu'),
        ('test','distinct_test_ilab.sbatch','flood-distinct-test')]


def parse_submission(output):
    ids=[]
    for line in output.splitlines():
        match=re.fullmatch(r'(?:Submitted batch job )?(\d+)(?:;[\w.-]+)?',line.strip())
        if match:ids.append(match[1])
    if len(ids)!=1:raise RuntimeError('Cannot uniquely parse Slurm submission; do not resubmit. Raw response: '+repr(output))
    return ids[0]


def parse_recovery(output,allow_empty=False):
    jobs={}
    for stage,_,name in STAGES:
        matches=[]
        for line in output.splitlines():
            fields=[v.strip() for v in line.split('|')]
            if len(fields)>=5 and fields[0].isdigit() and fields[1]==name:
                assert fields[2].rstrip('/')==REMOTE,f'Unexpected working directory for {name}: {fields[2]}'
                matches.append(fields[0])
        assert len(matches)<=1,f'Ambiguous {stage} jobs; inspect accounting without resubmitting: {matches}'
        if matches:jobs[stage]=matches[0]
    if not jobs and allow_empty:return {}
    assert 'data' in jobs,'No existing data job visible yet; retry recovery after accounting updates. No jobs submitted.'
    seen_missing=False
    for stage,_,_ in STAGES:
        if stage not in jobs:seen_missing=True
        else:assert not seen_missing,'Incomplete dependency chain; inspect before submitting'
    print(json.dumps({'recovered_jobs':jobs}),flush=True)
    return jobs


def rejected_cpu_submission(response):
    lines=[line.strip() for line in response.splitlines() if line.strip()]
    return (bool(lines) and all(line.startswith('sbatch.real: error:') for line in lines)
            and any('Job rejected: Please do not specify the number of CPUs.' in line for line in lines)
            and any('Batch job submission failed:' in line for line in lines))


def check_empty_recovery(queue,work_files,log_files,rejections=None):
    """Accounting alone is insufficient evidence that submission never happened."""
    for line in queue.splitlines():
        fields=[v.strip() for v in line.split('|')]
        assert len(fields)==4 and fields[0].isdigit(),f'Unrecognized live queue response: {line!r}'
        assert fields[2].rstrip('/')!=REMOTE and not fields[1].startswith('flood-distinct-'),f'Active project job requires recovery: {line}'
    output_names={'train.jsonl','validation.jsonl','development_lock.json','selected_checkpoints.json','runs','evaluation','test.jsonl','submission.json'}
    evidence=output_names.intersection(work_files)
    rejections=rejections or {}
    evidence.update(n for n in work_files if n.startswith('runtime-') or
                    (n.startswith('submission-') and not rejected_cpu_submission(rejections.get(n,''))))
    evidence.update(n for n in log_files if n.startswith('distinct-'))
    assert not evidence,f'Experiment artifacts exist despite empty accounting; inspect without resubmitting: {sorted(evidence)}'


def scheduler_script_bytes(uploaded,current):
    assert b'#SBATCH --cpus-per-task' not in current
    assert uploaded.replace(b'#SBATCH --cpus-per-task=4\n',b'')==current,'Only the rejected CPU-count directive may change'
    return current


def repair_scheduler(sftp,manifest):
    changes={}
    for _,script,_ in STAGES:
        target=REMOTE+'/'+script
        with sftp.open(target,'rb') as f:before=f.read()
        after=scheduler_script_bytes(before,(ROOT/script).read_bytes())
        assert hashlib.sha256(before).hexdigest() in {manifest[script],sha(ROOT/script)}
        changes[script]={'before_sha256':hashlib.sha256(before).hexdigest(),'submitted_sha256':sha(ROOT/script)}
        if before!=after:
            with sftp.open(target+'.scheduler.tmp','wb') as f:f.write(after)
            sftp.posix_rename(target+'.scheduler.tmp',target)
    record={'reason':'Rutgers rejects explicit CPU counts; only --cpus-per-task=4 removed','scripts':changes}
    save(WORK/'scheduler_repair.json',record)
    with sftp.open(REMOTE_WORK+'/scheduler_repair.json','w') as f:f.write(json.dumps(record))
    print('SCHEDULER REPAIR VERIFIED: removed rejected CPU directives from all three job scripts.',flush=True)


def recover_jobs(client,sftp):
    # An empty accounting response requires live-queue and artifact checks too.
    manifest=read(WORK/'upload_manifest.json')
    with sftp.open(REMOTE_WORK+'/upload_manifest.json','r') as f:assert json.loads(f.read())==manifest
    accepted={n:[h] for n,h in manifest.items()}
    for _,script,_ in STAGES:accepted[script].append(sha(ROOT/script))
    code='import hashlib,pathlib; m='+repr(accepted)+'; assert all(hashlib.file_digest(pathlib.Path(n).open("rb"),"sha256").hexdigest() in h for n,h in m.items()); print("EXISTING UPLOAD VERIFIED")'
    print(command(client,f'cd {shlex.quote(REMOTE)} && /common/system/venv/python313/bin/python -c {shlex.quote(code)}'),flush=True)
    created=sftp.stat(REMOTE_WORK+'/submission.lock').st_mtime
    start=(datetime.datetime.fromtimestamp(created,datetime.timezone.utc)-datetime.timedelta(days=1)).strftime('%Y-%m-%d')
    output=command(client,f'sacct -u aks291 -X -S {start} -n -P -o JobIDRaw,JobName%100,WorkDir%200,State,ExitCode')
    queue=command(client,"squeue -u aks291 -h -o '%i|%j|%Z|%T'")
    work_files=sftp.listdir(REMOTE_WORK);log_files=sftp.listdir(REMOTE+'/logs')
    save(WORK/'recovery_diagnostics.json',{'accounting':output,'live_queue':queue,'remote_work_files':work_files,'remote_log_files':log_files})
    print('RECOVERY ACCOUNTING:\n'+output,flush=True)
    print('LIVE QUEUE:\n'+(queue or '(empty)'),flush=True)
    jobs=parse_recovery(output,allow_empty=True)
    if not jobs:
        rejections={}
        for name in work_files:
            if name.startswith('submission-'):
                with sftp.open(REMOTE_WORK+'/'+name,'r') as f:rejections[name]=f.read().decode()
        check_empty_recovery(queue,work_files,log_files,rejections)
        save(WORK/'rejected_submission_evidence.json',rejections)
        repair_scheduler(sftp,manifest)
        print('NO PRIOR SUBMISSION FOUND: accounting, live queue and experiment outputs checked. Submitting the verified experiment.',flush=True)
    return jobs


def command(client,text,timeout=90):
    _,out,err=client.exec_command(text,timeout=timeout)
    output,error=out.read().decode(),err.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError(output+error)
    return output.strip()


def package():
    p=protocol();historical(local=True)
    verification=read(SPEC/'implementation_verification.json');assert verification['passed']
    for name,digest in verification['source_sha256'].items():assert sha(ROOT/name)==digest,f'Retest changed source {name}'
    files={name:ROOT/name for name in CODE}
    for f in SPEC.glob('*.json'):
        if f.name!='submission_package.json':files[f.relative_to(ROOT).as_posix()]=f
    for f in (WORK/'legacy').glob('*.py'):files[f.relative_to(ROOT).as_posix()]=f
    for name,record in p['baselines'].items():
        suffix='.joblib' if name=='original_post_logistic' else '.pt'
        files[f'work/distinct_roads/baselines/{name}{suffix}']=ROOT/record['path']
    for relative,digest in read(SPEC/'source_inventory.json')['sources_sha256'].items():
        assert sha(ROOT/relative)==digest,relative
        files[relative]=ROOT/relative
    inventory={name:sha(path) for name,path in files.items()}
    save(WORK/'upload_manifest.json',inventory)
    path=WORK/'distinct-upload.tar.gz'
    with tarfile.open(path,'w:gz') as archive:
        for name,source in files.items():archive.add(source,arcname=name,recursive=False)
        archive.add(WORK/'upload_manifest.json',arcname='work/distinct_roads/upload_manifest.json')
    save(SPEC/'submission_package.json',{'bytes':path.stat().st_size,'sha256':sha(path),'files':inventory,
         'runs':9,'jobs':'CPU development verification -> GPU nine runs -> CPU new-event preparation/comparison',
         'training_started':False})
    print(json.dumps({'package':str(path),'bytes':path.stat().st_size,'runs':9,'historical_files':p['historical_files']}),flush=True)
    return path


def connect():
    client=paramiko.SSHClient();client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password=getpass.getpass('Rutgers password (input hidden): ')
    client.connect('ilab1.cs.rutgers.edu',username='aks291',password=password,allow_agent=False,look_for_keys=False,
                   timeout=30,auth_timeout=90)
    del password
    client.get_transport().set_keepalive(30)
    return client


def download(sftp,train_job):
    with sftp.open(REMOTE_WORK+'/artifacts.json','r') as f:manifest=json.loads(f.read())
    destination=WORK/'rutgers'/str(train_job);destination.mkdir(parents=True,exist_ok=True)
    for name,digest in manifest.items():
        parts=PurePosixPath(name).parts
        assert parts[:2]==('work','distinct_roads') and '..' not in parts
        tail=parts[2:]
        if tail[0]=='evaluation':relative=Path('evaluation',*tail[1:])
        elif tail[0]=='runs':
            assert tail[1]==str(train_job)
            relative=Path('runs',*tail[2:])
        else:
            assert len(tail)==1
            relative=Path(tail[0])
        target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            assert sha(target)==digest,f'Existing download changed: {target}'
            continue
        temp=target.with_suffix(target.suffix+'.partial')
        sftp.get(REMOTE+'/'+name,str(temp));assert sha(temp)==digest,name;temp.replace(target)
    save(destination/'download_manifest.json',manifest)
    from analyze_distinct import analyze
    analyze(train_job)
    return destination


def run(resume=None,recover=False):
    client=None;jobs={};state_path=WORK/'status.json'
    try:
        archive=None if resume or recover else package()
        client=connect();sftp=client.open_sftp()
        if resume:
            assert all(str(v).isdigit() for v in resume)
            jobs=dict(zip(['data','train','test'],map(str,resume)))
        elif recover:
            jobs=recover_jobs(client,sftp)
        else:
            command(client,f'mkdir -p {shlex.quote(REMOTE_WORK)} {shlex.quote(REMOTE+"/logs")}')
            command(client,f'test ! -e {shlex.quote(REMOTE_WORK+"/selected_checkpoints.json")} && test ! -e {shlex.quote(REMOTE_WORK+"/runs")} && mkdir {shlex.quote(REMOTE_WORK+"/submission.lock")}')
            print(command(client,'quota -w -v 2>&1 || true'),flush=True)
            remote_archive=REMOTE_WORK+'/upload.tar.gz';sftp.put(str(archive),remote_archive)
            assert command(client,'sha256sum '+shlex.quote(remote_archive)).split()[0]==sha(archive)
            command(client,f'cd {shlex.quote(REMOTE)} && tar -xzf {shlex.quote(remote_archive)}');sftp.remove(remote_archive)
            code='import hashlib,json,pathlib; m=json.load(open("work/distinct_roads/upload_manifest.json")); assert all(hashlib.file_digest(pathlib.Path(n).open("rb"),"sha256").hexdigest()==h for n,h in m.items()); print("UPLOAD VERIFIED")'
            print(command(client,f'cd {shlex.quote(REMOTE)} && /common/system/venv/python313/bin/python -c {shlex.quote(code)}'),flush=True)
        if not resume:
            for stage,script,_ in STAGES:
                if stage in jobs:continue
                dependency='' if not jobs else '--dependency=afterok:'+list(jobs.values())[-1]+' '
                raw_path=REMOTE_WORK+'/submission-'+stage+'.txt'
                submission=f'cd {shlex.quote(REMOTE)} && sbatch --parsable {dependency}{shlex.quote(script)} 2>&1 | tee {shlex.quote(raw_path)}'
                print('SUBMITTING '+stage+': '+submission,flush=True)
                output=command(client,'bash -o pipefail -c '+shlex.quote(submission))
                save(WORK/('submission-'+stage+'.json'),{'response':output})
                print('SLURM RESPONSE:\n'+(output or '(empty)'),flush=True)
                job=parse_submission(output);jobs[stage]=job
                with sftp.open(REMOTE_WORK+'/submission.json','w') as f:f.write(json.dumps(jobs))
                save(state_path,{'jobs':jobs,'state':'SUBMITTED'})
                print(json.dumps({'stage':stage,'job':job,'state':'SUBMITTED'}),flush=True)
        offsets={stage:0 for stage in jobs};last_states=None
        while True:
            states={stage:command(client,f'sacct -j {job} -X -n -o State,ExitCode') for stage,job in jobs.items()}
            save(state_path,{'jobs':jobs,'states':states,'state':'MONITORING'})
            if states!=last_states:print(json.dumps({'jobs':jobs,'states':states}),flush=True);last_states=states
            for stage,job in jobs.items():
                try:
                    with sftp.open(f'{REMOTE}/logs/distinct-{stage}-{job}.log','rb') as f:
                        f.seek(offsets[stage]);chunk=f.read()
                    if chunk:
                        with (WORK/f'{stage}-{job}-live.log').open('ab') as f:f.write(chunk)
                        print(chunk.decode(errors='replace'),end='',flush=True);offsets[stage]+=len(chunk)
                except FileNotFoundError:pass
            failures=['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','DEPENDENCYNEVERSATISFIED']
            if any(any(word in state.upper() for word in failures) for state in states.values()):
                # Only this submission's dependent pending jobs can be cancelled.
                for stage,job in jobs.items():
                    if 'PENDING' in states[stage]:command(client,'scancel '+job)
                raise RuntimeError('Experiment stopped; completed checkpoints and historical evaluations preserved: '+str(states))
            if all('COMPLETED' in state and '0:0' in state for state in states.values()):break
            time.sleep(20)
        destination=download(sftp,jobs['train'])
        save(state_path,{'jobs':jobs,'state':'DOWNLOADED_AND_INDEPENDENTLY_AUDITED','destination':str(destination)})
        print('DISTINCT ROAD TRAINING AND NEW BRAZIL TEST COMPLETE, DOWNLOADED AND AUDITED',flush=True)
    except BaseException as error:
        save(state_path,{'jobs':jobs,'state':'MONITOR_OR_JOB_ERROR','error':str(error)})
        traceback.print_exc()
        if len(jobs)==3:print('Resume existing jobs without resubmitting: python rutgers_distinct.py --resume '+' '.join(jobs.values()),flush=True)
        raise
    finally:
        if client:client.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--package-only',action='store_true');parser.add_argument('--resume',nargs=3,metavar=('DATA_JOB','TRAIN_JOB','TEST_JOB'));parser.add_argument('--recover-submission',action='store_true');args=parser.parse_args()
    assert not (args.resume and args.recover_submission)
    if args.package_only:package()
    else:run(args.resume,args.recover_submission)
