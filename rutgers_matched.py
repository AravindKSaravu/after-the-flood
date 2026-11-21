"""One Rutgers login: verify upload, submit dependencies, stream logs, download and audit."""
import argparse
import getpass
import json
from pathlib import Path,PurePosixPath
import re
import shlex
import tarfile
import time

import paramiko

from matched_common import ROOT,SPEC,WORK,read,save,sha,protocol,historical

REMOTE='/common/users/aks291/after-the-flood'
REMOTE_WORK=REMOTE+'/work/matched_roads'
CODE=['matched_common.py','matched_model.py','matched_data.py','matched_train.py','matched_test.py','matched_runtime.py',
      'matched_data_ilab.sbatch','matched_train_ilab.sbatch','matched_test_ilab.sbatch']
STAGES=[('data','matched_data_ilab.sbatch'),('train','matched_train_ilab.sbatch'),('test','matched_test_ilab.sbatch')]


def parse_submission(output):
    ids=[]
    for line in output.splitlines():
        m=re.fullmatch(r'(?:Submitted batch job )?(\d+)(?:;[\w.-]+)?',line.strip())
        if m:ids.append(m[1])
    if len(ids)!=1:raise RuntimeError('Submission did not return one unambiguous job ID. Full scheduler response: '+repr(output))
    return ids[0]


def recover_submission(output):
    if re.fullmatch(r'sbatch(?:\.real)?: error: Batch job submission failed: Job dependency problem',output.strip()):
        return None # Explicit rejection: no job was created. All other ambiguous replies still stop.
    return parse_submission(output)


def dependency_argument(job,status):
    state=scheduler_state(status)
    if state=='COMPLETED':
        assert status.split()[-1]=='0:0','Predecessor did not exit successfully: '+status
        return ''
    assert state in ['PENDING','RUNNING','CONFIGURING'],'Predecessor is not runnable: '+status
    return '--dependency=afterok:'+job+' '


def command(client,code,timeout=120):
    _,out,err=client.exec_command(code,timeout=timeout);stdout=out.read().decode();stderr=err.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError(stdout+stderr)
    return stdout.strip()


def package():
    p=protocol();protected=historical();verification=read(SPEC/'implementation_verification.json')
    assert verification['passed']
    for name,digest in verification['source_sha256'].items():assert sha(ROOT/name)==digest,f'Retest changed source: {name}'
    files={n:ROOT/n for n in CODE}
    files.update({f.relative_to(ROOT).as_posix():f for f in SPEC.glob('*.json') if f.name!='submission_package.json'})
    for value in p['development_manifests'].values():
        path=ROOT/value['path'];assert sha(path)==value['sha256'];files[value['path']]=path
    for r in read(SPEC/'crasar_sources.json')['scenes'].values():
        for kind in ['labels','alignment']:
            path=ROOT/r[kind]['path'];assert sha(path)==r[kind]['sha256'];files[r[kind]['path']]=path
    manifest={name:sha(path) for name,path in files.items()};save(WORK/'upload_manifest.json',manifest)
    archive=WORK/'matched-upload.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name,path in files.items():tar.add(path,arcname=name,recursive=False)
        tar.add(WORK/'upload_manifest.json',arcname='work/matched_roads/upload_manifest.json')
    save(SPEC/'submission_package.json',{'sha256':sha(archive),'bytes':archive.stat().st_size,'files':manifest,
                                        'historical_files_and_checkpoints_verified':protected,'purpose':'Code upload only; job state tracked separately in work/matched_roads/status.json'})
    print(json.dumps({'package':str(archive),'bytes':archive.stat().st_size,'runs':6,'historical_verified':protected}),flush=True)
    return archive


def validate_member(name,job):
    parts=PurePosixPath(name).parts
    assert parts[:2]==('work','matched_roads') and '..' not in parts
    tail=parts[2:]
    assert tail
    if tail[0]=='evaluation':return Path('evaluation',*tail[1:])
    if tail[0]=='runs':
        assert len(tail)>2 and tail[1]==str(job)
        return Path('runs',*tail[2:])
    assert len(tail)==1
    return Path(tail[0])


def download(client,sftp,job):
    with sftp.open(REMOTE_WORK+'/artifacts.json','r') as f:manifest=json.loads(f.read())
    destination=WORK/'rutgers'/str(job);destination.mkdir(parents=True,exist_ok=True)
    for name in manifest:validate_member(name,job)
    # One verified bundle avoids thousands of high-latency small SFTP transfers.
    code='import json,tarfile,pathlib,hashlib; m=json.load(open("work/matched_roads/artifacts.json")); p=pathlib.Path("work/matched_roads/results-download.tar.gz"); t=tarfile.open(p,"w:gz"); [t.add(n,arcname=n,recursive=False) for n in m]; t.close(); print(hashlib.file_digest(p.open("rb"),"sha256").hexdigest())'
    digest=command(client,f'cd {shlex.quote(REMOTE)} && /common/system/venv/python313/bin/python -c {shlex.quote(code)}',timeout=600).splitlines()[-1]
    remote=REMOTE_WORK+'/results-download.tar.gz';archive=destination/'results-download.tar.gz'
    if not archive.exists() or sha(archive)!=digest:
        temporary=archive.with_suffix('.partial');sftp.get(remote,str(temporary));assert sha(temporary)==digest;temporary.replace(archive)
    with tarfile.open(archive,'r:gz') as tar:
        seen=set()
        for member in tar:
            assert member.name in manifest and member.isfile() and member.name not in seen
            seen.add(member.name);target=destination/validate_member(member.name,job);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha(target)==manifest[member.name];continue
            temporary=target.with_suffix(target.suffix+'.partial')
            with tar.extractfile(member) as src,temporary.open('wb') as out:
                import shutil
                shutil.copyfileobj(src,out,1024**2)
            assert sha(temporary)==manifest[member.name];temporary.replace(target)
        assert seen==set(manifest)
    save(destination/'download_manifest.json',manifest)
    from analyze_matched import analyze
    analyze(job)
    return destination


def scheduler_state(value):
    # sacct's default-width State column truncates CANCELLED to CANCELLED+.
    fields=value.split()
    assert fields,'Empty Slurm accounting response; retry after accounting updates'
    return fields[0].rstrip('+').upper()


def validate_data_retry(states):
    assert set(states)=={'data','train','test'}
    assert scheduler_state(states['data'])=='FAILED','Retry is restricted to the failed data job: '+repr(states)
    for stage in ['train','test']:
        assert scheduler_state(states[stage]) in ['PENDING','CANCELLED'],'Dependent job may have started; inspect before retry: '+repr(states)


def read_submission(sftp):
    with sftp.open(REMOTE_WORK+'/submission.json','r') as f:value=json.loads(f.read())
    if 'jobs' not in value:return value,'' # Original launch format.
    directory=value['raw_directory']
    assert not directory or re.fullmatch(r'attempts/(?:retry|test-retry)-\d+',directory)
    return value['jobs'],directory


def save_submission(sftp,jobs,directory):
    destination=REMOTE_WORK+'/submission.json'
    with sftp.open(destination+'.tmp','w') as f:f.write(json.dumps({'jobs':jobs,'raw_directory':directory}))
    sftp.posix_rename(destination+'.tmp',destination)


def retry_data(client,sftp,archive):
    old,old_directory=read_submission(sftp)
    assert set(old)=={'data','train','test'} and all(v.isdigit() for v in old.values())
    states={stage:command(client,f'sacct -j {job} -X -n -o State%40,ExitCode') for stage,job in old.items()}
    validate_data_retry(states)
    log=command(client,f'tail -n 120 {REMOTE}/logs/matched-data-{old["data"]}.log')
    from matched_data import data_retry_reason
    reason=data_retry_reason(log)
    command(client,f'test ! -e {REMOTE_WORK}/train.jsonl && test ! -e {REMOTE_WORK}/validation.jsonl && test ! -e {REMOTE_WORK}/test.jsonl && test ! -e {REMOTE_WORK}/runs && test ! -e {REMOTE_WORK}/selected_checkpoints.json')
    # Confirm the diagnosis against the exact old upload; never alter that historical file.
    digest=command(client,f'sha256sum {REMOTE}/results/distinct_roads/implementation_verification.json').split()[0]
    from matched_common import REMOTE_ADMIN_VERSIONS
    assert digest==REMOTE_ADMIN_VERSIONS['results/distinct_roads/implementation_verification.json'],'Remote artifact is not the known archived version'
    history=REMOTE_WORK+'/attempts/'+old['data'];command(client,'mkdir -p '+history)
    save(WORK/('failed-attempt-'+old['data']+'.json'),{'jobs':old,'states':states,'log':log,'known_admin_sha256':digest})
    for name in ['submission.json','submission-data.txt','submission-train.txt','submission-test.txt','upload_manifest.json']:
        directory=(old_directory+'/' if old_directory else '') if name.startswith('submission-') else ''
        with sftp.open(REMOTE_WORK+'/'+directory+name,'rb') as f:payload=f.read()
        with sftp.open(history+'/'+name,'wb') as f:f.write(payload)
    with sftp.open(history+'/diagnosis.json','w') as f:
        f.write(json.dumps({'jobs':old,'states':states,'known_admin_sha256':digest,'failure':reason,'old_evaluations_modified':False}))
    for stage in ['train','test']:
        if scheduler_state(states[stage])=='PENDING':command(client,'scancel '+old[stage])
    sftp.put(str(archive),REMOTE_WORK+'/retry-upload.tar.gz')
    assert command(client,f'sha256sum {REMOTE_WORK}/retry-upload.tar.gz').split()[0]==sha(archive)
    command(client,f'cd {REMOTE} && tar -xzf work/matched_roads/retry-upload.tar.gz')
    # One atomic switch preserves all old scheduler responses and makes interrupted retry resumable.
    directory='attempts/retry-'+old['data'];command(client,'mkdir -p '+REMOTE_WORK+'/'+directory)
    save_submission(sftp,{},directory)
    print(json.dumps({'failed_attempt_preserved':old,'verified_original_admin_sha256':digest,'resubmitting_data_chain':True}),flush=True)
    return directory


def validate_test_retry(states,log):
    assert set(states)=={'data','train','test'}
    for stage in ['data','train']:
        assert scheduler_state(states[stage])=='COMPLETED' and states[stage].split()[-1]=='0:0',states
    assert scheduler_state(states['test'])=='FAILED',states
    assert 'matched_test.py' in log and 'prepare' in log and 'download' in log and 'HTTP Error 429: Too Many Requests' in log,'Unexpected test failure; inspect before retry'


def retry_test(client,sftp,archive):
    old,old_directory=read_submission(sftp)
    assert set(old)=={'data','train','test'} and all(v.isdigit() for v in old.values())
    states={stage:command(client,f'sacct -j {job} -X -n -o State%40,ExitCode') for stage,job in old.items()}
    log=command(client,f'tail -n 120 {REMOTE}/logs/matched-test-{old["test"]}.log')
    validate_test_retry(states,log)
    command(client,f'test ! -e {REMOTE_WORK}/test.jsonl && test ! -e {REMOTE_WORK}/evaluation && test ! -e {REMOTE_WORK}/artifacts.json')
    code='import json; from matched_common import WORK,ROOT,sha,read,protocol; protocol(); s=read(WORK/"selected_checkpoints.json"); c=read(WORK/"family_selection.json"); assert len(s)==6 and c["selected_sha256"]==sha(WORK/"selected_checkpoints.json"); assert all(sha(ROOT/r["path"])==r["sha256"] for r in s.values()); print(json.dumps({"selected":sha(WORK/"selected_checkpoints.json"),"family":sha(WORK/"family_selection.json"),"protocol":sha(ROOT/"results/matched_roads/protocol.json"),"development":sha(WORK/"development_lock.json"),"checkpoints":{n:r["sha256"] for n,r in s.items()}},sort_keys=True))'
    check=f'cd {REMOTE} && /common/system/venv/python313/bin/python -c {shlex.quote(code)}'
    before=command(client,check)
    history=REMOTE_WORK+'/attempts/failed-test-'+old['test'];command(client,'mkdir -p '+history)
    for name in ['submission.json','submission-test.txt','upload_manifest.json']:
        directory=(old_directory+'/' if old_directory else '') if name=='submission-test.txt' else ''
        with sftp.open(REMOTE_WORK+'/'+directory+name,'rb') as f:payload=f.read()
        with sftp.open(history+'/'+name,'wb') as f:f.write(payload)
    with sftp.open(history+'/diagnosis.json','w') as f:f.write(json.dumps({'jobs':old,'states':states,'log':log,'frozen_training_snapshot':json.loads(before)}))
    save(WORK/('failed-test-'+old['test']+'.json'),{'jobs':old,'states':states,'log':log,'frozen_training_snapshot':json.loads(before)})
    sftp.put(str(archive),REMOTE_WORK+'/test-retry-upload.tar.gz')
    assert command(client,f'sha256sum {REMOTE_WORK}/test-retry-upload.tar.gz').split()[0]==sha(archive)
    command(client,f'cd {REMOTE} && tar -xzf work/matched_roads/test-retry-upload.tar.gz')
    assert command(client,check)==before,'Frozen checkpoint/selection snapshot changed'
    jobs={stage:old[stage] for stage in ['data','train']};directory='attempts/test-retry-'+old['test']
    command(client,'mkdir -p '+REMOTE_WORK+'/'+directory);save_submission(sftp,jobs,directory)
    print(json.dumps({'retry_test_only':True,'training_job_preserved':old['train'],'six_checkpoints_and_thresholds_unchanged':True}),flush=True)
    return jobs,directory


def run(resume=False,retry=False,test_retry=False):
    archive=None if resume else package();client=paramiko.SSHClient();client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy());jobs={};raw_directory=''
    try:
        password=getpass.getpass('Rutgers password (input hidden): ')
        client.connect('ilab1.cs.rutgers.edu',username='aks291',password=password,allow_agent=False,look_for_keys=False,timeout=30,auth_timeout=90)
        del password;client.get_transport().set_keepalive(30);sftp=client.open_sftp()
        if test_retry:
            jobs,raw_directory=retry_test(client,sftp,archive)
        elif retry:
            raw_directory=retry_data(client,sftp,archive)
        elif not resume:
            command(client,f'mkdir -p {REMOTE_WORK} {REMOTE}/logs && test ! -e {REMOTE_WORK}/runs && test ! -e {REMOTE_WORK}/selected_checkpoints.json && mkdir {REMOTE_WORK}/submission.lock')
            sftp.put(str(archive),REMOTE_WORK+'/upload.tar.gz')
            assert command(client,f'sha256sum {REMOTE_WORK}/upload.tar.gz').split()[0]==sha(archive)
            command(client,f'cd {REMOTE} && tar -xzf work/matched_roads/upload.tar.gz')
        else:
            try:
                jobs,raw_directory=read_submission(sftp)
            except FileNotFoundError:pass
        code='import hashlib,json,pathlib; m=json.load(open("work/matched_roads/upload_manifest.json")); assert all(hashlib.file_digest(pathlib.Path(n).open("rb"),"sha256").hexdigest()==h for n,h in m.items()); print("UPLOAD VERIFIED")'
        print(command(client,f'cd {REMOTE} && /common/system/venv/python313/bin/python -c {shlex.quote(code)}'),flush=True)
        code='from matched_common import historical; print({"existing_remote_historical_files_verified":historical(local=False)})'
        print(command(client,f'cd {REMOTE} && /common/system/venv/python313/bin/python -c {shlex.quote(code)}'),flush=True)
        for stage,script in STAGES:
            if stage in jobs:continue
            raw_path=REMOTE_WORK+'/'+(raw_directory+'/' if raw_directory else '')+'submission-'+stage+'.txt';recovered=None
            try:
                with sftp.open(raw_path,'r') as f:response=f.read().decode()
                recovered=recover_submission(response)
                if recovered is None:
                    with sftp.open(raw_path+'.rejected-dependency','w') as f:f.write(response)
            except FileNotFoundError:pass
            if recovered:job=recovered
            else:
                dependency=''
                if jobs:
                    predecessor=list(jobs.values())[-1]
                    state=command(client,f'sacct -j {predecessor} -X -n -o State%40,ExitCode')
                    dependency=dependency_argument(predecessor,state)
                if stage=='test' and not dependency:
                    command(client,f'test ! -e {REMOTE_WORK}/test.jsonl && test ! -e {REMOTE_WORK}/evaluation && test ! -e {REMOTE_WORK}/artifacts.json')
                    code='from matched_common import WORK,ROOT,read,sha,protocol; protocol(); s=read(WORK/"selected_checkpoints.json"); c=read(WORK/"family_selection.json"); assert len(s)==6 and c["selected_sha256"]==sha(WORK/"selected_checkpoints.json"); assert all(sha(ROOT/r["path"])==r["sha256"] for r in s.values()); print("FROZEN CHECKPOINTS VERIFIED; SUBMITTING TEST WITHOUT EXPIRED DEPENDENCY")'
                    print(command(client,f'cd {REMOTE} && /common/system/venv/python313/bin/python -c {shlex.quote(code)}'),flush=True)
                cmd=f'cd {REMOTE} && sbatch --parsable {dependency}{script} 2>&1 | tee {raw_path}'
                output=command(client,'bash -o pipefail -c '+shlex.quote(cmd));print('SLURM RESPONSE:\n'+output,flush=True)
                save(WORK/('submission-'+stage+'.json'),{'response':output});job=parse_submission(output)
            jobs[stage]=job
            save_submission(sftp,jobs,raw_directory)
            save(WORK/'status.json',{'jobs':jobs,'state':'SUBMITTED'})
            print(json.dumps({'stage':stage,'job':job,'state':'SUBMITTED'}),flush=True)
        offsets={stage:0 for stage in jobs};previous=None
        while True:
            states={stage:command(client,f'sacct -j {job} -X -n -o State,ExitCode') for stage,job in jobs.items()}
            save(WORK/'status.json',{'jobs':jobs,'states':states,'state':'MONITORING'})
            if states!=previous:print(json.dumps({'jobs':jobs,'states':states}),flush=True);previous=states
            for stage,job in jobs.items():
                try:
                    with sftp.open(f'{REMOTE}/logs/matched-{stage}-{job}.log','rb') as f:f.seek(offsets[stage]);chunk=f.read()
                    if chunk:
                        with (WORK/f'{stage}-{job}-live.log').open('ab') as f:f.write(chunk)
                        print(chunk.decode(errors='replace'),end='',flush=True);offsets[stage]+=len(chunk)
                except FileNotFoundError:pass
            if any(any(bad in s for bad in ['FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL']) for s in states.values()):
                for stage,job in jobs.items():
                    if 'PENDING' in states[stage]:command(client,'scancel '+job)
                raise RuntimeError('Job failed; checkpoints/data preserved. '+str(states))
            if all('COMPLETED' in s and '0:0' in s for s in states.values()):break
            time.sleep(20)
        destination=download(client,sftp,jobs['train'])
        save(WORK/'status.json',{'jobs':jobs,'state':'DOWNLOADED_AND_INDEPENDENTLY_AUDITED','destination':str(destination)})
        print('MATCHED ROAD-PIXEL RUNS COMPLETE, DOWNLOADED AND INDEPENDENTLY AUDITED',flush=True)
    except BaseException as error:
        save(WORK/'status.json',{'jobs':jobs,'state':'MONITOR_OR_JOB_ERROR','error':str(error)})
        print('Resume existing submission without duplicate jobs: python rutgers_matched.py --resume',flush=True)
        raise
    finally:client.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--package-only',action='store_true');mode.add_argument('--resume',action='store_true')
    mode.add_argument('--retry-data',action='store_true',help='Recover a diagnosed data preparation failure')
    mode.add_argument('--retry-test',action='store_true',help='Retry rate-limited test acquisition while preserving completed training');args=parser.parse_args()
    if args.package_only:package()
    else:run(args.resume,args.retry_data,args.retry_test)
