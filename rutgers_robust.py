"""Prepare locally, or explicitly submit/resume isolated exploratory GPU training."""
import argparse,getpass,json,re,shlex,tarfile,time
from pathlib import Path,PurePosixPath
import paramiko
from matched_common import ROOT,read,save,sha
from robust_sources import SPEC,WORK,verify_history
from robust_ai_labels_v3 import verify
from robust_model import FAMILIES

GPU=SPEC/'gpu_v2'
CODE=['matched_common.py','matched_model.py','matched_runtime.py','robust_model.py','robust_sources.py',
      'road_label_review.py','robust_ai_labels_v3.py','robust_gpu_train.py','robust_gpu_runtime.py','robust_gpu_ilab.sbatch']
REMOTE='/common/users/aks291/after-the-flood'
RECEIPT=WORK/'gpu-submission.json'


def parse_job(output):
    values=[]
    for line in output.splitlines():
        m=re.fullmatch(r'(?:Submitted batch job )?(\d+)(?:;[\w.-]+)?',line.strip())
        if m:values.append(m[1])
    if len(values)!=1:raise RuntimeError('No unambiguous submission ID; do not resubmit blindly. Scheduler response: '+repr(output))
    return values[0]


def safe_artifact(name):
    p=PurePosixPath(name)
    assert not p.is_absolute() and '..' not in p.parts
    assert p.parts[:3]==('work','robust_roads','runs') and len(p.parts)>=4
    assert p.suffix in ['.json','.pt']
    return p


def explicitly_rejected(output):
    return bool(re.search(r'^sbatch(?:\.real)?: error: Batch job submission failed:',output,re.M)) and not re.search(r'^\d+(?:;[\w.-]+)?$',output,re.M)


def prepare():
    verify_history();data=verify();assert read(SPEC/'gpu_pipeline_verification.json')['passed']
    verification=read(SPEC/'gpu_package_verification.json');assert verification['passed']
    for name,digest in verification['source_sha256'].items():assert sha(ROOT/name)==digest,'Retest modified source: '+name
    assert read(SPEC/'model_implementation_verification.json')['unknown_pixel_gradient_zero']
    cfg={'version':2,'purpose':'Exploratory weak-label training, no independent test accuracy claim',
         'runtime_pairs':['torch2.10/torchvision0.25 locally checked','torch2.13/torchvision0.28 from saved Rutgers runtime, synthetic GPU preflight required'],
         'families':list(FAMILIES),'seeds':[2026,2027,2028],'max_epochs':30,'patience':6,'steps_per_epoch':32,
         'crop_size':512,'batch_size':4,'warmup_epochs':3,'encoder_lr':1e-5,'decoder_lr':1e-4,'weight_decay':1e-4,
         'label_lock_sha256':sha(SPEC/'ai_v3/labels_lock.json'),'weak_validation_only':True,
         'train_images':len(data['train']),'validation_images':len(data['validation']),
         'selection':'Three-seed mean of macro validation-event IoU at threshold0.5; no test selection',
         'threshold':'Grid0.05:0.05:0.95, maximize mean F1 with mean recall>=0.60 and every seed/event recall>=0.40; otherwise0.5 descriptive only',
         'unknown_target':255,'new_test_qualified':False,'test_inference_enabled':False,
         'source_sha256':{name:sha(ROOT/name) for name in CODE}}
    if (GPU/'protocol.json').exists():assert read(GPU/'protocol.json')==cfg,'Prepared protocol is immutable; create a new experiment version for changed code/settings'
    else:
        save(GPU/'protocol.json',cfg);save(GPU/'protocol_lock.json',{'sha256':sha(GPU/'protocol.json')})
    assert sha(GPU/'protocol.json')==read(GPU/'protocol_lock.json')['sha256']
    files={name:ROOT/name for name in CODE}
    for path in [GPU/'protocol.json',GPU/'protocol_lock.json',SPEC/'historical_reference.json',SPEC/'source_partition.json',
                 SPEC/'ai_v3/labels_lock.json',SPEC/'ai_v3/decisions.json',SPEC/'ai_v3/summary.json',
                 WORK/'ai_v3/train.jsonl',WORK/'ai_v3/validation.jsonl']:
        files[path.relative_to(ROOT).as_posix()]=path
    for rows in data.values():
        for r in rows:
            for key in ['image','target']:files[r[key]]=ROOT/r[key]
    assert not any('test/' in name for name in files)
    manifest={name:sha(path) for name,path in files.items()};save(WORK/'gpu-upload-manifest.json',manifest)
    archive=WORK/'robust-gpu-upload.tar.gz'
    if (GPU/'package.json').exists():
        existing=read(GPU/'package.json')
        assert existing['files']==manifest,'Prepared source manifest changed; register a new version'
        assert archive.exists() and sha(archive)==existing['sha256'],'Prepared archive changed or is missing; preserve the registered package before proceeding'
        print(json.dumps({k:v for k,v in existing.items() if k!='files'}),flush=True)
        return archive
    with tarfile.open(archive,'w:gz') as tar:
        for name,path in files.items():tar.add(path,arcname=name,recursive=False)
        tar.add(WORK/'gpu-upload-manifest.json',arcname='work/robust_roads/gpu-upload-manifest.json')
    record={'package':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'files':manifest,
            'planned_runs':12,'training_images':21,'weak_validation_images':5,'new_test_included':False,
            'historical_files_unchanged':verify_history(),'GPU_preflight_must_run_on_Rutgers':True,
            'submitted':False,'new_test_status':read(SPEC/'new_test_qualification.json')['status']}
    save(GPU/'package.json',record);print(json.dumps({k:v for k,v in record.items() if k!='files'}),flush=True)
    return archive


def command(client,code,timeout=120):
    _,out,err=client.exec_command(code,timeout=timeout);stdout=out.read().decode();stderr=err.read().decode()
    if out.channel.recv_exit_status():raise RuntimeError(stdout+stderr)
    return stdout.strip()


def verify_upload(client,remote):
    code="""import json,pathlib,hashlib
r=pathlib.Path('.')
for n,d in json.load(open('work/robust_roads/gpu-upload-manifest.json')).items():
 assert hashlib.file_digest((r/n).open('rb'),'sha256').hexdigest()==d,n
print('ISOLATED UPLOAD VERIFIED')
"""
    print(command(client,f'cd {shlex.quote(remote)} && /common/system/venv/python313/bin/python -c {shlex.quote(code)}'),flush=True)


def old_snapshot(client,remote,check=False):
    # Verify all historical files that are present on Rutgers. Missing local-only
    # figures are recorded, never silently counted as remotely verified.
    code=f"""import pathlib,json,hashlib
old=pathlib.Path({REMOTE!r});current=pathlib.Path({remote!r});path=current/'old-snapshot.json'
if {check!r}:
 records=json.load(path.open())
 for n,d in records['present'].items():assert hashlib.file_digest((old/n).open('rb'),'sha256').hexdigest()==d,n
 print(json.dumps({{'historical_remote_files_unchanged':len(records['present']),'missing_local_only':len(records['missing'])}}))
else:
 expected=json.load((current/'results/robust_roads/historical_reference.json').open());records={{'present':{{}},'missing':[]}}
 for n,d in expected.items():
  p=old/n
  if not p.exists():records['missing'].append(n);continue
  actual=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
  administrative=(n=='results/distinct_roads/implementation_verification.json' and actual=='e6adb5647d374742eba7deedd4e3159339c43ceb1b77c3c77e9af4344e702c0d')
  assert actual==d or administrative,n
  records['present'][n]=actual
 assert records['present'],'No historical files found; wrong remote project path?'
 path.write_text(json.dumps(records))
 print(json.dumps({{'historical_remote_files_checked':len(records['present']),'missing_local_only':len(records['missing'])}}))
"""
    print(command(client,'/common/system/venv/python313/bin/python -c '+shlex.quote(code),timeout=600),flush=True)


def download(client,sftp,remote,job):
    path=remote+'/work/robust_roads/runs/artifacts.json'
    with sftp.open(path,'r') as f:manifest=json.loads(f.read())
    dest=WORK/'rutgers'/job;dest.mkdir(parents=True,exist_ok=True)
    for name,digest in manifest.items():
        safe_artifact(name);local=dest/Path(*PurePosixPath(name).parts[3:]);local.parent.mkdir(parents=True,exist_ok=True)
        if not local.exists() or sha(local)!=digest:sftp.get(remote+'/'+name,str(local))
        assert sha(local)==digest,name
    save(dest/'artifacts.json',manifest);verify_history();old_snapshot(client,remote,True)
    print('EXPLORATORY TRAINING DOWNLOADED AND HASH VERIFIED. NO NEW EVENT TEST HAS BEEN RUN.',flush=True)


def run(resume=False,retry=False):
    archive=None if resume or retry else prepare()
    client=paramiko.SSHClient();client.load_host_keys(str(Path.home()/'.ssh/known_hosts'));client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password=getpass.getpass('Rutgers password (input hidden): ')
    try:
        client.connect('ilab1.cs.rutgers.edu',username='aks291',password=password,allow_agent=False,look_for_keys=False,timeout=30,auth_timeout=90)
        del password;client.get_transport().set_keepalive(30);sftp=client.open_sftp()
        if resume or retry:
            receipt=read(RECEIPT);remote=receipt['remote'];job=receipt.get('job')
            assert re.fullmatch(re.escape(REMOTE)+r'/experiments/robust-ai-[a-f0-9]{16}',remote)
            assert receipt['protocol_sha256']==sha(GPU/'protocol.json')
            verify_upload(client,remote);old_snapshot(client,remote,True)
            if not job:
                text=command(client,'cat '+shlex.quote(remote+'/submission-receipt.txt'))
                if not (retry and explicitly_rejected(text)):
                    job=parse_job(text);receipt['job']=job;save(RECEIPT,receipt)
            if retry and job:
                state=command(client,f'sacct -j {job} -X -n -o State%40,ExitCode').split()
                assert state and state[0].rstrip('+') in ['FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED'],'Only retry a final failed job; running jobs are preserved'
                old=read(RECEIPT);save(WORK/f'gpu-attempt-{job}.json',old);job=None
        else:
            assert not RECEIPT.exists(),'Submission already exists. Use --resume; no duplicate job submitted.'
            key=sha(GPU/'protocol.json')[:16];remote=REMOTE+'/experiments/robust-ai-'+key;job=None
            command(client,'mkdir -p '+shlex.quote(REMOTE+'/experiments')+' && mkdir '+shlex.quote(remote))
            sftp.put(str(archive),remote+'/upload.tar.gz')
            assert command(client,'sha256sum '+shlex.quote(remote+'/upload.tar.gz')).split()[0]==sha(archive)
            command(client,'cd '+shlex.quote(remote)+' && tar -xzf upload.tar.gz && mkdir -p logs')
            verify_upload(client,remote);old_snapshot(client,remote)
        if not job:
            receipt={'remote':remote,'job':None,'protocol_sha256':sha(GPU/'protocol.json'),'state':'SUBMISSION_ATTEMPT'};save(RECEIPT,receipt)
            receipt_name=remote+'/submission-receipt.txt'
            output=command(client,'cd '+shlex.quote(remote)+' && sbatch --parsable --chdir='+shlex.quote(remote)+' robust_gpu_ilab.sbatch > '+shlex.quote(receipt_name)+' 2>&1; cat '+shlex.quote(receipt_name))
            print('SLURM RESPONSE:\n'+output,flush=True);job=parse_job(output)
            receipt['job']=job;receipt['state']='SUBMITTED';save(RECEIPT,receipt)
        print(json.dumps({'job':job,'remote':remote,'state':'MONITORING_EXPLORATORY_TRAINING'}),flush=True)
        seen=0
        while True:
            state=command(client,f'sacct -j {job} -X -n -o State%40,ExitCode')
            log=command(client,'tail -n +1 '+shlex.quote(remote+'/logs/robust-'+job+'.log')+' 2>/dev/null || true')
            if len(log)<seen:seen=0
            if len(log)>seen:print(log[seen:],flush=True);seen=len(log)
            print(json.dumps({'job':job,'state':state}),flush=True)
            record=read(RECEIPT);record['state']=state;save(RECEIPT,record)
            if state.startswith('COMPLETED'):
                assert state.split()[-1]=='0:0';download(client,sftp,remote,job);break
            if state.split() and state.split()[0].rstrip('+') in ['FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL','PREEMPTED']:
                raise RuntimeError('GPU job failed; data/checkpoints preserved. Inspect log, then --retry-failed if appropriate. '+state)
            time.sleep(20)
    finally:client.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();group=p.add_mutually_exclusive_group();group.add_argument('--prepare',action='store_true');group.add_argument('--submit',action='store_true');group.add_argument('--resume',action='store_true');group.add_argument('--retry-failed',action='store_true');a=p.parse_args()
    if a.submit or a.resume or a.retry_failed:run(a.resume,a.retry_failed)
    else:prepare()
