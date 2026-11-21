"""Pre-submission checks; only training-event images are used for optimizer smoke tests."""
import copy
import inspect
from pathlib import Path
import tempfile
import subprocess
import py_compile
import shutil
import io
import json
import hashlib
import urllib.error
from unittest.mock import patch

import numpy as np
from PIL import Image
from affine import Affine
from rasterio.features import rasterize
from shapely.geometry import LineString,Polygon
from shapely.strtree import STRtree
import torch

from matched_common import ROOT,SPEC,WORK,read,save,sha,rows,protocol,historical,histogram,metrics,choose_threshold,epoch_key,write_rows,historical_digest_ok,REMOTE_ADMIN_VERSIONS
from matched_data import palette_target,scene_affine,original_road_target,download_range,download_jiujiang,data_retry_reason
from matched_model import RoadPixels,road_loss
from matched_test import road_target,probabilities
from matched_train import Cache,train_one,state_hash,family_selection
from analyze_matched import measured,counts,threshold_from_hist
from rutgers_matched import parse_submission,validate_member,validate_data_retry,read_submission,save_submission,REMOTE_WORK,validate_test_retry,retry_test,recover_submission,dependency_argument


def rejected(fn):
    try:fn()
    except (AssertionError,RuntimeError):return
    raise AssertionError('Invalid input accepted')


def run():
    before=historical();p=protocol();checks={};torch.set_num_threads(2)
    for c in [(2,3,4,5),(0,0,3,7),(0,0,0,5),(20,0,0,10)]:
        a=metrics(*c);b=measured(dict(zip(['tp','fp','fn','tn'],c)))
        for k in b:assert a[k]==b[k]
    truth=np.array([[0,1,255,1,0]],np.uint8);probs=np.array([[.1,.9,.99,.4,.6]])
    h=histogram(probs,truth);assert h.sum()==4
    chosen=choose_threshold({'a':h,'b':h});ind=threshold_from_hist({'a':h,'b':h})
    assert chosen['threshold_bin']==ind[1] and chosen['minimum_event_recall']>=.5
    assert metrics(0,0,3,5)['precision'] is None
    assert epoch_key(chosen)==epoch_key({**chosen,'epoch':99})
    packed=np.packbits(np.array([1,0,1,0,0],bool),bitorder='little')
    bits=np.unpackbits(packed,bitorder='little')[:5].astype(bool)
    assert counts(bits,np.array([1,1,0,0,0],bool))=={'tp':1,'fp':1,'fn':1,'tn':2}
    assert parse_submission('Login banner\n1362440;cluster\n')=='1362440'
    rejected(lambda:parse_submission('123\n124'));rejected(lambda:parse_submission('sbatch: error'))
    assert recover_submission('sbatch.real: error: Batch job submission failed: Job dependency problem\n') is None
    assert recover_submission('Submitted batch job 123')=='123'
    rejected(lambda:recover_submission('123\n124'))
    rejected(lambda:recover_submission('unknown submission failure'))
    assert dependency_argument('123','COMPLETED 0:0')==''
    assert dependency_argument('123','RUNNING 0:0')=='--dependency=afterok:123 '
    assert dependency_argument('123','PENDING 0:0')=='--dependency=afterok:123 '
    rejected(lambda:dependency_argument('123','FAILED 1:0'))
    rejected(lambda:dependency_argument('123','COMPLETED 1:0'))
    rejected(lambda:validate_member('work/matched_roads/../evil','123'))
    assert validate_member('work/matched_roads/runs/123/tuned-2026/best.pt','123')==Path('runs/tuned-2026/best.pt')
    checks['metrics_thresholds_bitpacking_and_submission_recovery']=True
    admin='results/distinct_roads/implementation_verification.json';original=REMOTE_ADMIN_VERSIONS[admin]
    canonical=read(SPEC/'historical_reference.json')[admin]
    assert historical_digest_ok(admin,original,canonical,False)
    assert not historical_digest_ok(admin,original,canonical,True)
    assert not historical_digest_ok('results/old/metrics.json',original,canonical,False)
    assert not historical_digest_ok(admin,'unknown',canonical,False)
    validate_data_retry({'data':'FAILED 1:0','train':'CANCELLED 0:0','test':'PENDING 0:0'})
    validate_data_retry({'data':'FAILED 1:0','train':'CANCELLED+ 0:0','test':'CANCELLED by 1905238501 0:0'})
    rejected(lambda:validate_data_retry({'data':'RUNNING 0:0','train':'PENDING 0:0','test':'PENDING 0:0'}))
    rejected(lambda:validate_data_retry({'data':'FAILED 1:0','train':'COMPLETED 0:0','test':'PENDING 0:0'}))
    rejected(lambda:validate_data_retry({'data':'FAILED 1:0','train':'RUNNING 0:0','test':'PENDING 0:0'}))
    rejected(lambda:validate_data_retry({'data':'FAILED 1:0','train':'','test':'PENDING 0:0'}))
    class MockSFTP:
        def __init__(self):self.files={}
        def open(self,name,mode):
            owner=self
            if 'r' in mode and name not in self.files:raise FileNotFoundError(name)
            class Handle(io.BytesIO):
                def write(self,payload):return super().write(payload.encode() if isinstance(payload,str) else payload)
                def close(self):
                    if 'w' in mode:owner.files[name]=self.getvalue()
                    super().close()
            return Handle(self.files.get(name,b''))
        def posix_rename(self,source,destination):self.files[destination]=self.files.pop(source)
        def put(self,source,destination):self.files[destination]=Path(source).read_bytes()
    sftp=MockSFTP();old={'data':'123','train':'124','test':'125'}
    sftp.files[REMOTE_WORK+'/submission.json']=json.dumps(old).encode()
    assert read_submission(sftp)==(old,'')
    save_submission(sftp,{},'attempts/retry-123');assert read_submission(sftp)==({},'attempts/retry-123')
    save_submission(sftp,{'data':'126'},'attempts/retry-123')
    assert read_submission(sftp)==({'data':'126'},'attempts/retry-123')
    checks['exact_archived_admin_version_only_and_failed_preflight_retry_guards']=True
    assert data_retry_reason('download_jiujiang HTTP Error 504: Gateway Time-out')=='jiujiang_gateway_timeout'
    rejected(lambda:data_retry_reason('model training failed'))
    with tempfile.TemporaryDirectory(prefix='matched-download-test-') as scratch:
        raw=Path(scratch);parts=raw/'download_parts';parts.mkdir()
        blob=b'fixture-data'*800000;size=len(blob);cached=blob[:8*1024**2]
        (parts/'00000.part').write_bytes(cached);save(parts/'00000.json',{'sha256':sha(parts/'00000.part')})
        calls=[]
        class Response(io.BytesIO):
            status=206
            def __init__(self,start,end):
                super().__init__(blob[start:end+1]);self.headers={'Content-Range':f'bytes {start}-{end}/{size}'}
        def open_range(request,timeout):
            start,end=map(int,request.get_header('Range').removeprefix('bytes=').split('-'));calls.append((start,end))
            if len(calls)==1:raise urllib.error.HTTPError(request.full_url,504,'Gateway Time-out',{},None)
            assert start>=8*1024**2 and end-start+1<=1024**2
            return Response(start,end)
        fixture={'jiujiang':{'url':'https://example.invalid/test','archive':{'size':size,'md5':hashlib.md5(blob).hexdigest()}}}
        with patch('matched_data.RAW',raw),patch('matched_data.protocol',return_value=fixture),patch('matched_data.urllib.request.urlopen',side_effect=open_range),patch('matched_data.time.sleep'):
            result=download_jiujiang();assert result.read_bytes()==blob and len(calls)==3
            previous=len(calls);assert download_jiujiang()==result and len(calls)==previous
        def denied(request,timeout):raise urllib.error.HTTPError(request.full_url,403,'Forbidden',{},None)
        try:download_range('https://example.invalid/test',0,1,2,opener=denied,sleep=lambda _:None)
        except urllib.error.HTTPError as error:assert error.code==403
        else:raise AssertionError('Authorization failure incorrectly accepted')
    checks['gateway_504_retries_small_ranges_existing_chunk_resume_and_final_archive_checksum']=True
    test_states={'data':'COMPLETED 0:0','train':'COMPLETED 0:0','test':'FAILED 1:0'}
    test_log='matched_test.py prepare download HTTP Error 429: Too Many Requests'
    validate_test_retry(test_states,test_log)
    rejected(lambda:validate_test_retry({**test_states,'train':'RUNNING 0:0'},test_log))
    rejected(lambda:validate_test_retry({**test_states,'test':'COMPLETED 0:0'},test_log))
    rejected(lambda:validate_test_retry(test_states,'unrecognized evaluation failure'))
    save_submission(sftp,{'data':'123','train':'124'},'attempts/test-retry-125')
    assert read_submission(sftp)==({'data':'123','train':'124'},'attempts/test-retry-125')
    from matched_test import download as test_download
    with tempfile.TemporaryDirectory(prefix='matched-test-http-fixture-') as scratch:
        payload=b'synthetic transport fixture; no event imagery';record={'path':'fixture.png','size':len(payload),'lfs':{'oid':hashlib.sha256(payload).hexdigest()}}
        attempts=[];delays=[]
        def limited(url,timeout):
            attempts.append(url)
            if len(attempts)==1:raise urllib.error.HTTPError(url,429,'Too Many Requests',{'Retry-After':'181'},None)
            return io.BytesIO(payload)
        with patch('matched_test.RAW',Path(scratch)),patch('matched_test.urllib.request.urlopen',side_effect=limited),patch('matched_test.time.sleep',side_effect=delays.append):
            output=test_download(record,{'dataset':'fixture','revision':'frozen'})
            assert output.read_bytes()==payload and len(attempts)==2 and delays==[181,2]
            assert test_download(record,{'dataset':'fixture','revision':'frozen'})==output and len(attempts)==2
    checks['test_only_recovery_guards_and_http429_retryafter_verified_cache_reuse']=True
    with tempfile.TemporaryDirectory(prefix='matched-retry-test-') as scratch:
        sftp=MockSFTP();old={'data':'999001','train':'999002','test':'999003'};directory='attempts/retry-999000'
        save_submission(sftp,old,directory)
        sftp.files[REMOTE_WORK+'/'+directory+'/submission-test.txt']=b'999003\n'
        sftp.files[REMOTE_WORK+'/upload_manifest.json']=b'{}'
        archive=Path(scratch)/'upload.tar.gz';archive.write_bytes(b'transport fixture')
        snapshot=json.dumps({'selected':'fixed','family':'fixed','checkpoints':['fixed']});commands=[]
        def remote(client,code,timeout=120):
            commands.append(code)
            if 'sacct -j' in code:return 'FAILED 1:0' if '999003' in code else 'COMPLETED 0:0'
            if 'tail -n' in code:return test_log
            if 'from matched_common import WORK,ROOT' in code:return snapshot
            if code.startswith('sha256sum'):return sha(archive)+' upload.tar.gz'
            return ''
        with patch('rutgers_matched.command',side_effect=remote):jobs,directory=retry_test(None,sftp,archive)
        assert jobs=={'data':'999001','train':'999002'} and directory=='attempts/test-retry-999003'
        assert read_submission(sftp)==(jobs,directory)
        assert sftp.files[REMOTE_WORK+'/attempts/failed-test-999003/submission-test.txt']==b'999003\n'
        assert sum('from matched_common import WORK,ROOT' in c for c in commands)==2
        assert not any('scancel' in c or 'sbatch' in c for c in commands)
    checks['test_recovery_preserves_training_ids_archives_correct_attempt_and_checks_snapshot_twice']=True

    palette=np.array(p['jiujiang']['all_rgb_colors'],np.uint8)[None]
    target=palette_target(palette)
    assert np.sum(target==0)==np.sum(target==1)==1
    assert np.array_equal(road_target(np.array([[0,3,4,11]],np.uint8)),[[255,0,1,255]])
    rejected(lambda:road_target(np.zeros((2,2,3),np.uint8)))
    checks['explicit_publisher_palette_and_ignore_semantics']=True

    # Validate a real previously cached road mask without fitting on validation imagery.
    scene='0827-B-02';data=[r for r in rows(WORK/'source_validation.jsonl') if r['scene']==scene]
    refs=read(SPEC/'crasar_sources.json')['scenes'][scene]
    affine,error=scene_affine(read(ROOT/refs['labels']['path']),np.asarray(read(ROOT/refs['alignment']['path'])),data)
    checked=0
    for r in data:
        for c in r['crops']:
            if c['valid_fraction']!=1 or not (ROOT/c['mask']).exists():continue
            left,top=c['window'];grid=Affine(.3,0,affine.c+left*.3,0,-.3,affine.f-top*.3)
            expected=rasterize([(LineString(r['geometry_metric']).buffer(4),1)],out_shape=(128,128),transform=grid,dtype='uint8')>0
            with Image.open(ROOT/c['mask']) as f:assert np.array_equal(np.array(f)>0,expected)
            checked+=1
            if checked>=32:break
        if checked>=32:break
    assert checked==32
    mask=np.ones((128,128),bool);grid=Affine(1,0,0,0,-1,128)
    polygons=[Polygon([(0,0),(64,0),(64,128),(0,128)]),Polygon([(96,0),(128,0),(128,128),(96,128)])]
    y=original_road_target(mask,grid,polygons,['Partial Flooding','Debris'],STRtree(polygons))
    assert (y[:,:64]==1).all() and (y[:,64:96]==0).all() and (y[:,96:]==255).all()
    checks['native_crasar_grid_masks_checked']=checked;checks['native_affine_residual_m']=error

    assert list(inspect.signature(RoadPixels.forward).parameters)==['self','rgb']
    for tuned in [False,True]:
        model=RoadPixels(tuned,pretrained=False).train();initial={k:v.clone() for k,v in model.state_dict().items()}
        logits=model(torch.randn(2,3,256,256));assert logits.shape==(2,256,256)
        y=torch.full((2,256,256),255,dtype=torch.uint8);y[:,100:150,100:150]=1;y[:,20:50,20:50]=0
        loss=road_loss(logits,y);loss.backward()
        assert all(v.grad is None for b in model.encoder[:10] for v in b.parameters())
        assert any(v.grad is not None and v.grad.abs().sum()>0 for v in model.decoder.parameters())
        if tuned:assert any(v.grad is not None and v.grad.abs().sum()>0 for b in model.encoder[-3:] for v in b.parameters())
        else:assert all(v.grad is None for v in model.encoder.parameters())
        assert all(torch.equal(initial[k],v) for k,v in model.state_dict().items() if 'running_' in k or 'num_batches_tracked' in k)
        z=torch.randn(1,8,8,requires_grad=True);t=torch.full((1,8,8),255,dtype=torch.uint8);t[:,2:4,2:4]=1
        road_loss(z,t).backward();assert (z.grad[t==255]==0).all()
    checks['rgb_only_forward_gradients_ignored_pixels_and_frozen_batchnorm']=True

    # Functional train/checkpoint/inference test: ALL inputs are from the Jiujiang TRAIN event.
    # Toy validation is for implementation testing only, never Ian/Laura or Francine.
    examples=read(SPEC/'training_qa_inputs.json')['examples'];assert not (WORK/'test.jsonl').exists()
    base=WORK/'smoke';base.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='training-only-',dir=base) as scratch:
        scratch=Path(scratch);data=[]
        positive=next(r for r in examples if r['positive_pixels']>1000)
        negatives=[r for r in examples if not r['positive_pixels']][:2]
        for split in ['train','toy_validation']:
            for cls,r in enumerate([negatives[split!='train'],positive]):
                assert sha(ROOT/r['image'])==r['image_sha256'] and sha(ROOT/r['labels'])==r['labels_sha256']
                with Image.open(ROOT/r['image']) as f:rgb=np.array(f.convert('RGB'))
                with Image.open(ROOT/r['labels']) as f:label=palette_target(np.array(f.convert('RGB')))
                if cls:
                    # Disjoint halves of one TRAINING image, solely a software test.
                    left=0 if split=='train' else 256;rgb=rgb[:,left:left+256];label=label[:,left:left+256]
                size=256 if split=='train' else 128
                image=scratch/f'{split}-{cls}-image.png';target=scratch/f'{split}-{cls}-target.png'
                Image.fromarray(rgb).resize((256,256)).save(image)
                Image.fromarray(label).resize((size,size),Image.Resampling.NEAREST).save(target)
                data.append({'id':f'{split}-{cls}','event':'Jiujiang training software fixture','source_group':f'fixture-{cls}',
                    'image':image.relative_to(ROOT).as_posix(),'target':target.relative_to(ROOT).as_posix(),
                    'image_sha256':sha(image),'target_sha256':sha(target),'positive_pixels':int((np.array(Image.open(target))==1).sum())})
        train=data[:2];val=data[2:];assert train[1]['positive_pixels'] and val[1]['positive_pixels']
        paths={'train':scratch/'train.jsonl','validation':scratch/'validation.jsonl'}
        write_rows(paths['train'],train);write_rows(paths['validation'],val)
        cache=Cache(data,torch.device('cpu'));settings=copy.deepcopy(p);settings.update(epochs=1,steps_per_epoch=1,batch_size=2)
        init=[]
        for method in ['frozen','tuned']:
            folder=scratch/method;train_one(method,2026,train,val,cache,folder,settings,paths)
            ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
            assert ck['epoch']==1 and ck['config']['train_sha256']==sha(paths['train'])
            init.append((ck['config']['initial_encoder_sha256'],ck['config']['initial_decoder_sha256']))
            reloaded=RoadPixels(method=='tuned',pretrained=False).eval();reloaded.load_state_dict(ck['state'])
            if method=='frozen':assert state_hash(reloaded.encoder.state_dict())==init[-1][0]
            assert state_hash(reloaded.decoder.state_dict())!=init[-1][1]
            # Four-tile restoration exercises the actual test inference code, using TRAIN RGB only.
            rgb=np.array(Image.open(ROOT/positive['image']).convert('RGB').resize((1024,1024)))
            restored=probabilities(reloaded,rgb);assert restored.shape==(1024,1024) and np.isfinite(restored).all()
        assert init[0]==init[1]
    checks['two_complete_train_validation_checkpoint_reload_tile_inference_smokes']=True
    checks['smoke_inputs_only_jiujiang_training_event']=True
    assert not (WORK/'train.jsonl').exists() and not (WORK/'test.jsonl').exists()
    # All publisher PNG objects are LFS, as required by the independent downloaded-source audit.
    assert all('lfs' in r[k] for r in read(SPEC/'fwisd_files.json')['pairs'] for k in ['image','labels'])
    for name in ['matched_data_ilab.sbatch','matched_train_ilab.sbatch','matched_test_ilab.sbatch']:
        text=(ROOT/name).read_text();assert '--cpus-per-task' not in text and 'set -euo pipefail' in text
        shell=shutil.which('bash') or 'C:/Program Files/Git/bin/bash.exe'
        subprocess.run([shell,'-n',str(ROOT/name)],check=True)
    assert historical()==before
    checks['historical_result_and_checkpoint_hashes_unchanged']=before
    code=['matched_common.py','matched_model.py','matched_data.py','matched_train.py','matched_test.py','matched_runtime.py',
          'matched_data_ilab.sbatch','matched_train_ilab.sbatch','matched_test_ilab.sbatch','analyze_matched.py','rutgers_matched.py',
          'test_matched.py','matched_sources.py','matched_register.py','matched_qa.py']
    for name in code:
        if name.endswith('.py'):py_compile.compile(str(ROOT/name),doraise=True)
    checks['all_python_compilation_and_three_bash_syntax_checks']=True
    save(SPEC/'implementation_verification.json',{'passed':True,'checks':checks,'source_sha256':{n:sha(ROOT/n) for n in code},
        'local_verification_only':True,'heldout_images_loaded_by_verification':False,'scientific_validation_used_in_optimizer_smoke':False})
    print('MATCHED IMPLEMENTATION VERIFIED; THESE CHECKS DO NOT PERFORM SCIENTIFIC GPU TRAINING OR HELD-OUT INFERENCE')


if __name__=='__main__':run()
