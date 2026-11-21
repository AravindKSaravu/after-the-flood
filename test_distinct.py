"""Meaningful goal/gradient/cache checks before any Rutgers submission."""
import json
from pathlib import Path
import subprocess
import shutil
import time

import numpy as np
import torch

from distinct_common import ROOT,WORK,SPEC,read,rows,sha,save,protocol,historical,distinct_queue,ParentMatcher,cache_path
from distinct_train import Cache,losses,pool_logits,sample_batch,sampler_groups,train_one
from multievent_train import RoadFocused


def main():
    p=protocol();torch.set_num_threads(4)
    from rutgers_distinct import parse_submission,parse_recovery,check_empty_recovery,rejected_cpu_submission,scheduler_script_bytes,REMOTE
    assert parse_submission('Slurm site notice\n1359000;ilab\n')=='1359000'
    assert parse_submission('Submitted batch job 1359001\n')=='1359001'
    for response in ['site notice only','1359000\n1359001']:
        try:parse_submission(response)
        except RuntimeError:pass
        else:raise AssertionError('Ambiguous/missing submission must fail without resubmitting')
    accounting=f'1359000|flood-distinct-data|{REMOTE}|COMPLETED|0:0\n'
    assert parse_recovery(accounting)=={'data':'1359000'}
    assert parse_recovery('1358081|flood-data-v2|'+REMOTE+'|COMPLETED|0:0',allow_empty=True)=={}
    check_empty_recovery('', ['submission.lock','upload_manifest.json'], ['expansion-data-1358081.log'])
    rejection='sbatch.real: error: Job rejected: Please do not specify the number of CPUs. There is actually no limit.\nsbatch.real: error: Batch job submission failed: Unspecified error'
    assert rejected_cpu_submission(rejection)
    assert not rejected_cpu_submission(rejection+'\n1359000')
    check_empty_recovery('',['submission-data.txt'],[],{'submission-data.txt':rejection})
    for script in ROOT.glob('distinct_*_ilab.sbatch'):
        current=script.read_bytes();assert b'\r' not in current
        original=current.replace(b'#!/bin/bash -l\n',b'#!/bin/bash -l\n#SBATCH --cpus-per-task=4\n',1)
        assert scheduler_script_bytes(original,current)==current
        try:scheduler_script_bytes(original+b'echo unexpected\n',current)
        except AssertionError:pass
        else:raise AssertionError('Scheduler repair must reject unrelated source changes')
    for queue,files,logs in [(f'1359000|flood-distinct-data|{REMOTE}|PENDING',[],[]),
                             ('',['train.jsonl'],[]),('',['submission-data.txt'],[]),
                             ('',[],['distinct-data-1359000.log']),('unexpected response',[],[])]:
        try:check_empty_recovery(queue,files,logs)
        except AssertionError:pass
        else:raise AssertionError('Existing or uncertain submission must prevent a fresh job')
    for response in ['',accounting+accounting,accounting+f'1359002|flood-distinct-test|{REMOTE}|PENDING|0:0']:
        try:parse_recovery(response)
        except AssertionError:pass
        else:raise AssertionError('Ambiguous/empty/broken dependency recovery must refuse submissions')
    logits=torch.tensor([[4.,-4.,-4.,-4.],[-2.,999.,999.,999.]],requires_grad=True)
    valid=torch.tensor([[1,1,1,1],[1,0,0,0]],dtype=torch.bool)
    assert pool_logits(logits,valid,'mean_bce').tolist()==[-2.,-2.]
    assert pool_logits(logits,valid,'top2_rank').tolist()==[0.,-2.]
    loss,_=losses(logits,valid,torch.tensor([[1.,0.,0.,0.],[0.,-1.,-1.,-1.]]),torch.tensor([1.,0.]),'top2_rank')
    loss.backward();assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad[1,1:],torch.zeros(3))
    synthetic=[{'segment_id':str(i),'parent_id':parent,'event':'E','label':label,'score':5-i}
               for i,(parent,label) in enumerate([('A',0),('A',1),('B',1),('B',1),('C',0)])]
    queue=distinct_queue(synthetic,3)
    assert [r['parent_id'] for r in queue]==['A','B','C']
    assert sum(r['label'] for r in queue)==1,'Do not credit a suppressed positive elsewhere on roadA'
    osm={'elements':[{'id':10,'tags':{'highway':'residential'},'geometry':[{'lon':-81.,'lat':26.},{'lon':-81.001,'lat':26.}]}]}
    road={'id':'R','EPSG:4326':[{'lon':-81.0001,'lat':26.},{'lon':-81.0008,'lat':26.}]}
    matcher=ParentMatcher(osm,32617);assert matcher.match(road)[0]['parent_id']=='OSM:10'
    road['label']='arbitrary changed label';assert matcher.match(road)[0]['parent_id']=='OSM:10'
    osm['elements'].append({**osm['elements'][0],'id':11});assert ParentMatcher(osm,32617).match(road)[1]=='ambiguous'
    assert cache_path('work/event_expansion','../multievent/germany/x.png')=='work/multievent/germany/x.png'
    try:cache_path('work/event_expansion','../../../outside.png')
    except AssertionError:pass
    else:raise AssertionError('Cache traversal guard failed')
    train=rows(WORK/'train.jsonl');groups=sampler_groups(train)
    fake=type('Indexes',(),{'indices':{r['segment_id']:list(range(1,len(r['crops'])+1)) for r in train}})()
    import random
    for seed in range(20):
        ids,v,local,y,event=sample_batch(groups,fake,random.Random(seed))
        assert len(ids)==16 and sum(y)==8 and all(any(b) for b in v)
        for target,known in zip(y,local):
            if target and any(t>=0 for t in known):assert 1 in known
    germany=[r for r in train if r['scene']=='Germany-west']
    selected=[next(r for r in germany if r['label']==label) for label in [0,1]]
    selected=[{**r,'crops':r['crops'][:2]} for r in selected]
    cache=Cache(selected,torch.device('cpu'),read(SPEC/'cache_reference.json'))
    model=RoadFocused(True,pretrained=False)
    ck=torch.load(ROOT/p['baselines']['expanded_road_2026']['path'],map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model']);model.train()
    first=next(model.encoder[0].parameters());before=first.detach().clone()
    frozen_bn=[m.running_mean.clone() for m in model.encoder.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    ids=[cache.indices[r['segment_id']][0] for r in selected];x,m=cache.batch(ids)
    value=model(x,m).view(2,1);valid=torch.ones((2,1),dtype=torch.bool)
    loss,_=losses(value,valid,torch.full((2,1),-1.),torch.tensor([r['label'] for r in selected],dtype=torch.float32),'top2_rank')
    loss.backward();assert first.grad is None
    assert next(model.encoder[-1].parameters()).grad.abs().sum()>0
    assert model.head[0].weight.grad.abs().sum()>0
    optimizer=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-5);optimizer.step()
    assert torch.equal(first,before)
    after_bn=[m.running_mean for m in model.encoder.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    assert all(torch.equal(a,b) for a,b in zip(frozen_bn,after_bn))
    model.eval();state=WORK/'smoke-checkpoint.pt';torch.save(model.state_dict(),state)
    restored=RoadFocused(True,pretrained=False).eval();restored.load_state_dict(torch.load(state,weights_only=True))
    with torch.inference_mode():assert torch.equal(model(x,m),restored(x,m))
    # Complete train/validate/checkpoint paths use only Germany's TRAIN partition.
    positive=[];negative=[];seen=set()
    for r in germany:
        if r['parent_id'] in seen:continue
        (positive if r['label'] else negative).append(r);seen.add(r['parent_id'])
    small_train=positive[:8]+negative[:8];small_val=positive[8:16]+negative[8:20]
    assert not {r['parent_id'] for r in small_train}&{r['parent_id'] for r in small_val}
    small_train=[{**r,'crops':r['crops'][:1]} for r in small_train]
    small_val=[{**r,'crops':r['crops'][:1]} for r in small_val]
    small_cache=Cache(small_train+small_val,torch.device('cpu'),read(SPEC/'cache_reference.json'))
    staged=WORK/'baselines/expanded_road_2026.pt';staged.parent.mkdir(exist_ok=True)
    if not staged.exists():shutil.copyfile(ROOT/p['baselines']['expanded_road_2026']['path'],staged)
    assert sha(staged)==p['baselines']['expanded_road_2026']['sha256']
    smoke=WORK/'smoke-integration'/str(time.time_ns())
    settings={**p,'epochs':1,'patience':1,'steps_per_epoch':1}
    for method in p['methods']:
        output=smoke/method
        train_one(method,2026,small_train,small_val,small_cache,output,settings)
        check=torch.load(output/'best.pt',map_location='cpu',weights_only=True)
        assert check['epoch']==1 and check['config']['method']==method
    bash=Path('C:/Program Files/Git/bin/bash.exe')
    for script in ROOT.glob('distinct_*_ilab.sbatch'):
        assert subprocess.run([str(bash),'-n',str(script)],capture_output=True).returncode==0,script
    protected=historical(local=True)
    names=['distinct_common.py','distinct_inventory.py','distinct_data.py','distinct_train.py','distinct_porto.py',
           'distinct_evaluate.py','distinct_runtime.py','distinct_data_ilab.sbatch','distinct_train_ilab.sbatch','distinct_test_ilab.sbatch',
           'analyze_distinct.py','rutgers_distinct.py','test_distinct.py']
    verification={'passed':True,'real_Germany_training_crop_forward_backward_and_reload':True,
                  'earlier_encoder_and_batchnorm_frozen':True,'distinct_location_label_contract':True,
                  'source_parent_matching_label_independent':True,'ambiguous_matches_rejected':True,
                  'localized_pooling_and_padded_gradients':True,'parent_balanced_sampling':True,
                  'historical_results_unchanged':protected,'source_sha256':{n:sha(ROOT/n) for n in names},
                  'all_three_train_validate_checkpoint_paths_on_train_partition_only':True,
                  'GPU_training_performed':False,'test_inference_performed':False}
    save(SPEC/'implementation_verification.json',verification)
    print(json.dumps(verification),flush=True)


if __name__=='__main__':main()
