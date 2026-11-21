"""Nine matched GPU runs selected for distinct-source-road precision, never test scores."""
import argparse
from collections import defaultdict
import io
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from distinct_common import ROOT,WORK,SPEC,read,rows,save,sha,protocol,event_metrics
from multievent_train import RoadFocused


def pool_logits(logits,valid,method):
    if method=='mean_bce':
        return (logits*valid).sum(1)/valid.sum(1).clamp_min(1)
    values=logits.masked_fill(~valid,-torch.inf).topk(min(2,logits.shape[1]),dim=1).values
    finite=torch.isfinite(values)
    return values.masked_fill(~finite,0).sum(1)/finite.sum(1).clamp_min(1)


def losses(crop_logits,valid,local_labels,targets,method):
    pooled=pool_logits(crop_logits,valid,method)
    bag=F.binary_cross_entropy_with_logits(pooled,targets)
    known=valid & (local_labels>=0)
    pixel=F.binary_cross_entropy_with_logits(crop_logits,local_labels.clamp_min(0),reduction='none')
    local=(pixel*known).sum()/known.sum().clamp_min(1)
    ranking=pooled.sum()*0
    if method=='top2_rank':
        positive=pooled[targets==1];negative=pooled[targets==0]
        if len(positive) and len(negative):
            negative=negative.topk(min(4,len(negative))).values
            ranking=F.softplus(negative[None]-positive[:,None]+1).mean()
    return bag+.5*local+.25*ranking,{'bag':float(bag.detach()),'local':float(local.detach()),'ranking':float(ranking.detach())}


class Cache:
    """One lossless uint8 cache across all runs; never includes test observations."""
    def __init__(self,all_rows,device,reference):
        self.device=device;self.keys=[];lookup={};self.indices={}
        for r in all_rows:
            ids=[]
            for c in r['crops']:
                key=(c['image'],c['mask'])
                if key not in lookup:
                    lookup[key]=len(self.keys)+1;self.keys.append(key)
                ids.append(lookup[key])
            self.indices[r['segment_id']]=ids
        n=len(self.keys)+1;needed=n*128*128*4
        if device.type=='cuda':
            free,total=torch.cuda.mem_get_info()
            assert needed+5*1024**3<free, f'Need uint8 cache plus5GiB training headroom; cache={needed}, GPU free={free}'
        self.rgb=torch.full((n,128,128,3),128,dtype=torch.uint8,device=device)
        self.mask=torch.zeros((n,128,128),dtype=torch.uint8,device=device)
        for begin in range(0,len(self.keys),64):
            imgs=[];masks=[]
            for image,mask in self.keys[begin:begin+64]:
                payload=(ROOT/image).read_bytes();assert __import__('hashlib').sha256(payload).hexdigest()==reference[image],image
                with Image.open(io.BytesIO(payload)) as f:imgs.append(np.asarray(f.convert('RGB')))
                payload=(ROOT/mask).read_bytes();assert __import__('hashlib').sha256(payload).hexdigest()==reference[mask],mask
                with Image.open(io.BytesIO(payload)) as f:masks.append((np.asarray(f)>0).astype(np.uint8))
            end=begin+len(imgs)
            self.rgb[begin+1:end+1]=torch.from_numpy(np.stack(imgs)).to(device)
            self.mask[begin+1:end+1]=torch.from_numpy(np.stack(masks)).to(device)
            if begin%4096==0:print(json.dumps({'cache_images':end,'total':len(self.keys)}),flush=True)
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        self.required_bytes=needed

    def batch(self,ids,augmentation=None):
        ids=torch.as_tensor(ids,device=self.device,dtype=torch.long)
        x=self.rgb[ids].permute(0,3,1,2).float()/255
        mask=self.mask[ids].float()[:,None]
        if augmentation:
            turn,flip,gain=augmentation
            x=torch.rot90(x,turn,(-2,-1));mask=torch.rot90(mask,turn,(-2,-1))
            if flip:x=x.flip(-1);mask=mask.flip(-1)
            x=(x*gain).clamp(0,1)
        return (x-self.mean)/self.std,mask


def predict(model,data,cache,method):
    model.eval();examples=[(r,i) for r in data for i in cache.indices[r['segment_id']]]
    values=defaultdict(list)
    with torch.inference_mode():
        for begin in range(0,len(examples),256):
            batch=examples[begin:begin+256]
            x,m=cache.batch([i for r,i in batch]);v=model(x,m).cpu().tolist()
            for (r,_),score in zip(batch,v):values[r['segment_id']].append(score)
    output=[]
    for r in data:
        v=values[r['segment_id']]
        score=float(np.mean(v if method=='mean_bce' else sorted(v,reverse=True)[:2]))
        output.append({k:r[k] for k in ['segment_id','parent_id','event','scene','label']}|{'score':score})
    return output


def sampler_groups(data):
    groups={}
    for r in data:
        groups.setdefault(r['event'],{0:defaultdict(list),1:defaultdict(list)})[r['label']][r['parent_id']].append(r)
    assert all(len(event[0])>=8 and len(event[1])>=8 for event in groups.values())
    return groups


def sample_batch(groups,cache,rng,maximum=8):
    event=rng.choice(sorted(groups));pool=groups[event];chosen=[];seen=set()
    for label in [1,0]:
        available=sorted(set(pool[label])-seen)
        assert len(available)>=8, f'Insufficient distinct parent groups for balanced batch in {event}'
        for parent in rng.sample(available,8):
            seen.add(parent);chosen.append(rng.choice(pool[label][parent]))
    rng.shuffle(chosen)
    ids=[];valid=[];local=[];targets=[]
    for row in chosen:
        all_ids=cache.indices[row['segment_id']];n=len(all_ids)
        indices=list(range(n))
        positive=[i for i,c in enumerate(row['crops']) if c.get('crop_label')==1]
        take=[]
        if row['label'] and positive:take=[rng.choice(positive)]
        remaining=[i for i in indices if i not in take]
        take+=rng.sample(remaining,min(maximum-len(take),len(remaining)))
        ids.append([all_ids[i] for i in take]+[0]*(maximum-len(take)))
        valid.append([True]*len(take)+[False]*(maximum-len(take)))
        local.append([row['crops'][i].get('crop_label',-1) for i in take]+[-1]*(maximum-len(take)))
        targets.append(row['label'])
    assert len(seen)==16
    return ids,valid,local,targets,event


def train_one(method,seed,train,val,cache,output,p):
    output.mkdir(parents=True,exist_ok=False)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if cache.device.type=='cuda':torch.cuda.manual_seed_all(seed)
    rng=random.Random(seed)
    model=RoadFocused(True,pretrained=False).to(cache.device)
    checkpoint=torch.load(WORK/f'baselines/expanded_road_{seed}.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model']);del checkpoint
    optimizer=torch.optim.AdamW([{'params':[v for v in model.encoder.parameters() if v.requires_grad],'lr':3e-6},
                                {'params':model.head.parameters(),'lr':3e-4}],weight_decay=1e-3)
    config={'method':method,'seed':seed,'protocol_sha256':sha(SPEC/'protocol.json'),
            'train_manifest_sha256':sha(WORK/'train.jsonl'),'validation_manifest_sha256':sha(WORK/'validation.jsonl'),
            'warm_start_sha256':p['baselines'][f'expanded_road_{seed}']['sha256'],
            'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name() if cache.device.type=='cuda' else None,
            'trainable_parameters':sum(v.numel() for v in model.parameters() if v.requires_grad)}
    save(output/'config.json',config)
    groups=sampler_groups(train);history=[];best=(-1.,-1.);stale=0
    for epoch in range(1,p['epochs']+1):
        start=time.perf_counter();model.train();total=0.
        for step in range(p['steps_per_epoch']):
            ids,valid,local,targets,event=sample_batch(groups,cache,rng,p['bag_max_crops'])
            flattened=[i for bag in ids for i in bag]
            x,m=cache.batch(flattened,(rng.randrange(4),rng.random()<.5,rng.uniform(.85,1.15)))
            optimizer.zero_grad(set_to_none=True)
            logits=model(x,m).view(len(ids),-1)
            loss,_=losses(logits,torch.tensor(valid,device=cache.device),torch.tensor(local,device=cache.device,dtype=torch.float32),torch.tensor(targets,device=cache.device,dtype=torch.float32),method)
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(loss.detach())
        predictions=predict(model,val,cache,method);metrics=event_metrics(predictions)
        rec={'epoch':epoch,'loss':total/p['steps_per_epoch'],'seconds':time.perf_counter()-start,**metrics}
        history.append(rec);save(output/'history.json',history)
        print(json.dumps({'method':method,'seed':seed,**rec}),flush=True)
        key=(metrics['mean_event_distinct_precision'],metrics['mean_event_row_ap'])
        if key>best:
            best=key;stale=0
            torch.save({'model':model.state_dict(),'config':config,'epoch':epoch,'validation':metrics},output/'best.pt')
            save(output/'validation_predictions.json',predictions)
        else:stale+=1
        if stale>=p['patience']:break
    del optimizer,model
    if cache.device.type=='cuda':torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--device',default='cuda');args=parser.parse_args()
    p=protocol();assert not (WORK/'test.jsonl').exists()
    for name,digest in read(WORK/'development_lock.json').items():assert sha(WORK/name)==digest,name
    train=rows(WORK/'train.jsonl');val=rows(WORK/'validation.jsonl')
    assert {r['event'] for r in train}==set(p['train_events'])
    assert {r['event'] for r in val}==set(p['validation_events'])
    assert not {r['segment_id'] for r in train}&{r['segment_id'] for r in val}
    torch.set_num_threads(4);device=torch.device(args.device)
    cache=Cache(train+val,device,read(SPEC/'cache_reference.json'))
    save(WORK/'gpu_cache.json',{'images':len(cache.keys),'bytes':cache.required_bytes,'events':sorted({r['event'] for r in train+val}),
                              'test_loaded':False,'device':str(device)})
    run=Path(args.output);run.mkdir(parents=True,exist_ok=False)
    selected={};family={}
    for seed in p['seeds']:
        for method in p['methods']:
            out=run/f'{method}-{seed}';train_one(method,seed,train,val,cache,out,p)
            ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
            selected[f'{method}_{seed}']={'path':(out/'best.pt').resolve().relative_to(ROOT).as_posix(),'sha256':sha(out/'best.pt'),
                                         'epoch':ck['epoch'],'validation':ck['validation']}
    for method in p['methods']:
        members=[selected[f'{method}_{s}']['validation'] for s in p['seeds']]
        family[method]={'mean_event_distinct_precision':float(np.mean([v['mean_event_distinct_precision'] for v in members])),
                        'mean_event_row_ap':float(np.mean([v['mean_event_row_ap'] for v in members]))}
    recommended=max(p['methods'],key=lambda n:(family[n]['mean_event_distinct_precision'],family[n]['mean_event_row_ap'],-p['methods'].index(n)))
    assert not (WORK/'test.jsonl').exists() and not (WORK/'selected_checkpoints.json').exists()
    save(WORK/'selected_checkpoints.json',selected)
    save(WORK/'family_selection.json',{'recommended':recommended,'validation_only':True,'families':family,'selected_sha256':sha(WORK/'selected_checkpoints.json')})
    print('NINE RUNS AND VALIDATION FAMILY SELECTION FROZEN; TEST HAS NOT BEEN LOADED',flush=True)


if __name__=='__main__':main()
