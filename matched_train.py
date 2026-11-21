"""Six matched road-pixel runs; checkpoints and thresholds selected on validation only."""
import argparse
from collections import defaultdict
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from matched_common import ROOT,SPEC,WORK,read,save,sha,rows,protocol,histogram,choose_threshold,epoch_key
from matched_model import RoadPixels,road_loss


def state_hash(state):
    digest=hashlib.sha256()
    for name,value in sorted(state.items()):digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class Cache:
    def __init__(self,data,device):
        self.device=device;self.indices={r['id']:i for i,r in enumerate(data)};self.native={}
        required=len(data)*256*256*4
        if device.type=='cuda':assert required+6*1024**3<torch.cuda.mem_get_info()[0],f'Insufficient GPU cache headroom: {required}'
        self.rgb=torch.empty((len(data),256,256,3),dtype=torch.uint8,device=device)
        self.target=torch.empty((len(data),256,256),dtype=torch.uint8,device=device)
        for i,r in enumerate(data):
            assert sha(ROOT/r['image'])==r['image_sha256'] and sha(ROOT/r['target'])==r['target_sha256']
            with Image.open(ROOT/r['image']) as f:image=np.array(f.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
            with Image.open(ROOT/r['target']) as f:
                native=np.array(f);target=np.array(f.resize((256,256),Image.Resampling.NEAREST))
            assert np.isin(native,[0,1,255]).all()
            self.native[r['id']]=native
            self.rgb[i]=torch.from_numpy(image).to(device);self.target[i]=torch.from_numpy(target).to(device)
            if i%2000==0:print({'road_pixel_cache':i,'total':len(data)},flush=True)
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    def batch(self,records,rng=None):
        ids=torch.tensor([self.indices[r['id']] for r in records],device=self.device)
        x=self.rgb[ids].permute(0,3,1,2).float()/255;y=self.target[ids].clone()
        if rng:
            turn=rng.randrange(4);x=torch.rot90(x,turn,(-2,-1));y=torch.rot90(y,turn,(-2,-1))
            if rng.random()<.5:x=x.flip(-1);y=y.flip(-1)
            x=(x*rng.uniform(.85,1.15)).clamp(0,1)
        return (x-self.mean)/self.std,y


def validate(model,data,cache):
    model.eval();hist={e:np.zeros((2,10000),np.int64) for e in {r['event'] for r in data}}
    with torch.inference_mode():
        for begin in range(0,len(data),48):
            batch=data[begin:begin+48];x,_=cache.batch(batch);logits=model(x)
            assert {cache.native[r['id']].shape for r in batch}=={(128,128)}
            probability=F.interpolate(logits[:,None],size=(128,128),mode='bilinear',align_corners=False)[:,0].sigmoid().cpu().numpy()
            for r,p in zip(batch,probability):hist[r['event']]+=histogram(p,cache.native[r['id']])
    return choose_threshold(hist),hist


def sample_training(data,rng,batch_size):
    events=sorted(data);batch=[]
    for event in events:
        pools=data[event]
        for cls in [0,1]:
            groups=pools[cls] if pools[cls] else pools[1-cls]
            names=sorted(groups);n=batch_size//len(events)//2
            chosen=rng.sample(names,n) if len(names)>=n else rng.choices(names,k=n)
            batch.extend(rng.choice(groups[group]) for group in chosen)
    rng.shuffle(batch);assert len(batch)==batch_size
    return batch


def train_one(method,seed,train,val,cache,folder,p,manifest_paths=None):
    folder.mkdir(parents=True,exist_ok=False);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if cache.device.type=='cuda':torch.cuda.manual_seed_all(seed)
    rng=random.Random(seed);model=RoadPixels(method=='tuned',pretrained=True).to(cache.device)
    manifest_paths=manifest_paths or {'train':WORK/'train.jsonl','validation':WORK/'validation.jsonl'}
    config={'method':method,'seed':seed,'protocol_sha256':sha(SPEC/'protocol.json'),
            'train_sha256':sha(manifest_paths['train']),'validation_sha256':sha(manifest_paths['validation']),
            'initial_encoder_sha256':state_hash(model.encoder.state_dict()),'initial_decoder_sha256':state_hash(model.decoder.state_dict()),
            'pretrained_weights':'MobileNet_V3_Small_Weights.IMAGENET1K_V1','torch':str(torch.__version__),
            'gpu':torch.cuda.get_device_name() if cache.device.type=='cuda' else None,
            'trainable_parameters':sum(v.numel() for v in model.parameters() if v.requires_grad)}
    save(folder/'config.json',config)
    optimizer=torch.optim.AdamW([{'params':[v for v in model.encoder.parameters() if v.requires_grad],'lr':p['optimizer']['encoder_lr']},
                                {'params':model.decoder.parameters(),'lr':p['optimizer']['decoder_lr']}],weight_decay=p['optimizer']['weight_decay'])
    groups={}
    for event in {r['event'] for r in train}:
        groups[event]={0:defaultdict(list),1:defaultdict(list)}
        for r in train:
            if r['event']==event:groups[event][int(r['positive_pixels']>0)][r['source_group']].append(r)
        assert sum(len(v) for v in groups[event].values())>0
    history=[];best=None;stale=0
    for epoch in range(1,p['epochs']+1):
        start=time.perf_counter();model.train();total=0.
        for _ in range(p['steps_per_epoch']):
            batch=sample_training(groups,rng,p['batch_size']);x,y=cache.batch(batch,rng)
            optimizer.zero_grad(set_to_none=True);loss=road_loss(model(x),y);assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();total+=float(loss.detach())
        selected,hist=validate(model,val,cache)
        rec={'epoch':epoch,'loss':total/p['steps_per_epoch'],'seconds':time.perf_counter()-start,**selected}
        history.append(rec);save(folder/'history.json',history)
        print(json.dumps({'method':method,'seed':seed,**rec}),flush=True)
        key=epoch_key(selected)
        if best is None or key>best:
            best=key;stale=0
            torch.save({'state':model.state_dict(),'epoch':epoch,'config':config,'validation':selected},folder/'best.pt')
            np.savez_compressed(folder/'validation_histograms.npz',**hist)
        else:stale+=1
        if stale>=p['patience']:break
    del optimizer,model
    if cache.device.type=='cuda':torch.cuda.empty_cache()


def family_selection(selected):
    groups={}
    for method in ['frozen','tuned']:
        values=[r['validation'] for r in selected.values() if r['method']==method]
        eligible=all(v['recall_floor_met'] for v in values)
        f05=float(np.mean([v['mean_f05'] for v in values]));iou=float(np.mean([v['mean_iou'] for v in values]));recall=float(np.mean([v['minimum_event_recall'] for v in values]))
        groups[method]={'all_seeds_recall_floor_met':eligible,'mean_f05':f05,'mean_iou':iou,'mean_minimum_recall':recall,
                        'selection_key':[int(eligible),f05 if eligible else recall,iou if eligible else f05,0. if eligible else iou]}
    recommended=max(['frozen','tuned'],key=lambda m:tuple(groups[m]['selection_key']))
    return {'recommended':recommended,'families':groups,'validation_only':True}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    p=protocol();assert not (WORK/'test.jsonl').exists() and not (WORK/'selected_checkpoints.json').exists()
    for name,digest in read(WORK/'development_lock.json').items():assert sha(WORK/name)==digest
    train=rows(WORK/'train.jsonl');val=rows(WORK/'validation.jsonl')
    assert {r['event'] for r in train}==set(p['train_events']) and {r['event'] for r in val}==set(p['validation_events'])
    assert not {r['event'] for r in train}&{r['event'] for r in val}
    assert not {r['id'] for r in train}&{r['id'] for r in val}
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;cache=Cache(train+val,torch.device('cuda'))
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False);selected={}
    for seed in p['seeds']:
        initial=[]
        for method in p['methods']:
            folder=output/f'{method}-{seed}';train_one(method,seed,train,val,cache,folder,p)
            ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
            initial.append((ck['config']['initial_encoder_sha256'],ck['config']['initial_decoder_sha256']))
            selected[f'{method}_{seed}']={'path':(folder/'best.pt').resolve().relative_to(ROOT).as_posix(),
                'sha256':sha(folder/'best.pt'),'method':method,'seed':seed,'epoch':ck['epoch'],'validation':ck['validation']}
        assert len(set(initial))==1,'Matched controls must share initialization'
    assert not (WORK/'test.jsonl').exists()
    save(WORK/'selected_checkpoints.json',selected);choice=family_selection(selected)
    choice['selected_sha256']=sha(WORK/'selected_checkpoints.json');save(WORK/'family_selection.json',choice)
    print('SIX CHECKPOINTS AND VALIDATION THRESHOLDS FROZEN; FRANCINE TEST HAS NOT BEEN LOADED',flush=True)


if __name__=='__main__':main()
