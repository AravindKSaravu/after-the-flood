"""Exploratory AI-labelled development training. No held-out reader or evaluator."""
import argparse,hashlib,json,math,os,random,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from matched_common import ROOT,read,save,sha
from robust_model import ReviewedRoadPixels,reviewed_loss,FAMILIES
from robust_ai_labels_v3 import verify as verify_labels

SPEC=ROOT/'results/robust_roads/gpu_v2'
WORK=ROOT/'work/robust_roads'
BINS=10000


def state_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def dataset(rows):
    data=[]
    for r in rows:
        assert r['role'] in ['train','validation']
        for key in ['image','target']:assert sha(ROOT/r[key])==r[key+'_sha256']
        rgb=np.array(Image.open(ROOT/r['image']).convert('RGB'));y=np.array(Image.open(ROOT/r['target']))
        assert rgb.shape[:2]==y.shape and np.isin(y,[0,1,255]).all() and (y!=255).any()
        data.append({**r,'rgb':rgb,'y':y,'locations':{c:np.argwhere(y==c) for c in [0,1]}})
    return data


def normalize(x,device):
    x=torch.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2).to(device).float()/255
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std


def train_batch(data,rng,size,batch_size,device):
    groups=defaultdict(list)
    for row in data:groups[row['event']].append(row)
    events=sorted(groups);xs=[];ys=[]
    for _ in range(batch_size):
        event=rng.choice(events);label=rng.randrange(2)
        candidates=[r for r in groups[event] if len(r['locations'][label])]
        if not candidates:
            label=1-label;candidates=[r for r in groups[event] if len(r['locations'][label])]
        r=rng.choice(candidates);h,w=r['y'].shape;assert h>=size and w>=size
        py,px=rng.choice(r['locations'][label]);left=int(np.clip(px-rng.randrange(size),0,w-size));top=int(np.clip(py-rng.randrange(size),0,h-size))
        x=r['rgb'][top:top+size,left:left+size].copy();y=r['y'][top:top+size,left:left+size].copy()
        turns=rng.randrange(4);x=np.rot90(x,turns);y=np.rot90(y,turns)
        if rng.random()<.5:x=np.flip(x,1);y=np.flip(y,1)
        x=np.clip(x.astype(np.float32)*rng.uniform(.9,1.1),0,255).astype('uint8')
        assert (y!=255).any();xs.append(x);ys.append(y)
    return normalize(np.stack(xs),device),torch.from_numpy(np.ascontiguousarray(np.stack(ys))).to(device).long()


def origins(length,size):
    assert length>=size
    return sorted(set(list(range(0,length-size+1,max(1,size*3//4)))+[length-size]))


def predict_native(model,rgb,size,device,amp=False):
    h,w=rgb.shape[:2];total=np.zeros((h,w),np.float32);coverage=np.zeros((h,w),np.uint16)
    with torch.inference_mode():
        for top in origins(h,size):
            for left in origins(w,size):
                x=normalize(rgb[None,top:top+size,left:left+size],device)
                with torch.autocast(device_type=device.type,enabled=amp):z=model(x)[0]
                total[top:top+size,left:left+size]+=z.float().cpu().numpy();coverage[top:top+size,left:left+size]+=1
    assert (coverage>0).all()
    return torch.from_numpy(total/coverage).sigmoid().numpy()


def histogram(p,y):
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    known=y!=255;indices=np.minimum((p[known]*BINS).astype(int),BINS-1);truth=y[known]
    return np.stack([np.bincount(indices[truth==c],minlength=BINS) for c in [0,1]])


def metric(hist,threshold=.5):
    pivot=int(round(threshold*BINS));tn,fn=hist[:,:pivot].sum(1);fp,tp=hist[:,pivot:].sum(1)
    tp,fp,fn,tn=map(int,[tp,fp,fn,tn]);precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':precision,'recall':recall,
            'iou':tp/(tp+fp+fn) if tp+fp+fn else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}


def assess(model,data,size,device,amp=False):
    model.eval();hist=defaultdict(lambda:np.zeros((2,BINS),np.int64));images={}
    for r in data:
        p=predict_native(model,r['rgb'],size,device,amp);h=histogram(p,r['y']);hist[r['event']]+=h;images[r['id']]=metric(h)
    per_event={k:metric(v) for k,v in hist.items()}
    summary={'event':per_event,'macro_iou':float(np.mean([v['iou'] for v in per_event.values()])),
             'macro_precision':float(np.mean([v['precision'] for v in per_event.values()])),
             'macro_recall':float(np.mean([v['recall'] for v in per_event.values()])),
             'images':images,'label_type':'AI weak validation only; not independent accuracy'}
    return summary,dict(hist)


def train_one(family,seed,train,validation,cfg,out,device,pretrained=True,stop_after=None):
    out.mkdir(parents=True,exist_ok=True);config_key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    done=out/'complete.json'
    if done.exists():
        record=read(done);assert record['config_key']==config_key and record['best_sha256']==sha(out/'best.pt')
        assert record['seed']==seed and record['family']==family
        return record
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    rng=random.Random(seed);model=ReviewedRoadPixels(family,pretrained=pretrained).to(device)
    initial={'family':family,'seed':seed,'config_key':config_key,'model_state_sha256':state_hash(model.state_dict()),
             'initialization':'ImageNet1K V1 encoder' if pretrained else 'random synthetic fixture only'}
    if (out/'initialization.json').exists():assert read(out/'initialization.json')==initial,'Initialization changed; refuse incompatible resume'
    else:save(out/'initialization.json',initial)
    encoder=model.legacy.encoder if family=='mobilenet_dense' else model.encoder
    enc_ids={id(p) for p in encoder.parameters()}
    optimizer=torch.optim.AdamW([{'params':list(encoder.parameters()),'lr':cfg['encoder_lr']},
        {'params':[p for p in model.parameters() if id(p) not in enc_ids],'lr':cfg['decoder_lr']}],weight_decay=cfg['weight_decay'])
    def lr_factor(epoch):
        warm=cfg['warmup_epochs'];return (epoch+1)/max(1,warm) if epoch<warm else .5*(1+math.cos(math.pi*(epoch-warm)/max(1,cfg['max_epochs']-warm)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    amp=device.type=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp)
    start=0;best=-1.;patience=0;history=[];last=out/'last.pt'
    if last.exists():
        state=torch.load(last,map_location=device,weights_only=False)
        assert state['config_key']==config_key and state['family']==family and state['seed']==seed
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        rng.setstate(state['sample_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        if amp:torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        start=state['epoch']+1;best=state['best'];patience=state['patience'];history=state['history']
    for epoch in range(start,cfg['max_epochs']):
        if patience>=cfg['patience']:break
        began=time.monotonic();model.train();total=0.
        for step in range(cfg['steps_per_epoch']):
            x,y=train_batch(train,rng,cfg['crop_size'],cfg['batch_size'],device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp):z=model(x)
            loss=reviewed_loss(z.float(),y);assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer);scaler.update();total+=float(loss.detach())
        summary,hist=assess(model,validation,cfg['crop_size'],device,amp);scheduler.step()
        entry={'family':family,'seed':seed,'epoch':epoch+1,'loss':total/cfg['steps_per_epoch'],
               'validation':summary,'seconds':time.monotonic()-began};history.append(entry)
        improved=summary['macro_iou']>best+1e-12
        if improved:
            best=summary['macro_iou'];patience=0
            torch.save({'family':family,'seed':seed,'epoch':epoch+1,'model':model.state_dict(),
                'config':cfg,'config_key':config_key,'selection':'AI validation macro event IoU at 0.5 only',
                'validation':summary,'histograms':hist},out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        else:patience+=1
        state={'family':family,'seed':seed,'config_key':config_key,'epoch':epoch,'model':model.state_dict(),
               'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
               'sample_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),
               'cuda_rng':torch.cuda.get_rng_state_all() if amp else [],'best':best,'patience':patience,'history':history}
        tmp=out/'last.tmp';torch.save(state,tmp);tmp.replace(last)
        save(out/'history.json',history)
        print(json.dumps({k:v for k,v in entry.items() if k!='validation'}|{'weak_validation_macro_iou':summary['macro_iou'],'weak_validation_macro_recall':summary['macro_recall']}),flush=True)
        if stop_after and epoch+1>=stop_after:return None
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    record={'family':family,'seed':seed,'epoch':selected['epoch'],'config_key':config_key,
            'validation':selected['validation'],'best_sha256':sha(out/'best.pt'),
            'last_model_state_hash':state_hash(model.state_dict()),'label_type':'AI weak labels','test_evaluated':False}
    save(done,record);return record


def select_family(records,histograms):
    groups=defaultdict(list)
    for name,r in records.items():groups[r['family']].append((name,r))
    scores={f:float(np.mean([r['validation']['macro_iou'] for _,r in items])) for f,items in groups.items()}
    winner=sorted(scores,key=lambda f:(-scores[f],f))[0]
    candidates=[]
    for n in range(1,20):
        t=n*.05;rows=[metric(hist,t) for name,_ in groups[winner] for hist in histograms[name].values()]
        if np.mean([r['recall'] for r in rows])>=.6 and all(r['recall']>=.4 for r in rows):
            candidates.append((float(np.mean([r['f1'] for r in rows])),t))
    threshold=sorted(candidates,key=lambda v:(-v[0],abs(v[1]-.5),v[1]))[0][1] if candidates else .5
    return {'recommended_family_on_weak_validation':winner,'mean_macro_iou':scores,'shared_threshold':threshold,
            'validation_recall_constraint_met':bool(candidates),'independent_test_evaluated':False,
            'warning':'Model selection uses only five AI-labelled images; this is not verified accuracy or a deployment recommendation.'}


def run(output):
    config=read(SPEC/'protocol.json');assert sha(SPEC/'protocol.json')==read(SPEC/'protocol_lock.json')['sha256']
    data=verify_labels();assert sha(ROOT/'results/robust_roads/ai_v3/labels_lock.json')==config['label_lock_sha256']
    assert torch.cuda.is_available(),'Rutgers experiment requires an allocated CUDA GPU'
    assert os.environ.get('SLURM_JOB_ID','').isdigit(),'Use the prepared Slurm job, not the login node'
    device=torch.device('cuda');torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True,warn_only=True)
    output=Path(output);assert output.resolve().is_relative_to(WORK.resolve());output.mkdir(parents=True,exist_ok=True)
    runtime={'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
             'gpu_memory':torch.cuda.get_device_properties(0).total_memory,'deterministic_warn_only':True,
             'label_type':'AI weak labels','test_data_loaded':False}
    save(output/'runtime.json',runtime);print(json.dumps(runtime),flush=True)
    train=dataset(data['train']);validation=dataset(data['validation']);records={};histograms={}
    for family in config['families']:
        for seed in config['seeds']:
            name=f'{family}_{seed}';r=train_one(family,seed,train,validation,config,output/name,device)
            records[name]=r
            selected=torch.load(output/name/'best.pt',map_location='cpu',weights_only=False);histograms[name]=selected['histograms']
            torch.cuda.empty_cache()
    save(output/'selected_checkpoints.json',records);save(output/'weak_validation_selection.json',select_family(records,histograms))
    artifacts=[output/'runtime.json',output/'selected_checkpoints.json',output/'weak_validation_selection.json']
    for name in records:artifacts.extend([output/name/'best.pt',output/name/'complete.json',output/name/'history.json',output/name/'initialization.json'])
    save(output/'artifacts.json',{p.relative_to(ROOT).as_posix():sha(p) for p in artifacts})
    print('EXPLORATORY AI-LABEL TRAINING COMPLETE. NO NEW TEST EVALUATION PERFORMED.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
