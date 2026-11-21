"""One untouched Brazil comparison after all nine training runs are frozen."""
import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image,ImageDraw
import torch
import joblib
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights

from distinct_common import ROOT,WORK,SPEC,read,rows,save,sha,protocol,metrics,distinct_queue,historical
from distinct_train import Cache,predict
from multievent_train import RoadFocused
from finetune import RoadModel


def export(path,items):
    with path.open('w',newline='',encoding='utf8') as f:
        fields=['rank','segment_id','parent_id','event','scene','label','score']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerows({**{k:r[k] for k in fields if k!='rank'},'rank':i} for i,r in enumerate(items,1))


def baseline(name,path,data,cache):
    original=name=='original_post_logistic';focused=name.startswith(('multievent_','expanded_'))
    if original:model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features.eval()
    else:
        model=RoadFocused('_road_' in name,pretrained=False) if focused else RoadModel(False,pretrained=False)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):ck=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model']);model.eval()
    examples=[(index,i) for index,r in enumerate(data) for i in cache.indices[r['segment_id']]]
    count=np.zeros(len(data),dtype=int);sums=np.zeros((len(data),576) if original else len(data),dtype=np.float64)
    with torch.inference_mode():
        for begin in range(0,len(examples),128):
            batch=examples[begin:begin+128];ids=[i for _,i in batch]
            x,mask=cache.batch(ids)
            if original:v=model(x).mean((2,3)).numpy()
            elif focused:v=model(x,mask).numpy()
            else:v=model(torch.stack([x,x],dim=1)).numpy()
            index=[j for j,_ in batch];np.add.at(count,index,1);np.add.at(sums,index,v)
    values=sums/count[:,None] if original else sums/count
    if original:
        fitted=joblib.load(path);values=fitted['head'].decision_function(fitted['reducer'].transform(values.astype(np.float32)))
    return [{k:r[k] for k in ['segment_id','parent_id','event','scene','label']}|{'score':float(v)} for r,v in zip(data,values)]


def main():
    p=protocol();selected=read(WORK/'selected_checkpoints.json');selection=read(WORK/'family_selection.json')
    assert len(selected)==9 and selection['selected_sha256']==sha(WORK/'selected_checkpoints.json')
    assert sha(WORK/'selected_checkpoints.json')==read(WORK/'test_summary.json')['selected_checkpoints_sha256']
    for v in selected.values():assert sha(ROOT/v['path'])==v['sha256']
    historical(local=False)
    out=WORK/'evaluation';out.mkdir(exist_ok=False)
    data=rows(WORK/'test.jsonl');assert {r['event'] for r in data}=={p['test_event']}
    assert not {r['event'] for r in data}&set(p['protected_test_events']+p['train_events']+p['validation_events'])
    torch.set_num_threads(4);cache=Cache(data,torch.device('cpu'),read(WORK/'test_input_hashes.json'))
    result={};all_predictions={}
    for name,record in selected.items():
        start=time.perf_counter();model=RoadFocused(True,pretrained=False).eval()
        ck=torch.load(ROOT/record['path'],map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model']);method=ck['config']['method']
        predictions=predict(model,data,cache,method)
        result[name]={**metrics(predictions),'seconds':time.perf_counter()-start};all_predictions[name]=predictions
        print(json.dumps({'test':name,**result[name]}),flush=True);del model
    for name,record in p['baselines'].items():
        path=WORK/'baselines'/(name+('.joblib' if name=='original_post_logistic' else '.pt'))
        assert sha(path)==record['sha256']
        start=time.perf_counter();predictions=baseline(name,path,data,cache)
        result[name]={**metrics(predictions),'seconds':time.perf_counter()-start};all_predictions[name]=predictions
        print(json.dumps({'test':name,**result[name]}),flush=True)
    for name,predictions in all_predictions.items():
        export(out/(name+'_predictions.csv'),sorted(predictions,key=lambda r:(-r['score'],r['segment_id'])))
        export(out/(name+'_distinct_top20.csv'),distinct_queue(predictions))
    rng=np.random.default_rng(20261120);random_hits=[]
    for _ in range(20000):
        perm=rng.permutation(len(data));seen=set();found=0
        for i in perm:
            r=data[int(i)]
            if r['parent_id'] in seen:continue
            seen.add(r['parent_id']);found+=r['label']
            if len(seen)==20:break
        random_hits.append(found)
    families={}
    for method in p['methods']:
        members=[result[f'{method}_{s}'] for s in p['seeds']]
        families[method]={'found':[v['found_distinct'] for v in members],
                          'mean_precision':float(np.mean([v['precision_distinct_at_20'] for v in members])),
                          'mean_row_ap':float(np.mean([v['row_ap'] for v in members]))}
    save(out/'metrics.json',{'event':p['test_event'],'test_summary':read(WORK/'test_summary.json'),'models':result,'families':families,
         'validation_selected_family':selection['recommended'],'family_selected_before_test':True,
         'random_distinct_queue':{'repetitions':20000,'seed':20261120,'mean_found':float(np.mean(random_hits)),
                                 'mean_precision':float(np.mean(random_hits)/20),'hits_95percent_range':np.quantile(random_hits,[.025,.975]).tolist()},
         'label_standard':'CEMS P06 model-assisted conservative exposure proxy; not direct verified road passability'})
    save(out/'test_manifest.json',data)
    save(out/'selected_checkpoints.json',selected);save(out/'family_selection.json',selection)
    save(out/'source_provenance.json',read(SPEC/'test_sources.json'))
    # Fixed representative seed from the validation-selected family, never the test winner.
    representative=selection['recommended']+'_2026';queue=distinct_queue(all_predictions[representative])
    byid={r['segment_id']:r for r in data}
    panel=Image.new('RGB',(840,5*180),'white');draw=ImageDraw.Draw(panel)
    for i,item in enumerate(queue):
        r=byid[item['segment_id']];crop=r['crops'][len(r['crops'])//2]
        with Image.open(ROOT/crop['image']) as image:rgb=np.asarray(image.convert('RGB')).copy()
        with Image.open(ROOT/crop['mask']) as image:mask=np.asarray(image)>0
        overlay=rgb.copy();overlay[mask]=(.65*overlay[mask]+.35*np.array([255,40,20])).astype(np.uint8)
        x,y=(i%4)*210,(i//4)*180
        panel.paste(Image.fromarray(overlay).resize((150,150)),(x+5,y+25))
        draw.text((x+5,y+4),f'{i+1}: {r["parent_id"]} label={r["label"]}',fill='black')
    panel.save(out/'selected_family_queue.jpg',quality=93)
    # Preserve native local crops for the first20 selected road locations as portable evidence.
    evidence=out/'evidence';evidence.mkdir()
    for i,item in enumerate(queue):
        r=byid[item['segment_id']]
        for j,crop in enumerate(r['crops']):
            for key in ['image','mask']:
                target=evidence/f'{i+1:02d}-{j:02d}-{key}.png';target.write_bytes((ROOT/crop[key]).read_bytes())
    save(out/'evidence/index.json',queue)
    historical(local=False)
    save(out/'verification_server.json',{'protocol_sha256':sha(SPEC/'protocol.json'),
        'test_manifest_sha256':sha(WORK/'test.jsonl'),'selected_checkpoints_sha256':sha(WORK/'selected_checkpoints.json'),
        'family_selection_sha256':sha(WORK/'family_selection.json'),'development_lock':read(WORK/'development_lock.json'),
        'no_test_fitting_or_selection':True,'checkpoints':{n:v['sha256'] for n,v in selected.items()}})
    save(out/'frozen_outputs.json',{f.relative_to(out).as_posix():sha(f) for f in out.rglob('*') if f.is_file()})
    artifacts=set(f for f in out.rglob('*') if f.is_file())
    for record in selected.values():
        folder=(ROOT/record['path']).parent
        artifacts.update(folder/name for name in ['best.pt','config.json','history.json','validation_predictions.json'])
    for name in ['train.jsonl','validation.jsonl','test.jsonl','test_input_hashes.json','test_summary.json',
                 'development_summary.json','development_lock.json','selected_checkpoints.json','family_selection.json','gpu_cache.json']:
        artifacts.add(WORK/name)
    artifacts.update(WORK.glob('preflight-*.json'));artifacts.update(WORK.glob('runtime-*.json'))
    save(WORK/'artifacts.json',{f.relative_to(ROOT).as_posix():sha(f) for f in sorted(artifacts)})
    print('DISTINCT ROAD TRAINING AND NEW BRAZIL TEST COMPLETE; ALL PRIOR EVALUATIONS PRESERVED',flush=True)


if __name__=='__main__':main()
