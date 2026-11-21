"""One new Francine event test, after validation-selected checkpoints are locked."""
import hashlib
import json
from pathlib import Path
import urllib.request
import urllib.error
import http.client
import time
from email.utils import parsedate_to_datetime

import numpy as np
from PIL import Image,ImageDraw
import torch
from torch.nn import functional as F

from matched_common import ROOT,SPEC,WORK,RAW,read,save,sha,rows,write_rows,protocol,historical,histogram,metrics
from matched_model import RoadPixels


def provider_valid(path,record):
    if not path.exists() or path.stat().st_size!=record['size']:return False
    if 'lfs' in record:return sha(path)==record['lfs']['oid']
    payload=path.read_bytes();return hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()==record['oid']


def download(record,source):
    path=RAW/'FWISD'/record['path'];path.parent.mkdir(parents=True,exist_ok=True)
    if provider_valid(path,record):return path
    assert not path.exists(),f'Existing source changed; inspect: {path}'
    url=f'https://huggingface.co/datasets/{source["dataset"]}/resolve/{source["revision"]}/{record["path"]}'
    for attempt in range(12):
        try:
            temporary=path.with_suffix(path.suffix+'.partial')
            with urllib.request.urlopen(url,timeout=120) as response,temporary.open('wb') as output:
                import shutil
                shutil.copyfileobj(response,output,1024**2)
            assert provider_valid(temporary,record);temporary.replace(path)
            time.sleep(2) # Pace new requests; verified cached files return without network or delay.
            return path
        except (urllib.error.URLError,TimeoutError,OSError,http.client.HTTPException) as error:
            if isinstance(error,urllib.error.HTTPError) and error.code not in [408,429,500,502,503,504]:raise
            if attempt==11:raise
            delay=min(900,10*2**attempt)
            if isinstance(error,urllib.error.HTTPError):
                if error.code==429:delay=max(120,delay)
                value=error.headers.get('Retry-After','') if error.headers else ''
                if value.isdigit():delay=max(delay,int(value))
                elif value:
                    try:delay=max(delay,parsedate_to_datetime(value).timestamp()-time.time())
                    except (ValueError,TypeError,OverflowError):pass
            print({'francine_download_retry':attempt+1,'file':record['path'],'wait_seconds':delay,'reason':str(error)},flush=True)
            time.sleep(delay)


def road_target(array):
    p=protocol()['fwisd'];array=np.asarray(array)
    assert array.ndim==2 and np.isin(array,np.arange(12)).all(),'Unsupported publisher label encoding; never infer palette silently'
    target=np.full(array.shape,255,np.uint8);target[array==p['clear_id']]=0;target[array==p['flood_id']]=1
    return target


def prepare():
    p=protocol();selected=read(WORK/'selected_checkpoints.json');choice=read(WORK/'family_selection.json')
    assert len(selected)==6 and choice['selected_sha256']==sha(WORK/'selected_checkpoints.json')
    for r in selected.values():assert sha(ROOT/r['path'])==r['sha256']
    assert not (WORK/'test.jsonl').exists()
    source=read(SPEC/'fwisd_files.json');records=[r[k] for r in source['pairs'] for k in ['image','labels']]
    cached=sum(provider_valid(RAW/'FWISD'/r['path'],r) for r in records)
    print({'francine_verified_cached_files':cached,'remaining_to_download':len(records)-cached,'total':len(records)},flush=True)
    # A single paced downloader shares rate-limit cooldown across the entire job.
    for i,record in enumerate(records,1):
        download(record,source)
        if i%100==0:print({'francine_source_files':i,'total':len(records)},flush=True)
    data=[];duplicates=0;seen={};positive_images=0
    for pair in source['pairs']:
        image=RAW/'FWISD'/pair['image']['path'];labels=RAW/'FWISD'/pair['labels']['path']
        ih=sha(image);lh=sha(labels)
        if ih in seen:
            old=seen[ih]
            with Image.open(labels) as a,Image.open(ROOT/old['labels']) as b:assert np.array_equal(np.asarray(a),np.asarray(b)),'Identical image has conflicting labels'
            duplicates+=1;continue
        with Image.open(image) as f:shape=f.size;assert shape==(1024,1024)
        with Image.open(labels) as f:y=road_target(np.asarray(f));assert f.size==shape
        count=int((y==1).sum());positive_images+=count>0
        record={'id':pair['id'],'event':p['test_event'],'image':image.relative_to(ROOT).as_posix(),
                'labels':labels.relative_to(ROOT).as_posix(),'image_sha256':ih,'labels_sha256':lh,
                'positive_pixels':count,'clear_pixels':int((y==0).sum())}
        data.append(record);seen[ih]=record
    summary={'images':len(data),'exact_duplicates_removed':duplicates,'positive_pixels':sum(r['positive_pixels'] for r in data),
             'clear_pixels':sum(r['clear_pixels'] for r in data),'images_with_flooded_road':positive_images,
             'selected_sha256':sha(WORK/'selected_checkpoints.json'),'family_selection_sha256':sha(WORK/'family_selection.json')}
    for key,minimum in p['test_minimums'].items():
        actual=summary['positive_pixels' if key=='flood_pixels' else key]
        assert actual>=minimum,f'Frozen event feasibility gate failed: {key}={actual}; do not choose another event using scores'
    write_rows(WORK/'test.jsonl',data);save(WORK/'test_summary.json',summary)
    return data


def probabilities(model,rgb):
    mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
    tiles=[]
    for top in [0,512]:
        for left in [0,512]:
            tile=Image.fromarray(rgb[top:top+512,left:left+512]).resize((256,256),Image.Resampling.BILINEAR)
            tiles.append(np.array(tile))
    x=torch.from_numpy(np.stack(tiles)).permute(0,3,1,2).float()/255
    with torch.inference_mode():
        logits=model((x-mean)/std)
        value=F.interpolate(logits[:,None],size=(512,512),mode='bilinear',align_corners=False)[:,0].sigmoid().numpy()
    result=np.empty((1024,1024),np.float32)
    for i,(top,left) in enumerate([(0,0),(0,512),(512,0),(512,512)]):result[top:top+512,left:left+512]=value[i]
    return result


def main():
    historical(local=False);data=prepare();selected=read(WORK/'selected_checkpoints.json');choice=read(WORK/'family_selection.json')
    out=WORK/'evaluation';out.mkdir(exist_ok=False);predictions=out/'predictions';predictions.mkdir()
    labels_dir=out/'labels';labels_dir.mkdir();torch.set_num_threads(4)
    models={};handles={};index={};totals={};hist={};image_metrics={}
    example_ids=[]
    for group in [[r for r in data if r['positive_pixels']>0],[r for r in data if r['positive_pixels']==0 and r['clear_pixels']>0]]:
        example_ids.extend(r['id'] for r in group[:2])
    representative=choice['recommended']+'_2026';evidence=[];(out/'evidence').mkdir()
    for name,r in selected.items():
        ck=torch.load(ROOT/r['path'],map_location='cpu',weights_only=True)
        assert ck['config']['protocol_sha256']==sha(SPEC/'protocol.json') and ck['validation']==r['validation']
        model=RoadPixels(r['method']=='tuned',pretrained=False).eval();model.load_state_dict(ck['state']);models[name]=model
        handles[name]=(predictions/(name+'.bin')).open('wb');index[name]=[];totals[name]=np.zeros(4,np.int64)
        hist[name]=np.zeros((2,10000),np.int64);image_metrics[name]=[]
    try:
        for i,r in enumerate(data):
            assert sha(ROOT/r['image'])==r['image_sha256'] and sha(ROOT/r['labels'])==r['labels_sha256']
            with Image.open(ROOT/r['labels']) as f:y=road_target(np.asarray(f))
            token=hashlib.sha256(r['id'].encode()).hexdigest()[:24];label_copy=labels_dir/(token+'.png')
            label_copy.write_bytes((ROOT/r['labels']).read_bytes())
            known=y!=255;truth=y[known]==1
            with Image.open(ROOT/r['image']) as f:rgb=np.array(f.convert('RGB'))
            for name,model in models.items():
                probability=probabilities(model,rgb) if known.any() else np.zeros(y.shape,np.float32)
                threshold=selected[name]['validation']['threshold'];pred=probability[known]>=threshold
                values=np.array([(pred&truth).sum(),(pred&~truth).sum(),(~pred&truth).sum(),(~pred&~truth).sum()],np.int64)
                totals[name]+=values;hist[name]+=histogram(probability,y)
                payload=np.packbits(pred,bitorder='little').tobytes();offset=handles[name].tell();handles[name].write(payload)
                index[name].append({'id':r['id'],'offset':offset,'bytes':len(payload),'known_pixels':len(truth),
                    'label_file':label_copy.relative_to(out).as_posix(),'labels_sha256':r['labels_sha256']})
                image_metrics[name].append({'id':r['id'],**metrics(*values)})
                if name==representative and r['id'] in example_ids:
                    panel=Image.new('RGB',(1152,420),'white');draw=ImageDraw.Draw(panel)
                    predicted=np.full(y.shape,255,np.uint8);predicted[known]=pred.astype(np.uint8)
                    for column,(title,label) in enumerate([('RGB only',None),('Publisher road targets',y),('Frozen prediction on reviewed road pixels',predicted)]):
                        display=rgb.copy()
                        if label is not None:
                            for cls,color in [(0,[0,220,255]),(1,[255,30,20])]:
                                mask=label==cls;display[mask]=(.6*display[mask]+.4*np.array(color)).astype(np.uint8)
                        panel.paste(Image.fromarray(display).resize((384,384)),(column*384,30));draw.text((column*384+5,8),title,fill='black')
                    filename=token+'.jpg';panel.save(out/'evidence'/filename,quality=92)
                    evidence.append({'id':r['id'],'model':representative,'figure':filename,'selection':'First two mapped-positive and first two clear-only images by fixed ID; not selected by score'})
            if i%100==0:print({'francine_images_scored':i,'total':len(data)},flush=True)
    finally:
        for f in handles.values():f.close()
    result={name:{**metrics(*values),'threshold':selected[name]['validation']['threshold'],
                  'checkpoint_sha256':selected[name]['sha256']} for name,values in totals.items()}
    for name in models:
        save(predictions/(name+'-index.json'),index[name]);save(out/(name+'-image_metrics.json'),image_metrics[name])
    np.savez_compressed(out/'probability_histograms.npz',**hist)
    save(out/'evidence/index.json',evidence)
    summary=read(WORK/'test_summary.json');n=summary['clear_pixels'];p=summary['positive_pixels']
    save(out/'metrics.json',{'event':protocol()['test_event'],'unit':'image-specific reviewed road pixels; not distinct physical roads',
        'scope':'Flood status conditional on known road-labelled pixels; other pixels ignored. No target masks enter the model.',
        'models':result,'test_summary':summary,'validation_selected_family':choice['recommended'],
        'references':{'always_clear':metrics(0,0,p,n),'always_flooded':metrics(p,n,0,0)},'selection_on_test':False})
    for name in ['selected_checkpoints.json','family_selection.json']:save(out/name,read(WORK/name))
    save(out/'test_manifest.json',data);save(out/'protocol.json',protocol())
    for r in selected.values():assert sha(ROOT/r['path'])==r['sha256']
    save(out/'frozen_outputs.json',{f.relative_to(out).as_posix():sha(f) for f in out.rglob('*') if f.is_file()})
    artifacts=set(f for f in out.rglob('*') if f.is_file())
    for r in selected.values():
        folder=(ROOT/r['path']).parent
        artifacts.update(folder/n for n in ['best.pt','config.json','history.json','validation_histograms.npz'])
    for name in ['train.jsonl','validation.jsonl','development_lock.json','development_summary.json','affine_verification.json','test_summary.json']:
        artifacts.add(WORK/name)
    artifacts.update(WORK.glob('preflight-*.json'));artifacts.update(WORK.glob('runtime-*.json'))
    save(WORK/'artifacts.json',{f.relative_to(ROOT).as_posix():sha(f) for f in sorted(artifacts)})
    historical(local=False)
    print(json.dumps(result),flush=True)
    print('MATCHED ROAD-PIXEL TRAINING AND FROZEN FRANCINE EVALUATION COMPLETE',flush=True)


if __name__=='__main__':main()
