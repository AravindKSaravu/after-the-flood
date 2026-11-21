"""Independent exact-count audit of downloaded frozen-threshold road-pixel outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

from matched_common import ROOT,SPEC,WORK,read,save,sha,protocol,historical,rows


def counts(bits,truth):
    return {'tp':int(np.sum(bits & truth)),'fp':int(np.sum(bits & ~truth)),
            'fn':int(np.sum(~bits & truth)),'tn':int(np.sum(~bits & ~truth))}


def measured(c):
    a,b,c_,d=[c[k] for k in ['tp','fp','fn','tn']]
    return {'precision':a/(a+b) if a+b else None,'recall':a/(a+c_) if a+c_ else None,
            'iou':a/(a+b+c_) if a+b+c_ else None,'f05':(5*a)/(5*a+c_+4*b) if a+b+c_ else 0.}


def verify_value(actual,expected):
    if expected is None:assert actual is None
    else:assert abs(actual-expected)<1e-12,(actual,expected)


def tensor_hash(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def threshold_from_hist(hists):
    best=None
    for k in range(500,10000,500):
        event_values=[]
        for h in hists.values():
            c={'tp':int(h[1,k:].sum()),'fp':int(h[0,k:].sum()),'fn':int(h[1,:k].sum()),'tn':int(h[0,:k].sum())}
            event_values.append(measured(c))
        recall=min(m['recall'] for m in event_values);f05=sum(m['f05'] for m in event_values)/len(event_values)
        iou=sum(m['iou'] for m in event_values)/len(event_values);ok=recall>=.5
        key=(int(ok),f05 if ok else recall,iou if ok else f05,recall if ok else iou,-k)
        if best is None or key>best[0]:best=(key,k,f05,iou,recall)
    return best


def analyze(job,verify_only=False):
    p=protocol();old=historical();local=WORK/'rutgers'/str(job);evaluation=local/'evaluation'
    for name,digest in read(evaluation/'frozen_outputs.json').items():assert sha(evaluation/name)==digest,name
    assert read(evaluation/'protocol.json')==p
    data=read(evaluation/'test_manifest.json');assert {r['event'] for r in data}=={p['test_event']}
    provider={r['id']:r for r in read(SPEC/'fwisd_files.json')['pairs']}
    assert len({r['id'] for r in data})==len(data) and len({r['image_sha256'] for r in data})==len(data)
    for r in data:
        src=provider[r['id']]
        assert r['image_sha256']==src['image']['lfs']['oid'] and r['labels_sha256']==src['labels']['lfs']['oid']
    train=rows(local/'train.jsonl');val=rows(local/'validation.jsonl')
    assert {r['event'] for r in train}==set(p['train_events']) and {r['event'] for r in val}==set(p['validation_events'])
    assert not {r['event'] for r in train+val}&{p['test_event']}
    selected=read(evaluation/'selected_checkpoints.json')
    assert set(selected)=={f'{m}_{s}' for m in p['methods'] for s in p['seeds']}
    choice=read(evaluation/'family_selection.json')
    assert choice['selected_sha256']==sha(evaluation/'selected_checkpoints.json') and choice['validation_only']
    metrics=read(evaluation/'metrics.json');assert set(metrics['models'])==set(selected)
    verified={};initial={};encoder_states={}
    for name,record in selected.items():
        folder=local/'runs'/Path(record['path']).parent.name;checkpoint=folder/'best.pt'
        assert sha(checkpoint)==record['sha256']
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert ck['config']['protocol_sha256']==sha(SPEC/'protocol.json') and ck['validation']==record['validation']
        assert ck['config']['train_sha256']==sha(local/'train.jsonl') and ck['config']['validation_sha256']==sha(local/'validation.jsonl')
        assert ck['config']['seed']==record['seed'] and ck['config']['method']==record['method']
        encoder={k.removeprefix('encoder.'):v for k,v in ck['state'].items() if k.startswith('encoder.')}
        if record['method']=='frozen':assert tensor_hash(encoder)==ck['config']['initial_encoder_sha256']
        decoder={k.removeprefix('decoder.'):v for k,v in ck['state'].items() if k.startswith('decoder.')}
        assert tensor_hash(decoder)!=ck['config']['initial_decoder_sha256'],'Decoder never updated'
        encoder_states[(record['method'],record['seed'])]=encoder
        initial.setdefault(record['seed'],[]).append((ck['config']['initial_encoder_sha256'],ck['config']['initial_decoder_sha256']))
        def checkpoint_key(v):
            ok=v['recall_floor_met']
            return (int(ok),v['mean_f05'] if ok else v['minimum_event_recall'],v['mean_iou'] if ok else v['mean_f05'],0. if ok else v['mean_iou'])
        history=read(folder/'history.json');winner=max(history,key=checkpoint_key)
        assert ck['epoch']==winner['epoch']==record['epoch']
        with np.load(folder/'validation_histograms.npz') as f:hists={e:f[e] for e in f.files}
        assert set(hists)==set(p['validation_events'])
        v=threshold_from_hist(hists);assert v[1]==record['validation']['threshold_bin']
        verify_value(record['validation']['mean_f05'],v[2]);verify_value(record['validation']['mean_iou'],v[3])
        output=evaluation/'predictions';idx=read(output/(name+'-index.json'))
        assert [r['id'] for r in idx]==[r['id'] for r in data]
        totals={k:0 for k in ['tp','fp','fn','tn']};offset=0
        byimage=read(evaluation/(name+'-image_metrics.json'));assert [r['id'] for r in byimage]==[r['id'] for r in data]
        with (output/(name+'.bin')).open('rb') as stream:
            for r,item,saved in zip(data,idx,byimage):
                assert item['offset']==offset and item['bytes']==(item['known_pixels']+7)//8
                lp=Path(item['label_file']);assert len(lp.parts)==2 and lp.parts[0]=='labels' and '..' not in lp.parts
                label_path=evaluation/lp;assert sha(label_path)==r['labels_sha256']==item['labels_sha256']
                with Image.open(label_path) as f:label=np.asarray(f)
                assert label.shape==(1024,1024) and label.ndim==2
                known=(label==p['fwisd']['clear_id'])|(label==p['fwisd']['flood_id'])
                truth=label[known]==p['fwisd']['flood_id'];assert len(truth)==item['known_pixels']
                assert int(truth.sum())==r['positive_pixels'] and len(truth)-int(truth.sum())==r['clear_pixels']
                payload=stream.read(item['bytes']);assert len(payload)==item['bytes']
                bit=np.unpackbits(np.frombuffer(payload,np.uint8),bitorder='little')[:len(truth)].astype(bool)
                c=counts(bit,truth)
                for k in c:assert saved[k]==c[k];totals[k]+=c[k]
                for k,value in measured(c).items():verify_value(saved[k],value)
                offset+=len(payload)
            assert stream.read(1)==b''
        m=metrics['models'][name]
        for k,value in totals.items():assert m[k]==value
        for k,value in measured(totals).items():verify_value(m[k],value)
        assert m['checkpoint_sha256']==record['sha256'] and m['threshold']==record['validation']['threshold']
        verified[name]={'threshold':m['threshold'],**totals,**measured(totals)}
    assert all(len(set(v))==1 for v in initial.values()),'Matched seeds must share encoder and decoder initialization'
    for seed in p['seeds']:
        frozen=encoder_states[('frozen',seed)];tuned=encoder_states[('tuned',seed)]
        for name,value in frozen.items():
            if int(name.split('.')[0])<10 or 'running_' in name or 'num_batches_tracked' in name:
                assert torch.equal(value,tuned[name]),'Early encoder or BatchNorm changed: '+name
    family={}
    for method in p['methods']:
        values=[r['validation'] for r in selected.values() if r['method']==method]
        ok=all(v['minimum_event_recall']>=.5 for v in values)
        f05=sum(v['mean_f05'] for v in values)/3;iou=sum(v['mean_iou'] for v in values)/3;recall=sum(v['minimum_event_recall'] for v in values)/3
        family[method]=(int(ok),f05 if ok else recall,iou if ok else f05,0. if ok else iou)
    recommended=max(p['methods'],key=lambda m:family[m]);assert recommended==choice['recommended']==metrics['validation_selected_family']
    assert metrics['selection_on_test'] is False
    report={'passed':True,'historical_files_and_checkpoints_unchanged':old,'new_checkpoints_verified':6,
         'exact_native_pixel_confusions_independently_reconstructed':True,'all_probabilities_thresholded_only_at_validation_selected_thresholds':True,
         'checkpoint_epoch_threshold_and_family_selected_only_on_validation':True,'recommended_family':recommended,
         'test_images':len(data),'test_event':p['test_event'],'not_twenty_distinct_roads':True}
    dest=SPEC/'heldout'
    if verify_only:
        for name,digest in read(dest/'published_lock.json').items():assert sha(dest/name)==digest,name
    else:
        assert not dest.exists(),'Published evaluation already exists; use --verify-only'
        shutil.copytree(evaluation,dest);save(dest/'independent_verification.json',report)
        save(dest/'published_lock.json',{f.relative_to(dest).as_posix():sha(f) for f in dest.rglob('*') if f.is_file()})
        text=['# Acquisition-matched road-pixel test','',f'Validation selected **{recommended}** before the new {p["test_event"]} event was loaded.',
              '', 'Metrics describe flooded versus clear pixels **conditional on publisher-labelled roads**. They do not measure automatic road extraction, twenty distinct physical roads, or verified passability.',
              '', '| Model | Precision | Recall | Flooded-road IoU | F0.5 | Fixed threshold |','| --- | ---: | ---: | ---: | ---: | ---: |']
        for name,m in verified.items():
            fmt=lambda v:'undefined' if v is None else f'{v:.1%}'
            text.append(f'| {name} | {fmt(m["precision"])} | {fmt(m["recall"])} | {fmt(m["iou"])} | {fmt(m["f05"])} | {m["threshold"]:.2f} |')
        text+=['','All earlier evaluations and the new Francine evaluation are frozen. This is one aerial event, not proof of satellite deployment reliability. The old road-shortlist precision numbers have different units and are not directly comparable.',
               '', 'Raw integer confusion counts, per-image predictions, publisher labels and independent verification are in results/matched_roads/heldout. See MATCHED_ROADS_PLAN.md for source provenance and limitations.']
        (ROOT/'MATCHED_ROADS_RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    historical();print(json.dumps(report),flush=True);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    analyze(args.job,args.verify_only)
