"""Independent downloaded-run audit and report; never train or regenerate predictions."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from distinct_common import ROOT,SPEC,WORK,read,rows,save,sha,protocol,historical


def checked(items,budget=20):
    ordered=sorted(items,key=lambda r:(-float(r['score']),r['segment_id']))
    seen=set();selected=[]
    for r in ordered:
        k=(r['event'],r['parent_id'])
        if k in seen:continue
        seen.add(k);selected.append(r)
        if len(selected)==budget:break
    assert len(selected)==budget
    return ordered,selected,sum(int(r['label']) for r in selected)


def ap_independent(ordered):
    positives=sum(int(r['label']) for r in ordered);tp=0;previous=0;area=0.
    for i,r in enumerate(ordered):
        tp+=int(r['label'])
        if i+1==len(ordered) or float(ordered[i+1]['score'])!=float(r['score']):
            area+=(tp-previous)/positives*tp/(i+1);previous=tp
    return area


def analyze(job,verify_only=False):
    p=protocol();historical(local=True)
    local=WORK/'rutgers'/str(job);evaluation=local/'evaluation'
    for name,digest in read(evaluation/'frozen_outputs.json').items():assert sha(evaluation/name)==digest,name
    data=read(evaluation/'test_manifest.json');labels={r['segment_id']:(r['parent_id'],r['label'],r['event']) for r in data}
    candidates={r['segment_id']:r for r in read(SPEC/'test_candidates.json')}
    assert len(labels)==len(data) and set(labels)<=set(candidates)
    for r in data:
        c=candidates[r['segment_id']]
        for key in ['parent_id','label','event','geometry_metric']:assert r[key]==c[key],(r['segment_id'],key)
    assert {r['event'] for r in data}=={p['test_event']}
    metrics=read(evaluation/'metrics.json')
    for name,m in metrics['models'].items():
        with (evaluation/(name+'_predictions.csv')).open(encoding='utf8',newline='') as f:ranked=list(csv.DictReader(f))
        with (evaluation/(name+'_distinct_top20.csv')).open(encoding='utf8',newline='') as f:queue=list(csv.DictReader(f))
        assert len(ranked)==len(labels)
        assert all(np.isfinite(float(r['score'])) for r in ranked)
        assert {r['segment_id']:(r['parent_id'],int(r['label']),r['event']) for r in ranked}==labels
        order,selected,hits=checked(ranked)
        assert order==ranked and len({r['parent_id'] for r in queue})==20
        assert [{k:v for k,v in r.items() if k!='rank'} for r in selected]==[{k:v for k,v in r.items() if k!='rank'} for r in queue]
        assert [int(r['rank']) for r in queue]==list(range(1,21))
        assert hits==m['found_distinct'] and hits/20==m['precision_distinct_at_20']
        assert abs(ap_independent(order)-m['row_ap'])<1e-10
    selected=read(evaluation/'selected_checkpoints.json');val=rows(local/'validation.jsonl')
    val_expected={r['segment_id']:(r['parent_id'],r['label'],r['event']) for r in val};families={}
    for name,record in selected.items():
        method,seed=name.rsplit('_',1);folder=local/'runs'/f'{method}-{seed}'
        assert sha(folder/'best.pt')==record['sha256'],name
        checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        assert checkpoint['config']['protocol_sha256']==sha(SPEC/'protocol.json')
        assert checkpoint['config']['method']==method and checkpoint['config']['seed']==int(seed)
        assert checkpoint['config']['warm_start_sha256']==p['baselines'][f'expanded_road_{seed}']['sha256']
        assert checkpoint['epoch']==record['epoch']
        del checkpoint
        history=read(folder/'history.json');best=max(history,key=lambda r:(r['mean_event_distinct_precision'],r['mean_event_row_ap'],-r['epoch']))
        assert best['epoch']==record['epoch']
        predictions=read(folder/'validation_predictions.json')
        assert {r['segment_id']:(r['parent_id'],r['label'],r['event']) for r in predictions}==val_expected
        values=[];aps=[]
        for event in p['validation_events']:
            order,queue,hits=checked([r for r in predictions if r['event']==event])
            assert hits/20==best['events'][event]['precision_distinct_at_20']
            values.append(hits/20);aps.append(ap_independent(order))
        assert abs(float(np.mean(values))-best['mean_event_distinct_precision'])<1e-12
        assert abs(float(np.mean(aps))-best['mean_event_row_ap'])<1e-10
        families.setdefault(method,[]).append((float(np.mean(values)),float(np.mean(aps))))
    score={name:tuple(np.mean(values,axis=0)) for name,values in families.items()}
    recommended=max(p['methods'],key=lambda n:(*score[n],-p['methods'].index(n)))
    assert recommended==read(evaluation/'family_selection.json')['recommended']==metrics['validation_selected_family']
    report={'historical_results_unchanged':p['historical_files'],'baseline_checkpoints_unchanged':22,
            'new_checkpoints_checked':len(selected),'new_test_rankings_checked':len(metrics['models']),
            'candidate_labels_fixed':True,'distinct_queue_counts_and_ap_independently_verified':True,
            'checkpoint_epochs_and_family_selected_only_on_validation':True,'recommended_family':recommended,
            'protocol_sha256':sha(SPEC/'protocol.json')}
    destination=SPEC/'heldout'
    if destination.exists():
        assert read(destination/'local_verification.json')==report
        for name,digest in read(destination/'published_lock.json').items():assert sha(destination/name)==digest
    else:
        assert not verify_only,'No published result exists'
        shutil.copytree(evaluation,destination)
        save(destination/'local_verification.json',report)
        save(destination/'published_lock.json',{f.relative_to(destination).as_posix():sha(f) for f in destination.rglob('*') if f.is_file()})
        primary=metrics['families'][recommended]
        old=[metrics['models'][f'expanded_road_{seed}']['found_distinct'] for seed in p['seeds']]
        old_mean=float(np.mean(old)/20);difference=100*(primary['mean_precision']-old_mean)
        text=['# Distinct-road training and independent Brazil test','',
              f"Validation selected **{recommended}** before test preparation. Its seeds found **{primary['found']}** mapped flooded road locations within20 distinct-source-road checks, averaging **{primary['mean_precision']:.1%} precision**.",'',
              f"The previous expanded road-focused checkpoints found **{old}**, averaging **{old_mean:.1%}** on the identical distinct-road test. The new validation-selected family's difference is **{difference:+.1f} percentage points**. This is a descriptive result on one event, not a general performance guarantee.",'',
              'This is a new May2024 Brazil event. Targets are conservative CEMS P06 model-assisted exposure proxies, with an8h36m image/label timing difference. They do not establish verified passability. One selected location per sourceway is counted; flooding elsewhere on that road earns no credit.','',
              '| Model | Flooded /20 distinct roads | Precision | Full-row AP |','| --- | ---: | ---: | ---: |']
        for name,m in metrics['models'].items():text.append(f"| {name} | {m['found_distinct']} | {m['precision_distinct_at_20']:.1%} | {m['row_ap']:.3f} |")
        text+=['',f"The identical distinct-road random queue averages {metrics['random_distinct_queue']['mean_found']:.2f} flooded locations per20 checks. Three seeds reuse one event and are not independent geographic replications.",'',
               'All earlier evaluations remain frozen. The new test is now frozen too. Do not select models or retune using these results. Read [protocol](results/distinct_roads/protocol.json), [held-out metrics](results/distinct_roads/heldout/metrics.json), [queue evidence](results/distinct_roads/heldout/selected_family_queue.jpg), and [verification](results/distinct_roads/heldout/local_verification.json).']
        (ROOT/'DISTINCT_ROADS_RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print(json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    analyze(args.job,args.verify_only)
