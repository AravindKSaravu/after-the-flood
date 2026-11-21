"""Read-only interpretation of the frozen distinct-road experiment; no fitting."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from distinct_common import ROOT,SPEC,WORK,read,save,sha


def main():
    held=SPEC/'heldout';out=SPEC/'review';out.mkdir(exist_ok=True)
    lock=read(held/'published_lock.json')
    for name,digest in lock.items():assert sha(held/name)==digest,name
    metrics=read(held/'metrics.json');selection=read(held/'family_selection.json')
    selected=read(held/'selected_checkpoints.json');family=selection['recommended']
    report={'posthoc_diagnostic_only':True,'no_new_inference_or_fitting':True,
            'validation_selected_family':family,'validation':selection['families'],
            'test':metrics['families'],'random_queue':metrics['random_distinct_queue'],
            'training_runs':[]}
    for name,record in selected.items():
        history=read(WORK/'rutgers/1362432/runs'/name.replace('_202','-202')/'history.json')
        report['training_runs'].append({'name':name,'selected_epoch':record['epoch'],
            'epochs_completed':len(history),'epoch_seconds_total':sum(v['seconds'] for v in history),
            'validation_events':record['validation']['events']})
    save(out/'analysis.json',report)
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    names=list(selection['families']);x=np.arange(len(names));width=.35
    v=[selection['families'][n]['mean_event_distinct_precision']*100 for n in names]
    t=[metrics['families'][n]['mean_precision']*100 for n in names]
    ax.bar(x-width/2,v,width,label='Selected-checkpoint validation: Ian + Laura',color='#277c8e')
    ax.bar(x+width/2,t,width,label='Untouched Brazil test',color='#d77d27')
    for i,(a,b) in enumerate(zip(v,t)):
        ax.text(i-width/2,a+1,f'{a:.1f}%',ha='center',fontsize=9)
        ax.text(i+width/2,b+1,f'{b:.1f}%',ha='center',fontsize=9)
    ax.axhline(metrics['random_distinct_queue']['mean_precision']*100,color='#555',ls='--',label='Brazil random queue: 10.8%')
    ax.set(xticks=x,xticklabels=['Mean pooling','Top-two pooling\n(validation selected)','Top-two + ranking'],
           ylim=(0,85),ylabel='Precision in 20 distinct-road checks (%)',
           title='Validation gains did not transfer to Brazil')
    ax.legend(fontsize=8,loc='upper right');ax.spines[['top','right']].set_visible(False)
    fig.savefig(out/'validation_test.png',dpi=170);plt.close(fig)
    queue=read(held/'evidence/index.json')
    fig,axes=plt.subplots(5,4,figsize=(10,13),layout='constrained')
    for i,(ax,item) in enumerate(zip(axes.flat,queue),1):
        files=sorted((held/'evidence').glob(f'{i:02d}-*-image.png'));path=files[len(files)//2]
        with Image.open(path) as image:ax.imshow(np.array(image))
        mask_path=path.with_name(path.name.replace('-image.png','-mask.png'))
        with Image.open(mask_path) as mask:array=np.asarray(mask)>0
        if array.any() and not array.all():ax.contour(array,levels=[.5],colors=['cyan'],linewidths=.6)
        ax.set_title(f'{i}. {item["parent_id"]}\nMapped target: {item["label"]}',fontsize=8)
        ax.axis('off')
    fig.suptitle('Top-two pooling, seed 2026: all 20 distinct-road checks\nCyan: road-mask outline. Targets are mapped exposure, not verified passability.',fontsize=11)
    fig.savefig(out/'queue_raw.png',dpi=150);plt.close(fig)
    for name,digest in lock.items():assert sha(held/name)==digest,name
    print(json.dumps({'frozen_files_rechecked':len(lock),'recommended_family':family,'review':str(out)}))


if __name__=='__main__':main()
