"""Describe saved Francine results without fitting, predicting or changing held-out outputs."""
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matched_common import ROOT,SPEC,read,save,sha


def main():
    source=SPEC/'heldout';out=SPEC/'review';out.mkdir(exist_ok=True)
    metrics=read(source/'metrics.json');selected=read(source/'selected_checkpoints.json')
    keys=['precision','recall','iou','f05'];families={}
    for family in ['frozen','tuned']:
        runs={k:v for k,v in metrics['models'].items() if k.startswith(family+'_')}
        families[family]={'runs':runs,'mean':{k:mean(r[k] for r in runs.values()) for k in keys}}
    delta={k:families['tuned']['mean'][k]-families['frozen']['mean'][k] for k in keys}
    validation={family:{event:{k:mean(r['validation']['events'][event][k] for r in selected.values() if r['method']==family)
        for k in keys} for event in ['Hurricane Ian 2022','Hurricane Laura 2020']} for family in families}
    summary={'unit':'native pixels conditional on publisher-labelled roads','test_event':metrics['event'],
        'test_images':metrics['test_summary']['images'],'test_summary':metrics['test_summary'],
        'families':families,'tuned_minus_frozen':delta,'validation_seed_means_by_event':validation,
        'selected_before_test':metrics['validation_selected_family'],
        'source_metrics_sha256':sha(source/'metrics.json'),'source_published_lock_sha256':sha(source/'published_lock.json'),
        'three_seeds_are_not_independent_events':True,'no_model_selection_or_threshold_change_on_test':True}
    save(out/'summary.json',summary)
    fig,axes=plt.subplots(1,3,figsize=(10,3.8),layout='constrained')
    for ax,key,title in zip(axes,['precision','recall','iou'],['Precision','Recall','Flooded-road IoU']):
        for x,(family,color) in enumerate([('frozen','#4a739b'),('tuned','#ca623c')]):
            values=[r[key]*100 for r in families[family]['runs'].values()]
            ax.bar(x,mean(values),color=color,alpha=.65,width=.6)
            ax.scatter(x+np.array([-.1,0,.1]),values,color='black',s=17,zorder=3)
        ax.set_xticks([0,1],['Frozen encoder','Fine-tuned']);ax.set_title(title);ax.set_ylim(0,100)
        ax.set_ylabel('% of relevant road pixels');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Francine 2024: precision improves, flooded-pixel coverage remains weak')
    fig.supxlabel('Bars: three-seed means; dots: seeds on the same event, not independent geographic replications.',fontsize=9)
    fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    fmt=lambda n:f'{100*n:.1f}%'
    lines=['# Francine road-pixel result review','',
        'Fine-tuning increased mean precision by '+f'{100*delta["precision"]:.1f} percentage points'+', but recall and IoU did not improve on average. This is weak geographic transfer, not a reliable flooded-road detector.',
        '', '| Family, three-seed mean | Precision | Recall | Flooded-road IoU | F0.5 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for family in families:lines.append('| '+family+' | '+' | '.join(fmt(families[family]['mean'][k]) for k in keys)+' |')
    lines+=['','![Frozen versus tuned](comparison.png)','',
        'The tuned family misses '+fmt(1-families['tuned']['mean']['recall'])+' of annotated flooded-road pixels and '+fmt(1-families['tuned']['mean']['precision'])+' of its flagged road pixels are labelled clear, averaged across seeds. The 50% validation recall constraint did not transfer to the new event.',
        '', 'All 3,750 images were scored at the six preselected thresholds. There are 15,032,086 flooded and 216,745,835 clear labelled road pixels (6.49% positive). An always-clear classifier would have 93.5% accuracy while finding no flooded pixels; overall accuracy is therefore a poor headline. The tuned mean pixel accuracy is 92.7%.',
        '', 'Validation also differed substantially by event: tuned mean precision/recall were 24.8%/53.3% on Ian and 83.1%/66.5% on Laura. The difference predates Francine testing and supports investigating event/annotation/scale shifts. This experiment does not isolate their causal contributions.',
        '', 'The saved fixed-ID evidence includes img_dir/train/00050.png: publisher labels mark the curved path flooded, while tuned 2026 marks much of it clear. Visual appearance alone does not adjudicate that label. This is a model–publisher disagreement, not a corrected target. The publisher train/val folder names have no fitting role: both folders belong to this complete held-out event.',
        '', 'Next: preserve Francine outside all future fitting/selection; audit image-specific development targets and annotation conventions, expand independent event validation, and compare physical scale and validation calibration on development data. A stronger encoder is a controlled later comparison, not an established fix. Use another untouched event for any revised model test. Do not lower the Francine threshold to claim an improved frozen result.',
        '', 'Metrics are conditional on supplied road-labelled pixels, not automatic road extraction, road passability, twenty distinct roads or satellite deployment. Earlier precision-at20 values have different units and cannot establish an 80–85% pixel-precision target. Three seeds reuse one test event; pixel counts are correlated observations, not independent roads.',
        '', 'Frozen native labels and packed binary predictions are retained locally under ../heldout and work/matched_roads/rutgers/1364923. Git stores their hashes, prediction indices, metrics and selected evidence; large packed outputs and source masks are excluded from Git. Run analyze_matched.py --job 1364923 --verify-only with the retained local files to reconstruct all six confusion matrices independently.']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print({f:v['mean'] for f,v in families.items()})


if __name__=='__main__':main()
