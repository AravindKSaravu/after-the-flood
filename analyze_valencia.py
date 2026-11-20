"""Describe the frozen comparison; never fit a model or rewrite predictions."""
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString

from valencia_test import ROOT, WORK, OUT, read, save, decode, geometries


def rankings(name):
    with (OUT/'predictions'/f'{name}_predictions.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    return [{**r,'rank':int(r['rank']),'label':int(r['label']),'score':float(r['score'])} for r in rows]


def main():
    verified=read(OUT/'verification.json')
    assert verified['rankings_audited']==22 and verified['same_candidates_and_labels']
    assert not (OUT/'frozen_outputs.json').exists(), 'Completed test is frozen; analysis is read-only from now on.'
    metrics=read(OUT/'metrics.json')
    inputs={r['segment_id']:r for r in read(OUT/'input_manifest.json')}
    families=[('original_post_logistic','Original post-event'),('Germany_only','Germany fine-tune'),
              ('frozen_head','Frozen encoder control'),('FloodNet','FloodNet + Germany'),
              ('multievent_road','Earlier multi-event: road'),('multievent_global','Earlier multi-event: global'),
              ('expanded_road','Expanded multi-event: road'),('expanded_global','Expanded multi-event: global')]
    groups=[]
    for prefix,label in families:
        names=[prefix] if prefix=='original_post_logistic' else [f'{prefix}_{s}' for s in [2026,2027,2028]]
        members=[metrics['models'][n] for n in names]
        groups.append({'name':prefix,'label':label,'members':names,
                       'found':[m['found'] for m in members],
                       'mean_precision':float(np.mean([m['precision_at_20'] for m in members])),
                       'mean_recall':float(np.mean([m['recall_at_20'] for m in members])),
                       'mean_ap':float(np.mean([m['average_precision'] for m in members])),
                       'distinct_found':[m['distinct_way_found'] for m in members],
                       'mean_distinct_precision':float(np.mean([m['distinct_way_precision_at_20'] for m in members]))})
    save(OUT/'comparison.json',{'families':groups,'seed_order':[2026,2027,2028],
        'road_minus_global_precision_percentage_points':100*(metrics['groups']['expanded_road']['mean_precision_at_20']-metrics['groups']['expanded_global']['mean_precision_at_20']),
        'interpretation':'Descriptive seed comparison on one event; no checkpoint chosen using test scores.'})

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,5.5),sharey=True)
    colors=['#667085','#8e9baf','#a7b2c0','#4d93b6','#35896a','#a0bca5','#166744','#c2b78a']
    y=np.arange(len(groups))
    for panel,key,title in [(0,'precision_at_20','First 20 segment checks'),(1,'distinct_way_precision_at_20','First 20 distinct source-road checks'),(2,'average_precision','Average precision: full ranking')]:
        axis=axes[panel]
        means=[np.mean([metrics['models'][n][key] for n in g['members']]) for g in groups]
        axis.barh(y,means,color=colors,height=.6)
        for i,g in enumerate(groups):
            values=[metrics['models'][n][key] for n in g['members']]
            axis.scatter(values,[i]*len(values),color='#17202a',s=20,zorder=3)
        axis.set_title(title,fontsize=10)
        axis.set_xlim(0,min(1,max(.25,max(metrics['models'][n][key] for g in groups for n in g['members'])*1.1)))
        axis.grid(axis='x',alpha=.2);axis.set_axisbelow(True)
        axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        if panel==0:
            axis.axvline(metrics['prevalence'],color='#b84f4f',linestyle='--',label='Random unit selection')
            axis.legend(fontsize=8,loc='lower right')
    axes[0].set_yticks(y,[g['label'] for g in groups]);axes[0].invert_yaxis()
    fig.suptitle(f'Valencia 2024 | {metrics["roads"]:,} segments, {metrics["flooded"]} mapped flood exposures',fontsize=12)
    fig.text(.02,.02,'Dots are training seeds on the SAME event. Extent-derived labels; adjacent 100m units are correlated. No model selection on this test.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    fig.savefig(OUT/'comparison.png',dpi=170)
    plt.close(fig)

    names=['original_post_logistic','expanded_road_2026','expanded_global_2026']
    ranks={n:rankings(n) for n in names}
    byid={n:{r['segment_id']:r for r in rs} for n,rs in ranks.items()}
    road=ranks['expanded_road_2026'];original=ranks['original_post_logistic']
    road_ids={r['segment_id'] for r in road[:20]};original_ids={r['segment_id'] for r in original[:20]}
    global_ids={r['segment_id'] for r in ranks['expanded_global_2026'][:20]}
    cases=[]
    rules=[('road_only_hit',[r for r in road[:20] if r['label'] and r['segment_id'] not in original_ids]),
           ('focused_only_vs_global',[r for r in road[:20] if r['label'] and r['segment_id'] not in global_ids]),
           ('global_only_vs_focused',[r for r in ranks['expanded_global_2026'][:20] if r['label'] and r['segment_id'] not in road_ids]),
           ('original_only_hit',[r for r in original[:20] if r['label'] and r['segment_id'] not in road_ids]),
           ('road_false_alarm',[r for r in road[:20] if not r['label']]),
           ('road_low_ranked_positive',[r for r in reversed(road) if r['label']])]
    review=OUT/'review';review.mkdir(exist_ok=True)
    _,_,flood_polygons,_,_=geometries()
    from rasterio.features import rasterize
    from affine import Affine
    with zipfile.ZipFile(WORK/'inputs.zip') as archive:
        for kind,selected in rules:
            diverse=[];seen_ways=set()
            for r in selected:
                if r['source_road_id'] not in seen_ways:
                    diverse.append(r);seen_ways.add(r['source_road_id'])
                if len(diverse)==2:break
            for r in diverse:
                source=inputs[r['segment_id']]
                crops=source['crops']
                indices=sorted(set(np.linspace(0,len(crops)-1,min(4,len(crops))).round().astype(int)))
                panel=Image.new('RGB',(560,508),'white');draw=ImageDraw.Draw(panel)
                draw.text((8,6),f'{kind}: {r["segment_id"]} | target={r["label"]}',fill='black')
                draw.text((8,24),f'Mapped wet length {source["flood_length_m"]:.1f}m / {source["length_m"]:.1f}m',fill='black')
                text=' | '.join(f'{n.replace("expanded_","")}: rank {byid[n][r["segment_id"]]["rank"]}' for n in names)
                draw.text((8,43),text,fill='black')
                draw.text((8,62),'Rows: RGB; red road mask; blue flood labels (review only).',fill='black')
                for j,index in enumerate(indices):
                    crop=crops[index];rgb,mask=decode(archive.read(crop['archive_member']))
                    arr=rgb.copy();arr[mask]=(arr[mask].astype(float)*.65+np.array([255,40,20])*.35).astype(np.uint8)
                    panel.paste(Image.fromarray(rgb),(j*140+6,85));panel.paste(Image.fromarray(arr),(j*140+6,222))
                    wet=rasterize([(flood_polygons,1)],out_shape=(128,128),transform=Affine(*crop['transform']),dtype='uint8').astype(bool)
                    labels=rgb.copy();labels[wet]=(labels[wet].astype(float)*.65+np.array([20,140,255])*.35).astype(np.uint8)
                    panel.paste(Image.fromarray(labels),(j*140+6,359))
                filename=f'{kind}_{source["source_road_id"]}_{r["segment_id"].split(":")[-1]}.jpg'
                panel.save(review/filename,quality=95)
                cases.append({'kind':kind,'segment_id':r['segment_id'],'label':r['label'],
                              'source_road_id':source['source_road_id'],'length_m':source['length_m'],
                              'flood_length_m':source['flood_length_m'],'tags':source['tags'],
                              'ranks':{n:byid[n][r['segment_id']]['rank'] for n in names},
                              'image':'review/'+filename})
    save(review/'cases.json',cases)
    from matplotlib.collections import LineCollection
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharex=True,sharey=True)
    for axis,name,title in zip(axes,['original_post_logistic','expanded_road_2026'],['Original post-event','Expanded road-focused, seed 2026']):
        for label,color,width in [(0,'#b9c1c9',.5),(1,'#1675a9',2.0)]:
            lines=[np.asarray(r['geometry_metric'])/1000 for r in inputs.values() if r['label']==label]
            axis.add_collection(LineCollection(lines,colors=color,linewidths=width,label='Mapped flood exposure' if label else 'Mapped clear'))
        selected=[inputs[r['segment_id']] for r in ranks[name][:20]]
        xy=np.array([[LineString(r['geometry_metric']).centroid.x/1000,LineString(r['geometry_metric']).centroid.y/1000] for r in selected])
        axis.scatter(xy[:,0],xy[:,1],s=35,facecolors='none',edgecolors='#d04b1f',linewidths=1.3,label='First 20 checks',zorder=5)
        axis.autoscale_view();axis.set_aspect('equal');axis.set_title(title)
        axis.set_xlabel('UTM zone 30 easting (km)');axis.grid(alpha=.15)
    axes[0].set_ylabel('Northing (km)');axes[1].legend(fontsize=8,loc='upper right')
    fig.suptitle('Algemesi: candidate segments and frozen top-20 queues')
    fig.tight_layout();fig.savefig(OUT/'queue_map.png',dpi=170);plt.close(fig)

    summary=read(OUT/'input_summary.json')
    road_group=metrics['groups']['expanded_road'];global_group=metrics['groups']['expanded_global'];floodnet=metrics['groups']['FloodNet']
    text=["# Valencia independent event results",'',
          f"The expanded road-focused models found **{road_group['found_by_seed']} flooded segments in 20 checks**, averaging **{road_group['mean_precision_at_20']:.1%} precision**. Matched expanded global models found **{global_group['found_by_seed']}**, averaging **{global_group['mean_precision_at_20']:.1%}**. These are three training seeds on one frozen event, not three independent event tests.",'',
          f"The previous FloodNet-assisted checkpoints found **{floodnet['found_by_seed']}**, averaging **{floodnet['mean_precision_at_20']:.1%}**. Compare these held-out results with the earlier selected 80–85% Germany validation performance; validation precision is not an event-independent reliability guarantee.",'',
          '## What was tested','',
          f"The October 2024 flood in **Algemesí, Valencia, Spain**, using CEMS EMSR773 AOI04 and the same 31 October 10:22 UTC GeoEye-1 acquisition. No fitting, threshold tuning, checkpoint selection or new training used this event. All **22 saved post-event checkpoints** scored the same **{metrics['roads']:,} segments**, including **{metrics['flooded']} current mapped flood exposures and {metrics['clear']:,} clear segments**.",'',
          f"The natural positive fraction is **{metrics['prevalence']:.2%}**. Randomly checking 20 segments finds **{metrics['random_expected_hits_at_20']:.2f}** positives on average. The achievable precision@20 ceiling is **{metrics['maximum_precision_at_20']:.0%}**. This is a substantially more discriminating candidate set than Florence's 65 positives out of 66 candidates. The evaluations have different units and labels, so their raw scores should not be treated as directly comparable experiments.",'',
          f"These are fixed **100m road segments**, with tails shorter than 10m excluded. The {metrics['flooded']} positives belong to **{summary['positive_source_ways']} source OSM ways**; all candidates represent **{summary['unique_source_ways']:,} source ways**. Adjacent segments are correlated. A separate sensitivity comparison checks only the first ranked segment from each source way and counts the label of that selected segment. It does not credit flooding elsewhere along the road.",'',
          '## Comparison','',
          'Order within seed lists is 2026, 2027, 2028. All variants use MobileNetV3-Small; no ResNet or EfficientNet comparison has been performed. The original model is a frozen embedding plus logistic head. All values below are descriptive held-out results; no winner was selected for future training.','',
          '| Model family | Flooded / 20 by seed | Mean P@20 | Mean recall@20 | Mean AP | Flooded / 20, distinct source roads |',
          '| --- | --- | ---: | ---: | ---: | --- |']
    for g in groups:
        text.append(f"| {g['label']} | {g['found']} | {g['mean_precision']:.1%} | {g['mean_recall']:.1%} | {g['mean_ap']:.3f} | {g['distinct_found']} |")
    text+=['','![Comparison](results/valencia/comparison.png)','',
           'The primary metric answers: **if an analyst can verify only 20 local road segments, how many mapped flooded segments does the queue identify?** Recall reports the share of all mapped positives found within that budget; AP measures the full ranking. Training loss is not a held-out success metric. Overall accuracy would be misleading here: predicting every segment clear would score '+f"{1-metrics['prevalence']:.2%}"+' accuracy while identifying no flooding. Raw model scores are not calibrated probabilities. The remaining positives after the budget are uninspected positives, not threshold-classifier false negatives.','',
           '## Saved image evidence','',
           'Qualitative examples use seed 2026 for both expanded variants; all seed results remain in the table. This is post-hoc error analysis, not model selection. Cases follow rank rules on distinct source ways: first road-only hits, first original-only hits, first road-model false alarms, and lowest-ranked positives. Review full-unit crop sequences rather than assuming the middle crop represents the target. The label describes mapped exposure somewhere on a segment; individual crops may show a dry portion.','',
           '![Candidate roads and first 20 checks](results/valencia/queue_map.png)','']
    for c in cases:
        text.append(f"- [{c['kind']}: {c['segment_id']}](results/valencia/{c['image']}) — target {c['label']}; mapped wet length {c['flood_length_m']:.1f}m; original/expanded-road/expanded-global ranks {c['ranks'][names[0]]}/{c['ranks'][names[1]]}/{c['ranks'][names[2]]}.")
    text+=['','Visual interpretations are hypotheses. The blue flood-map row is for post-hoc review only and never enters model inputs. Extent labels are not independent direct road passability observations. Preserve apparent disagreements; do not relabel the test after viewing model errors.','',
           '## Limits and next research step','',
           'This is an **extent-derived inundation exposure** test. Clear means no mapped current flood or flood trace within the analysed footprint, not independently verified drivable pavement. CEMS metadata lists 2m imagery used in delineation. Maxar pansharpened visual pixels are delivered on a 0.305m grid, but native GSD is about 0.75–0.76m and off-nadir viewing is about 42 degrees. Boundary errors, untagged elevated roads, clouds, and image/vector registration remain possible. Tagged bridges/tunnels and explicit not-analysed areas were excluded before scoring. No flood labels enter geometry masks.','',
           'Keep Valencia outside all future fitting and selection. The next useful development work is geographically varied, directly checked local road labels with difficult clear examples near water, plus label/alignment audits. Select models using multiple development events and then evaluate on another untouched event. A larger backbone alone cannot resolve uncertain targets or geographic shift. More compute is useful only when testing a predefined training comparison.','',
           '## Preservation and reproducibility','',
           'All **4,008 previous result-file hashes and all 22 checkpoint hashes** matched their frozen references. The prior Florence audit also independently passed without changing any files. Every new full ranking, top-20 export, distinct-source-road shortlist, candidate ID/label, rank order and AP was independently audited. Training/validation event and ID separation was checked. CPU inference used PyTorch '+read(OUT/'execution.json')['torch']+'.','',
           'Read [protocol](results/valencia/protocol.json), [pre-inference supplement](results/valencia/supplement.json), [input QA](results/valencia/input_qa.jpg), [metrics](results/valencia/metrics.json), [verification](results/valencia/verification.json), [image cases](results/valencia/review/cases.json), and [image source URLs and hashes](results/valencia/image_assets.json). Local RGB/mask inputs are stored losslessly in `work/valencia/inputs.zip`; raw vector/road/source snapshots are preserved in `data/valencia/` and kept outside Git. Published outputs and their freeze manifest are under `results/valencia/`. `valencia_test.py audit` is read-only after completion; do not rerun completed evaluations.','',
           'Sources: [European Union Copernicus EMS](https://mapping.emergency.copernicus.eu/activations/EMSR773/), [Maxar Open Data, CC-BY-NC-4.0](https://maxar-opendata.s3.amazonaws.com/events/Floods-Spain-Oct24/collection.json), [OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright). Source screening and unit-selection limitations are documented in [the plan](VALENCIA_TEST_PLAN.md).']
    (ROOT/'VALENCIA_RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    print(json.dumps({'report':'VALENCIA_RESULTS.md','road':road_group,'global':global_group,'cases':len(cases)}),flush=True)


if __name__=='__main__':
    main()
