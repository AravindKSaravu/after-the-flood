"""Read-only error audit from saved native masks, bit-packed predictions and RGB sources."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt

from matched_common import ROOT,SPEC,read,save,sha

OUT=ROOT/'results/francine_audit'
SOURCE=SPEC/'heldout'
MODELS=[f'{family}_{seed}' for family in ['frozen','tuned'] for seed in [2026,2027,2028]]


def protected():
    reference=dict(read(SPEC/'historical_reference.json'))
    reference.update({(SOURCE/name).relative_to(ROOT).as_posix():digest for name,digest in read(SOURCE/'published_lock.json').items()})
    reference[(SOURCE/'published_lock.json').relative_to(ROOT).as_posix()]=sha(SOURCE/'published_lock.json')
    for r in read(SOURCE/'selected_checkpoints.json').values():
        path=ROOT/'work/matched_roads/rutgers/1364923/runs'/Path(r['path']).parent.name/'best.pt'
        reference[path.relative_to(ROOT).as_posix()]=r['sha256']
    for name,digest in reference.items():assert sha(ROOT/name)==digest,name
    return reference


def select_examples(data,all_metrics):
    representative={r['id']:r for r in all_metrics['tuned_2026']};control={r['id']:r for r in all_metrics['frozen_2026']}
    positive=[r for r in data if r['positive_pixels']>0];negative=[r for r in data if r['positive_pixels']==0 and r['clear_pixels']>0]
    selected=[];seen=set()
    def add(group,key,count,reason):
        for r in sorted(group,key=lambda r:(-key(r),r['id'])):
            if r['id'] in seen:continue
            seen.add(r['id']);selected.append({'id':r['id'],'reason':reason,'metrics':representative[r['id']],'frozen_metrics':control[r['id']]})
            if sum(v['reason']==reason for v in selected)>=count:break
    add(positive,lambda r:representative[r['id']]['fn'],2,'Largest missed flooded-pixel counts, tuned2026')
    add(negative,lambda r:representative[r['id']]['fp'],3,'Largest false-alarm pixel counts on clear-only images, tuned2026')
    add(positive,lambda r:representative[r['id']]['tp']-control[r['id']]['tp'],2,'Largest flooded-pixel gains over matched frozen2026')
    add(positive,lambda r:control[r['id']]['tp']-representative[r['id']]['tp'],2,'Largest flooded-pixel losses versus matched frozen2026')
    add(positive,lambda r:representative[r['id']]['tp'],1,'Large true-positive example, tuned2026')
    add(positive,lambda r:int(hashlib.sha256(('francine-audit-positive-v1:'+r['id']).encode()).hexdigest(),16),4,'Fixed-hash sample among positive images, independent of model score')
    for i,r in enumerate(selected,1):r['case']=i
    return selected


def analyze():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'inputs_before.json').exists(),'Audit already started; use subsequent stages'
    reference=protected();save(OUT/'inputs_before.json',reference)
    data=read(SOURCE/'test_manifest.json');models=read(SOURCE/'metrics.json')['models']
    all_metrics={m:read(SOURCE/(m+'-image_metrics.json')) for m in MODELS}
    save(OUT/'selected_examples.json',select_examples(data,all_metrics))
    summary={}
    for m,values in all_metrics.items():
        pos=[r for r in values if r['tp']+r['fn']];clear=[r for r in values if not(r['tp']+r['fn'])]
        summary[m]={'positive_images':len(pos),'zero_hit_positive_images':sum(r['tp']==0 for r in pos),
            'under_10_percent_recall_positive_images':sum(r['recall']<.1 for r in pos),
            'clear_only_images_with_false_alarms':sum(r['fp']>0 for r in clear),
            'fp_on_clear_only_images':sum(r['fp'] for r in clear),
            'fraction_of_fp_on_clear_only_images':sum(r['fp'] for r in clear)/models[m]['fp'],
            'fraction_of_fn_in_10_largest_misses':sum(sorted((r['fn'] for r in pos),reverse=True)[:10])/models[m]['fn']}
    with np.load(SOURCE/'probability_histograms.npz') as f:
        for m in MODELS:
            h=f[m];summary[m]['flood_score_below_005']=float(h[1,:500].sum()/h[1].sum())
            summary[m]['flood_score_below_050']=float(h[1,:5000].sum()/h[1].sum())
    save(OUT/'image_and_score_diagnostics.json',summary)
    indices={m:read(SOURCE/'predictions'/(m+'-index.json')) for m in MODELS}
    handles={m:(SOURCE/'predictions'/(m+'.bin')).open('rb') for m in MODELS}
    totals={m:np.zeros(4,np.int64) for m in MODELS};bands={};consensus={'flood_pixels':0,'missed_by_all_tuned':0,'missed_by_all_six':0,'clear_pixels':0,'false_alarm_all_tuned':0}
    # Native-coordinate bands; distances are pixels, NOT physical metres.
    for group in ['flood_boundary_le8','flood_interior_gt8','road_support_dist_le8','road_support_dist_gt8','tile_seam_le16','away_from_tile_seam']:
        bands[group]={m:np.zeros(4,np.int64) for m in MODELS}
    try:
        for i,r in enumerate(data):
            item=indices[MODELS[0]][i];lp=SOURCE/item['label_file'];assert sha(lp)==r['labels_sha256']
            with Image.open(lp) as f:label=np.array(f)
            known=(label==3)|(label==4);truth=label[known]==4;pred={}
            for m in MODELS:
                idx=indices[m][i];assert idx['id']==r['id'] and idx['known_pixels']==len(truth)
                handles[m].seek(idx['offset']);payload=handles[m].read(idx['bytes'])
                pred[m]=np.unpackbits(np.frombuffer(payload,np.uint8),bitorder='little')[:len(truth)].astype(bool)
                b=pred[m];totals[m]+=np.array([(b&truth).sum(),(b&~truth).sum(),(~b&truth).sum(),(~b&~truth).sum()])
            consensus['flood_pixels']+=int(truth.sum());consensus['clear_pixels']+=int((~truth).sum())
            consensus['missed_by_all_tuned']+=int((truth & ~np.logical_or.reduce([pred[m] for m in MODELS if m.startswith('tuned')])).sum())
            consensus['missed_by_all_six']+=int((truth & ~np.logical_or.reduce(list(pred.values()))).sum())
            consensus['false_alarm_all_tuned']+=int((~truth & np.logical_and.reduce([pred[m] for m in MODELS if m.startswith('tuned')])).sum())
            if known.any():
                road_dist=distance_transform_edt(known)[known]
                yy,xx=np.nonzero(known);seam=(np.minimum(abs(yy-512),abs(xx-512))<=16)
                masks={'road_support_dist_le8':road_dist<=8,'road_support_dist_gt8':road_dist>8,
                       'tile_seam_le16':seam,'away_from_tile_seam':~seam}
                if truth.any():
                    flood_dist=distance_transform_edt(label==4)[known]
                    masks.update(flood_boundary_le8=truth&(flood_dist<=8),flood_interior_gt8=truth&(flood_dist>8))
                for group,subset in masks.items():
                    y=truth[subset]
                    for m in MODELS:
                        b=pred[m][subset];bands[group][m]+=np.array([(b&y).sum(),(b&~y).sum(),(~b&y).sum(),(~b&~y).sum()])
            if i%250==0:print({'native_labels_and_saved_predictions_audited':i,'total':len(data)},flush=True)
    finally:
        for f in handles.values():f.close()
    for m,values in totals.items():assert values.tolist()==[models[m][k] for k in ['tp','fp','fn','tn']],m
    save(OUT/'native_pixel_diagnostics.json',{'consensus':consensus,'bands':{g:{m:dict(zip(['tp','fp','fn','tn'],map(int,c))) for m,c in mm.items()} for g,mm in bands.items()},
        'all_six_original_confusion_counts_reproduced':True,'band_units':'native image pixels; no GSD assumed',
        'caution':'Observational post-test diagnostics, not re-scored models or causal effects. No thresholds changed.'})
    print(consensus,flush=True)


def fetch():
    import matched_test
    matched_test.RAW=ROOT/'data/francine_audit'
    source=read(SPEC/'fwisd_files.json');provider={r['id']:r for r in source['pairs']};manifest={r['id']:r for r in read(SOURCE/'test_manifest.json')}
    records=[]
    for r in read(OUT/'selected_examples.json'):
        record=provider[r['id']]['image'];path=matched_test.download(record,source)
        assert sha(path)==manifest[r['id']]['image_sha256']
        records.append({**r,'image':path.relative_to(ROOT).as_posix(),'image_sha256':sha(path)})
        save(OUT/'image_sources.json',records)
        print({'audit_rgb_fetched':len(records),'id':r['id']},flush=True)


def render():
    records=read(OUT/'image_sources.json');examples=OUT/'examples';examples.mkdir(exist_ok=True)
    lookup={m:{r['id']:r for r in read(SOURCE/'predictions'/(m+'-index.json'))} for m in ['tuned_2026','frozen_2026']}
    font_path=Path('C:/Windows/Fonts/arial.ttf')
    font=ImageFont.truetype(str(font_path),18) if font_path.exists() else ImageFont.load_default()
    colors={0:(35,190,220),1:(235,55,45)}
    for record in records:
        with Image.open(ROOT/record['image']) as f:rgb=np.array(f.convert('RGB'))
        idx=lookup['tuned_2026'][record['id']]
        with Image.open(SOURCE/idx['label_file']) as f:label=np.array(f)
        known=(label==3)|(label==4);y=label[known]==4;preds={}
        for model in lookup:
            ix=lookup[model][record['id']]
            with (SOURCE/'predictions'/(model+'.bin')).open('rb') as f:f.seek(ix['offset']);payload=f.read(ix['bytes'])
            preds[model]=np.unpackbits(np.frombuffer(payload,np.uint8),bitorder='little')[:len(y)].astype(bool)
        panels=[('RGB acquisition',rgb.copy()),('Publisher: red flooded; cyan clear',rgb.copy()),('Tuned2026: magenta miss; yellow alarm',rgb.copy()),('Frozen2026: magenta miss; yellow alarm',rgb.copy())]
        for val,col in [(3,colors[0]),(4,colors[1])]:
            mask=label==val;panels[1][1][mask]=(.5*rgb[mask]+.5*np.array(col)).astype(np.uint8)
        for panel,model in zip(panels[2:],['tuned_2026','frozen_2026']):
            p=preds[model];native=np.zeros(label.shape,np.uint8);code=np.zeros(len(y),np.uint8)
            code[y&~p]=1;code[~y&p]=2;code[y&p]=3;native[known]=code
            for cls,color in [(1,[230,25,220]),(2,[255,220,0]),(3,[20,220,70])]:
                mask=native==cls;panel[1][mask]=(.4*rgb[mask]+.6*np.array(color)).astype(np.uint8)
        figure=Image.new('RGB',(1400,1560),'white');draw=ImageDraw.Draw(figure)
        draw.text((12,8),f'Case {record["case"]:02d}: {record["id"]} | native labels/predictions, displayed at 700px',font=font,fill='black')
        for i,(title,picture) in enumerate(panels):
            x=(i%2)*700;top=45+(i//2)*730
            draw.text((x+8,top),title,font=font,fill='black');figure.paste(Image.fromarray(picture).resize((700,700)),(x,top+25))
        draw.text((12,1530),'Green: true flooded hit. Unlabelled pixels are unscored. No new inference or relabelling.',font=font,fill='black')
        figure.save(examples/f'case-{record["case"]:02d}.jpg',quality=94)
    print('Native saved-prediction figures exported',flush=True)


def verify():
    reference=read(OUT/'inputs_before.json')
    for name,digest in reference.items():assert sha(ROOT/name)==digest,name
    sources=read(OUT/'image_sources.json')
    for r in sources:assert sha(ROOT/r['image'])==r['image_sha256'],r['id']
    save(OUT/'preservation.json',{'passed':True,'protected_files_unchanged':len(reference),'historical_reference_files':4400,
        'original_rgb_source_files_verified':len(sources),
        'new_scientific_training':False,'new_model_inference':False,'thresholds_or_labels_changed':False,
        'source_lock_sha256':sha(SOURCE/'published_lock.json')})
    print('All protected evaluations and six checkpoints unchanged',flush=True)


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    diagnostic=read(OUT/'image_and_score_diagnostics.json');native=read(OUT/'native_pixel_diagnostics.json')
    development=ROOT/'work/matched_roads/rutgers/1364923'
    assert sha(development/'train.jsonl')==read(development/'development_lock.json')['train.jsonl']
    config=read(development/'runs/tuned-2026/config.json')
    assert sha(development/'train.jsonl')==config['train_sha256']
    train=[json.loads(line) for line in (development/'train.jsonl').read_text().splitlines()]
    training={}
    for event in sorted({r['event'] for r in train}):
        rs=[r for r in train if r['event']==event]
        training[event]={'crops':len(rs),'source_groups':len({r['source_group'] for r in rs}),
            'positive_crops':sum(r['positive_pixels']>0 for r in rs),'positive_source_groups':len({r['source_group'] for r in rs if r['positive_pixels']}),
            'positive_pixel_fraction_before_balanced_sampling':sum(r['positive_pixels'] for r in rs)/sum(r['positive_pixels']+r['clear_pixels'] for r in rs)}
    save(OUT/'training_support.json',training)
    save(OUT/'training_source_verification.json',{'manifest_sha256':sha(development/'train.jsonl'),'matches_frozen_development_lock_and_checkpoint_config':True})
    cases=read(OUT/'image_sources.json');cons=native['consensus']
    observations={
        1:'Flooded publisher polygon covers exposed asphalt, lane markings, cars and a side access. Tuned2026 marks all279097road-labelled pixels clear. Strong label-policy/visible-surface disagreement; shallow water or segment-level context cannot be adjudicated from this review.',
        2:'Dark water or wet appearance is visible along portions of the road and side access; other pavement and markings remain visible. Tuned2026 hits9.3%of flood-labelled pixels, frozen2026 more. This includes a genuine visible-water detection difficulty alongside broad segment labels.',
        3:'Broad clear-road-labelled corridor crosses very dark canopy/shadow; much of the road surface cannot be confirmed visually. Both models flag most of this support. Darkness/water/shadow confusion is plausible; attribution is not proved and the label/visibility needs independent review.',
        4:'Clear-road-labelled diagonal corridor crosses grass, tracks and shadow. The model flags large portions. Road identity and unobscured surface are uncertain; this is not evidence for silently changing the clear label.',
        5:'Another dark canopy corridor labelled clear produces a large false alarm. Its appearance resembles case03; these crops cannot be counted as independent geographic road failures.',
        6:'A narrow dark or muddy wedge at the right end of an otherwise light unpaved road is labelled flooded. Tuned2026 captures43.3%, a modest localized gain over the frozen control, but still misses most of that small labelled region.',
        7:'Road/access next to buildings and a vehicle is extremely dark. Tuned2026 improves slightly but recalls only4.7%of flooded-labelled pixels. RGB alone cannot reliably distinguish all water, shadow and exposed dark surface here.',
        8:'Strong water glint runs along the paved-road edge and an access road appears wet. Tuned2026 misses large parts; the frozen control catches more. Partial exposure and visible pavement coexist within the flooded polygon.',
        9:'Water glint and dark inundated-looking road margins are visible beside the lane markings. Tuned2026 recalls59.2%; frozen2026recalls most of the labelled strip. Fine-tuning loses visible-water detections, so label ambiguity is not the sole explanation.',
        10:'Strongly reflective roadside water is detected well: tuned2026recall93.2%. This illustrates success on a conspicuous appearance cue, not uniformly good transfer.',
        11:'A localized brown water-like patch at the entrance to a driveway is labelled flooded; the main paved road is labelled clear. Both models miss the entire positive area. This is a clear localized visual miss at a road/access transition.',
        12:'Main road is labelled clear while a shadowed access strip is labelled flooded. Both models miss the access. The dark region and its surroundings make visual adjudication uncertain.',
        13:'Only a small road strip at the top of a dark residential scene is labelled flooded. Both models miss it; broad scene darkness alone does not ensure a high flood score.',
        14:'Dark road/access strips near vehicles, boats and structures are labelled flooded. Both methods find scattered patches while missing most of the area. Surface visibility and partial water exposure require review.'}
    save(OUT/'visual_review.json',{'reviewer':'Codex visual inspection, not independent human ground truth',
        'label_changes':False,'notes':{str(k):v for k,v in observations.items()},
        'selection':'2 largest misses,3 largest clear-only false alarms,2 gains,2 losses,1large hit,4fixed-hash positive-image samples; seed2026 fixed, no new winner selected'})
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20)
    contact=Image.new('RGB',(1260,1490),'white');draw=ImageDraw.Draw(contact)
    titles={1:'Miss + label ambiguity: exposed pavement labelled flooded',9:'Visible-water miss: tuned catches less than frozen',3:'False alarm: dark/obscured corridor labelled clear'}
    for row,num in enumerate([1,9,3]):
        y=20+row*470;draw.text((8,y),f'Case {num:02d}: '+titles[num],font=font,fill='black')
        original=Image.open(OUT/'examples'/f'case-{num:02d}.jpg')
        for col,(name,crop) in enumerate([('Acquisition RGB',(0,70,700,770)),('Publisher road labels',(700,70,1400,770)),('Saved tuned2026errors',(0,800,700,1500))]):
            draw.text((col*420+8,y+28),name.replace('tuned2026errors','tuned2026 errors'),font=font,fill='black')
            contact.paste(original.crop(crop).resize((420,420)),(col*420,y+53))
    draw.text((8,1460),'Labels: red flooded, cyan clear | Errors: magenta miss, yellow alarm, green hit',font=font,fill='black')
    contact.save(OUT/'overview.jpg',quality=94)
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    grid=np.linspace(0,1,10001)
    separation={}
    with np.load(SOURCE/'probability_histograms.npz') as f:
        for family,color in [('frozen','#517ca0'),('tuned','#c65e36')]:
            values=[np.r_[0,np.cumsum(f[f'{family}_{s}'][1])/f[f'{family}_{s}'][1].sum()] for s in [2026,2027,2028]]
            axes[0].plot(grid,np.mean(values,axis=0)*100,label=f'Francine {family}',color=color,lw=2)
        for seed in [2026,2027,2028]:
            h=f[f'tuned_{seed}'].astype(float);pairs=h[0].sum()*h[1].sum();before=np.cumsum(h[0])-h[0]
            lower=float((h[1]*before).sum()/pairs);ties=float((h[0]*h[1]).sum()/pairs)
            separation[f'tuned_{seed}']={'binned_pairwise_ranking_concordance':lower+.5*ties,
                'lower_bound_unknown_within_bin_order':lower,'upper_bound_unknown_within_bin_order':lower+ties,
                'clear_score_below_005':float(h[0,:500].sum()/h[0].sum())}
    save(OUT/'score_separation.json',{'models':separation,'purpose':'Post-hoc ranking diagnostic from saved10000-bin histograms, not a revised registered benchmark',
        'caution':'Bounds describe unresolved within-bin ordering, not sampling confidence intervals. No threshold selected.'})
    for event,color in [('Hurricane Ian 2022','#54834e'),('Hurricane Laura 2020','#935e99')]:
        curves=[]
        for seed in [2026,2027,2028]:
            with np.load(ROOT/f'work/matched_roads/rutgers/1364923/runs/tuned-{seed}/validation_histograms.npz') as f:
                h=f[event][1];curves.append(np.r_[0,np.cumsum(h)/h.sum()])
        axes[0].plot(grid,np.mean(curves,axis=0)*100,label=f'Validation {event.split()[1]} tuned',color=color,ls='--')
    axes[0].axvspan(.8,.85,color='gray',alpha=.15,label='Fixed test thresholds 0.80–0.85')
    axes[0].set(xlabel='Saved flood score (uncalibrated)',ylabel='Labelled flooded pixels below score (%)',title='Most misses have very low flood scores',xlim=(0,1),ylim=(0,100));axes[0].legend(fontsize=8)
    groups=['flood_boundary_le8','flood_interior_gt8','tile_seam_le16','away_from_tile_seam'];means=[]
    for group in groups:
        ms=native['bands'][group];means.append(mean(ms[f'tuned_{s}']['tp']/(ms[f'tuned_{s}']['tp']+ms[f'tuned_{s}']['fn']) for s in [2026,2027,2028])*100)
    axes[1].bar(range(4),means,color=['#a26c8b','#5c859d','#a26c8b','#5c859d'])
    axes[1].set(xticks=range(4),xticklabels=['Flood label\nboundary ≤8px','Flood label\ninterior >8px','Tile seam\nwithin 16px','Away from\ntile seam'],ylabel='Mean saved tuned-model recall (%)',ylim=(0,100),title='Wide interiors also have low recall')
    for i,v in enumerate(means):axes[1].text(i,v+2,f'{v:.1f}%',ha='center',fontsize=9)
    fig.supxlabel('Read-only, post-test diagnostics of saved outputs. Distances are native pixels, not metres; no thresholds changed.',fontsize=9)
    fig.savefig(OUT/'diagnostics.png',dpi=160);plt.close(fig)
    tuned=[diagnostic[f'tuned_{s}'] for s in [2026,2027,2028]]
    lines=['# Why Francine flooded-road pixels were missed','',
        'This audit finds weak cross-event discrimination, limited positive training diversity, and unresolved target/visibility disagreements. It does not identify one causal failure or establish that labels alone explain the result. All evaluations remain frozen.',
        '', '![Three illustrative saved-prediction errors](overview.jpg)','',
        '## Evidence from the frozen outputs','',
        f'- **{100*cons["missed_by_all_tuned"]/cons["flood_pixels"]:.1f}% of flooded-labelled pixels were missed by all three tuned models**; {100*cons["missed_by_all_six"]/cons["flood_pixels"]:.1f}% were missed by all six models. This is a shared transfer failure, not just one unlucky seed.',
        f'- **{100*mean(v["flood_score_below_005"] for v in tuned):.1f}%** of flooded-labelled pixels scored below0.05; **{100*mean(v["flood_score_below_050"] for v in tuned):.1f}%** scored below0.50 (three-seed means from saved histograms). Thus most misses are not simply just below the high0.80/0.85cutoffs. These are descriptive score fractions, not a newly selected threshold or revised evaluation.',
        '- Score ordering also transfers weakly: the post-hoc binned pairwise concordances are0.590,0.605and0.649for tuned2026/2027/2028(random ordering0.5). A conservative bound allowing any order inside the saved bins is0.556–0.657across these models. This is a histogram-derived audit diagnostic, not an additional registered model-selection metric; the bound is not a confidence interval. It supports investigating discrimination as well as calibration.',
        '- Tuned2026 misses all flooded pixels in180/243positive images. Corresponding counts for the other seeds are '+str([diagnostic[f'tuned_{s}']['zero_hit_positive_images'] for s in [2027,2028]])+'. Per-model ten largest misses contain about15%of false-negative pixels, so a few examples do not explain the entire collapse.',
        f'- Flood-labelled interiors more than8native pixels from the boundary still have only **{means[1]:.1f}%mean recall** versus{means[0]:.1f}%at the boundary. Away from the four-tile stitching seam, recall is{means[3]:.1f}%. Only{100*(native["bands"]["tile_seam_le16"]["tuned_2026"]["tp"]+native["bands"]["tile_seam_le16"]["tuned_2026"]["fn"])/cons["flood_pixels"]:.1f}%of positive pixels lie within16pixels of the seam. Boundary/resizing effects may contribute but do not explain the bulk of interior misses.',
        f'- **{100*mean(v["fraction_of_fp_on_clear_only_images"] for v in tuned):.1f}%of false-positive pixels are in images with no flooded-road labels**. The largest examples are dark/obscured corridors. Attribution to shadows is a visual hypothesis, not a measured causal effect.',
        '', '![Saved score and spatial error diagnostics](diagnostics.png)','',
        '## Training support is smaller than the patch count suggests','',
        '| Development source | Retained crops | Flood-positive crops | Groups containing positives | Positive share of known pixels before balanced sampling |',
        '| --- | ---: | ---: | ---: | ---: |']
    for event,r in sorted(training.items()):lines.append(f'|{event}|{r["crops"]}|{r["positive_crops"]}|{r["positive_source_groups"]}|{r["positive_pixel_fraction_before_balanced_sampling"]:.2%}|')
    lines+=['', 'Harvey groups are orthomosaic scenes; Jiujiang groups are original-frame filename groups. Neither is a count of independent geographic roads. Both sources together represent only two training flood events. The sampler already balances events and positive-containing versus clear crops; this repeats the limited positive pool rather than creating new event diversity. Pixel counts above are before that sampling and do not directly describe optimizer minibatch prevalence.',
        '', '## What the images show','',
        'Cases01/02/08/09show road-aligned masks, so these views do not suggest a uniform coordinate shift. Some flood-labelled areas include clearly exposed pavement and cars, while others have visible water/glint or localized brown water. The publisher defines flooded roads as partially or entirely water-covered **segments**; that is not necessarily a precise visible-water mask. Cases03–05include clear-labelled corridors where the surface cannot be confidently seen. Label semantics and visibility need independent adjudication. No mask has been corrected here.',
        '', 'The arrays are ordinary L-mode0–11class-index masks, not RGB palettes. IDs3/4follow the pinned publisher card; all14RGB samples match the original pre-inference SHA256digests. This rules out a new audit download/decoding mix-up in those samples, not undocumented publisher mistakes.',
        '', '|Case|Image ID|Why selected|Tuned recall|False-alarm pixels|Visual observation|', '|---|---|---|---:|---:|---|']
    for r in cases:
        recall=r['metrics']['recall'];recall='n/a' if recall is None else f'{recall:.1%}'
        lines.append(f'|[{r["case"]:02d}](examples/case-{r["case"]:02d}.jpg)|{r["id"]}|{r["reason"]}|{recall}|{r["metrics"]["fp"]:,}|{observations[r["case"]]}|')
    lines+=['', 'These are Codex visual observations, not independently adjudicated flood truth. Extreme-error examples are intentionally selected, while four additional positive images use a fixed hash independent of scores. Seed2026is the fixed representative, not a test-selected winner. The public train/val directory names are not this project’s split: the whole Francine event remained held out.',
        '', '## Fix next, in priority order','',
        '1. **Define and review the target on development data.** Separate visible water on pavement, partially flood-affected road segments, and obscured/uncertain road support. Have independent reviewers inspect masks with acquisition RGB, record disagreements, and confirm released integer-class definitions. Freeze Francine unchanged; do not train or recalibrate on its audit cases.',
        '2. **Add genuinely new flooded-road scenes/events.** The185Jiujiang positive patches come from26frame groups, and every Harvey-positive crop comes from one orthomosaic group. Prioritize verified inundated roads, partial flooding, reflective water, shaded but clear roads and obscured corridors across new events. More clear crops or repeated epochs do not resolve this narrow positive support.',
        '3. **Use more independent-event validation to test score transfer.** Ian/Laura recall constraints did not transfer to Francine. Run event-held-out development folds, inspect per-event precision/recall and reliability, and freeze calibration/thresholds before another untouched event. Do not optimize a threshold on Francine; the saved score distribution shows low-scored positives are the main issue.',
        '4. **Then compare resolution, decoder and backbone under matched controls.** Inputs compress512native pixels to256and the finest decoder features have an8-input-pixel stride (about16native pixels), while the physical GSD is unknown. Test higher-resolution/stride4decoding and scale normalization on development data, followed by a matched stronger-encoder control. Interiors already fail badly, so compute/backbone capacity is not established as the dominant limitation.',
        '', 'No new training, inference, probability scoring, threshold selection or labels were produced by this audit. Every figure reconstructs the frozen native binary predictions. Quantitative diagnostics scan all3750native masks and reproduce all six original confusion matrices. The new slices are post-test descriptions, not new benchmarks or causal experiments. No uncertainty intervals treat correlated pixels as independent samples.',
        '', 'Verification: [preservation](preservation.json), [protected file references](inputs_before.json), [native counts](native_pixel_diagnostics.json), [image/score summaries](image_and_score_diagnostics.json), [source checksums](image_sources.json), [review notes](visual_review.json).',
        '', 'Source provenance: [pinned FWISD dataset card](https://huggingface.co/datasets/kevinxue112/FWISD/blob/dc0bf1936e218b84363ae4edc068f0909e138a9b/README.md). Card class3is Road-Passable;4is Road-Flooded. Its reviewer claims are publisher documentation, not independent validation by this audit. The data are CC-BY-NC4.0; examples are attributed to FWISD/NOAA as identified by the provider.']
    text='\n'.join(lines)+'\n'
    # Improve prose spacing without modifying source IDs or image filenames.
    for old,new in [('below0.','below 0.'),('high0.80/0.85cutoffs','high 0.80/0.85 cutoffs'),('in180/243positive','in 180/243 positive'),('about15%of','about 15% of'),('than8native','than 8 native'),('%mean','% mean'),('versus7.7%at','versus 7.7% at'),('is9.5%','is 9.5%'),('%of','% of'),('within16pixels','within 16 pixels'),('all14RGB','all 14 RGB'),('L-mode0–11class','L-mode 0–11 class'),('IDs3/4follow','IDs 3/4 follow'),('SHA256digests','SHA256 digests'),('Seed2026is','Seed 2026 is'),('The185Jiujiang','The 185 Jiujiang'),('from26frame','from 26 frame'),('compress512native','compress 512 native'),('to256and','to 256 and'),('an8-input','an 8-input'),('about16native','about 16 native'),('stride4decoding','stride 4 decoding'),('all3750native','all 3,750 native'),('class3is','class 3 is'),(';4is','; 4 is'),('Tuned2026','Tuned 2026'),('tuned2026','tuned 2026'),('frozen2026','frozen 2026'),('Cases01/02/08/09show','Cases 01/02/08/09 show'),('Cases03–05include','Cases 03–05 include'),('all279097road','all 279,097 road'),('hits9.3%','hits 9.3%'),('captures43.3%','captures 43.3%'),('only4.7%','only 4.7%'),('recalls59.2%','recalls 59.2%'),('recall93.2%','recall 93.2%'),('case03','case 03'),('Only6.7%','Only 6.7%'),('are0.590,0.605and0.649for','are 0.590, 0.605 and 0.649 for '),('2028(random ordering0.5)','2028 (random ordering 0.5)'),('is0.556–0.657across','is 0.556–0.657 across')]:text=text.replace(old,new)
    (OUT/'README.md').write_text(text,encoding='utf8')
    (ROOT/'FRANCINE_AUDIT.md').write_text('# Francine frozen-output error audit\n\nRead [the full audit with 14 examples and next steps](results/francine_audit/README.md).\n\nThe main findings are narrow positive training diversity, strong low-score transfer failure, and unresolved road-segment/visible-water annotation differences. About 84.8% of flooded-labelled pixels were missed by all three tuned seeds. Frozen results, labels, thresholds and six checkpoints remain unchanged.\n',encoding='utf8')
    verify()
    save(OUT/'audit_outputs.json',{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='audit_outputs.json'})
    print('Read-only Francine audit report complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['analyze','fetch','render','verify','report']);args=parser.parse_args()
    {'analyze':analyze,'fetch':fetch,'render':render,'verify':verify,'report':report}[args.stage]()
