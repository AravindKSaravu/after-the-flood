"""Post-hoc source/input audit. Never changes predictions, labels or checkpoints."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from affine import Affine
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from shapely.geometry import LineString,box
from shapely import get_parts
from shapely.strtree import STRtree
from sklearn.metrics import roc_auc_score

from distinct_common import ROOT,SPEC,WORK,read,save,sha,historical
from distinct_porto import PORTO,geometry,candidates

OUT=ROOT/'results/brazil_audit'
SCRATCH=ROOT/'work/brazil_audit'
HELD=SPEC/'heldout'


def snapshot():
    OUT.mkdir(exist_ok=True);SCRATCH.mkdir(exist_ok=True)
    path=OUT/'frozen_reference.json'
    if not path.exists():
        reference={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'results').rglob('*')
                   if p.is_file() and OUT not in p.parents}
        for v in read(HELD/'selected_checkpoints.json').values():
            p=WORK/'rutgers/1362432/runs'/Path(v['path']).parent.name/'best.pt'
            assert sha(p)==v['sha256'];reference[p.relative_to(ROOT).as_posix()]=v['sha256']
        save(path,reference)
    reference=read(path)
    for name,digest in reference.items():assert sha(ROOT/name)==digest,name
    historical(local=True)
    return reference


def image_grid(opened,footprints,valid,bounds,pixels):
    left,bottom,right,top=bounds;scale=(right-left)/pixels
    grid=Affine(scale,0,left,0,-scale,top)
    rgb=np.full((pixels,pixels,3),128,dtype=np.uint8);observed=np.zeros((pixels,pixels),bool)
    region=box(*bounds)
    for src,footprint in zip(opened,footprints):
        g=footprint.intersection(valid)
        if not g.intersects(region):continue
        mask=rasterize([(g,1)],out_shape=(pixels,pixels),transform=grid,dtype='uint8').astype(bool)&~observed
        if not mask.any():continue
        win=from_bounds(*bounds,transform=src.transform)
        inside=win.col_off>=0 and win.row_off>=0 and win.col_off+win.width<=src.width and win.row_off+win.height<=src.height
        data=src.read((1,2,3),window=win,out_shape=(3,pixels,pixels),resampling=Resampling.bilinear,boundless=not inside).transpose(1,2,0)
        rgb[mask]=data[mask];observed|=mask
    return rgb,observed,grid


def main():
    reference=snapshot();source=read(SPEC/'test_sources.json')
    for name,digest in source['files'].items():assert sha(ROOT/name)==digest
    for name,v in source['imagery'].items():assert sha(PORTO/name)==v['sha256']
    data=read(HELD/'test_manifest.json');byid={r['segment_id']:r for r in data}
    cache=SCRATCH/'regenerated_candidates.json'
    if cache.exists():regenerated=read(cache)
    else:
        print('Reconstructing frozen geographic candidate/label rules...',flush=True)
        regenerated,exclusions=candidates();save(cache,regenerated)
        regenerated=read(cache)  # Normalize geometry tuples to their frozen JSON form.
    frozen=read(SPEC/'test_candidates.json')
    assert regenerated==frozen,'Frozen candidate/label reconstruction differs'
    print(json.dumps({'candidate_labels_reproduced':len(regenerated)}),flush=True)
    with (HELD/'top2_bce_2026_predictions.csv').open(newline='') as f:pred=list(csv.DictReader(f))
    scores={r['segment_id']:{'rank':int(r['rank']),'score':float(r['score'])} for r in pred}
    queue=read(HELD/'evidence/index.json');queue_ids={r['segment_id'] for r in queue}
    sample=[];reasons={}
    def add(r,reason):
        key=r['segment_id']
        if key not in reasons:sample.append(byid[key]);reasons[key]=[]
        reasons[key].append(reason)
    for label in [0,1]:
        pool=sorted([r for r in data if r['label']==label],key=lambda r:hashlib.sha256(('Brazil-audit-fixed-sample-v1:'+r['segment_id']).encode()).hexdigest())
        for r in pool[:8]:add(r,f'fixed_hash_sample_label_{label}')
    for r in [r for r in queue if not r['label']][:5]:add(r,'first_five_queue_false_alarms')
    for r in queue:
        if r['label']:add(r,'queue_mapped_hit')
    positive=[r for r in data if r['label'] and r['segment_id'] not in queue_ids]
    ordered=sorted(positive,key=lambda r:scores[r['segment_id']]['rank'])
    for r in ordered[:2]+ordered[-2:]:add(r,'highest_or_lowest_ranked_mapped_miss')
    project,valid,wet,stacs,footprints=geometry()
    opened=[rasterio.open(PORTO/(s['id'].replace('/','_')+'-visual.tif')) for s in stacs]
    details=[]
    try:
        # Reconstruct every exported crop/mask in the fixed representative queue.
        checked=0
        for i,item in enumerate(queue,1):
            row=byid[item['segment_id']];line=LineString(row['geometry_metric'])
            for j,c in enumerate(row['crops']):
                grid=Affine(*c['transform']);bounds=(grid.c,grid.f-38.4,grid.c+38.4,grid.f)
                rgb,observed,_=image_grid(opened,footprints,valid,bounds,128)
                mask=rasterize([(line.buffer(4),1)],out_shape=(128,128),transform=grid,dtype='uint8').astype(bool)&observed
                with Image.open(HELD/f'evidence/{i:02d}-{j:02d}-image.png') as f:assert np.array_equal(rgb,np.asarray(f)),(i,j,'RGB')
                with Image.open(HELD/f'evidence/{i:02d}-{j:02d}-mask.png') as f:assert np.array_equal(mask,np.asarray(f)>0),(i,j,'mask')
                checked+=1
        print(json.dumps({'exported_crops_reconstructed_exactly':checked}),flush=True)
        for i,row in enumerate(sample,1):
            line=LineString(row['geometry_metric']);p=line.interpolate(.5,normalized=True)
            side=max(180,line.bounds[2]-line.bounds[0]+50,line.bounds[3]-line.bounds[1]+50)
            bounds=(p.x-side/2,p.y-side/2,p.x+side/2,p.y+side/2)
            rgb,observed,grid=image_grid(opened,footprints,valid,bounds,600)
            flood=rasterize([(wet,1)],out_shape=(600,600),transform=grid,dtype='uint8').astype(bool)
            fig,axes=plt.subplots(1,2,figsize=(11,6.2),layout='constrained')
            extent=(bounds[0]-p.x,bounds[2]-p.x,bounds[1]-p.y,bounds[3]-p.y)
            for ax in axes:
                ax.imshow(rgb,extent=extent);ax.set(xlabel='East (m from road midpoint)',ylabel='North (m)')
                ax.tick_params(labelsize=8);ax.xaxis.label.set_fontsize(8);ax.yaxis.label.set_fontsize(8)
            overlay=np.zeros((600,600,4));overlay[flood]=[.05,.55,1,.28]
            axes[1].imshow(overlay,extent=extent)
            xy=np.array(line.coords);axes[1].plot(xy[:,0]-p.x,xy[:,1]-p.y,color='yellow',lw=1.6,label='Frozen road line')
            for crop in row['crops']:
                g=Affine(*crop['transform']);xs=[g.c,g.c+38.4,g.c+38.4,g.c,g.c];ys=[g.f,g.f,g.f-38.4,g.f-38.4,g.f]
                axes[1].plot(np.array(xs)-p.x,np.array(ys)-p.y,c='cyan',lw=.65)
            axes[0].set_title('WorldView-3 RGB: May 8, 13:24 UTC',fontsize=9)
            axes[1].set_title('Yellow: road; cyan: inputs; blue: CEMS 22:00 extent',fontsize=8)
            q=scores[row['segment_id']]
            fig.suptitle(f'{i:02d}. {row["parent_id"]} | target {row["label"]} | full rank {q["rank"]}/2747\n'+', '.join(reasons[row['segment_id']]),fontsize=9)
            fig.savefig(OUT/f'case_{i:02d}.jpg',dpi=130,bbox_inches='tight');plt.close(fig)
            details.append({'case':i,'segment_id':row['segment_id'],'parent_id':row['parent_id'],
                'mapped_label':row['label'],**q,'selection_reasons':reasons[row['segment_id']],
                'road_length_m':line.length,'interior_overlap_fraction':row['interior_flood_length_m']/line.length,
                'distance_to_extent_m':line.distance(wet),'context_observed_fraction':float(observed.mean()),
                'figure':f'case_{i:02d}.jpg'})
            if i%5==0:print(json.dumps({'context_cases':i,'total':len(sample)}),flush=True)
        # Road-line label sensitivity to a diagnostic fixed 5m map shift. No relabelled metric.
        from shapely.affinity import translate
        sensitive=0
        interior=wet.buffer(-5);outside=wet.buffer(5)
        inner_parts=list(get_parts(interior));outer_parts=list(get_parts(outside))
        inner_tree=STRtree(inner_parts);outer_tree=STRtree(outer_parts)
        cached_shift=read(OUT/'analysis.json')['road_shift_5m_changes_label_or_eligibility'] if (OUT/'analysis.json').exists() else None
        for r in ([] if cached_shift is not None else data):
            g=LineString(r['geometry_metric']);changed=False
            for dx,dy in [(5,0),(-5,0),(0,5),(0,-5)]:
                h=translate(g,xoff=dx,yoff=dy)
                overlap=sum(h.intersection(inner_parts[int(k)]).length for k in inner_tree.query(h,predicate='intersects'))
                outer_overlap=sum(h.intersection(outer_parts[int(k)]).length for k in outer_tree.query(h,predicate='intersects'))
                label=1 if overlap>=5 and overlap/h.length>=.1 else (0 if outer_overlap<1e-8 else -1)
                if label!=r['label']:changed=True
            sensitive+=changed
        if cached_shift is not None:sensitive=cached_shift
        y=np.array([int(r['label']) for r in pred]);s=np.array([float(r['score']) for r in pred])
        stats={'fixed_candidate_labels_exactly_reproduced':len(regenerated),'source_hashes_verified':True,
            'exported_RGB_and_mask_crops_reconstructed_exactly':checked,'reviewed_cases':details,
            'road_shift_5m_changes_label_or_eligibility':sensitive,'shift_diagnostic_not_new_evaluation':True,
            'representative_roc_auc':float(roc_auc_score(y,s)),
            'mean_logit_positive':float(s[y==1].mean()),'mean_logit_clear':float(s[y==0].mean()),
            'image_time':source['rgb_time'],'extent_time':source['source_label_time'],'offset_hours':source['offset_hours'],
            'observed_tile_crs':[str(src.crs) for src in opened],
            'old_result_and_new_checkpoint_files_verified':len(reference),
            'no_fitting_new_predictions_or_label_edits':True}
        save(OUT/'analysis.json',stats)
    finally:
        for src in opened:src.close()
    for name,digest in reference.items():assert sha(ROOT/name)==digest,name
    historical(local=True)
    print(json.dumps({k:v for k,v in stats.items() if k!='reviewed_cases'}),flush=True)


if __name__=='__main__':main()
