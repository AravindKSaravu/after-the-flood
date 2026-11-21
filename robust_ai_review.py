"""AI visual training-label drafts. Never sign human review or open held-out RGB."""
import argparse
import io
import numpy as np
from PIL import Image,ImageDraw
from matched_common import read,save,sha
from robust_sources import SPEC,WORK,partition,verify_history
from road_label_review import ReviewStore,target_mask

# Native 1024x768 acquisition coordinates, visually inspected by Codex.
# Deliberately partial interior ROIs; not exhaustive pavement boundaries.
DRAFTS={
 'AIFS:202': [('clear',[(480,110),(535,110),(530,205),(480,205)]),
              ('flooded',[(480,395),(520,395),(520,495),(480,495)])],
 'AIFS:203': [('flooded',[(365,425),(475,425),(440,525),(330,525)])],
 'AIFS:207': [('flooded',[(150,630),(245,630),(310,520),(240,520)]),
              ('clear',[(381,663),(394,663),(406,730),(365,730)])],
 'AIFS:219': [('flooded',[(480,350),(565,350),(590,510),(450,510)])],
 'AIFS:234': [('clear',[(265,450),(305,450),(240,610),(190,610)]),
              ('flooded',[(470,365),(530,365),(530,435),(465,435)])],
 'AIFS:241': [('flooded',[(415,410),(510,410),(535,550),(355,550)])],
 'AIFS:376': [('clear',[(605,645),(620,645),(660,735),(635,735)])],
 'AIFS:378': [('flooded',[(90,330),(115,310),(205,380),(180,405)])],
}
NOTES={
 'AIFS:202':'Road markings and continuous pavement establish the road; upper visible pavement versus lower brown submerged section. Vehicle, verge and transition omitted.',
 'AIFS:203':'Central street corridor, water ripples and roadway continuity establish a flooded interior patch. Truck, pedestrians and emerging marked pavement omitted.',
 'AIFS:207':'Guardrail and lane geometry establish submerged carriageway; small exposed dark pavement island separately marked. Median vegetation and waterline transition omitted.',
 'AIFS:219':'Straight industrial street corridor with continuous markings beneath water; central water-covered patch only. Adjacent yards and buildings omitted.',
 'AIFS:234':'Divided highway: visible marked left carriageway and water-covered right carriageway. Vehicle wake, shoulders and uncertain waterline omitted.',
 'AIFS:241':'Marked highway submerged near foreground; small central flooded interior patch avoiding car, railway and exposed crown.',
 'AIFS:376':'Visible dry dirt street between buildings; interior patch away from walls, roofs and tree occlusion. Nearby flooded courtyards are not labelled roads.',
 'AIFS:378':'Flooded diagonal street established by curb, adjoining intersection and utility alignment; small interior patch avoiding people, trees and buildings.',
}
NATIVE_INSPECTED=set(DRAFTS)|{'AIFS:082'}


def prepare(publish=False):
    tasks=[t for t in partition()['tasks'] if t['role']=='train'];lookup={t['id']:t for t in tasks}
    assert set(DRAFTS)<=set(lookup) and len(tasks)==65
    store=ReviewStore();directory=WORK/'ai_review';directory.mkdir(exist_ok=True)
    # Reproducible TRAIN-only contact sheets. No validation/test acquisition loaded.
    for start in range(0,len(tasks),6):
        sheet=Image.new('RGB',(1024,1242),'white');draw=ImageDraw.Draw(sheet)
        for j,t in enumerate(tasks[start:start+6]):
            im=Image.open(io.BytesIO(store.source(t['id'],'image'))).convert('RGB');im.thumbnail((512,384))
            x=j%2*512;top=j//2*414;sheet.paste(im,(x,top+26));draw.text((x+8,top+6),t['id']+' '+t['event_group'],fill='black')
        sheet.save(directory/f'train-sheet-{start//6:02d}.jpg')
    records=[];examples={}
    for t in tasks:
        identifier=t['id'];polys=[{'label':label,'points':[list(p) for p in points],'mask_checked':False} for label,points in DRAFTS.get(identifier,[])]
        r={'id':identifier,'role':'train','event_group':t['event_group'],
           'review_type':'Codex AI visual draft, not human-verified ground truth',
           'inspection':'native-resolution RGB' if identifier in NATIVE_INSPECTED else '512x384 contact-sheet triage only',
           'status':'partial_polygon_draft' if polys else 'needs_further_review_no_target',
           'image_sha256':t['image_sha256'],'mask_sha256':t['mask_sha256'],'polygons':polys,
           'notes':NOTES.get(identifier,'No road target assigned in this pass. Sheet triage is insufficient for reliable native pixel labels; do not infer clear or flooded roads from this omission.')}
        if polys:
            source=np.array(Image.open(io.BytesIO(store.source(identifier,'mask'))))
            y=target_mask(source,polys)
            r.update(draft_positive_pixels=int((y==1).sum()),draft_clear_pixels=int((y==0).sum()))
            Image.fromarray(y).save(directory/(identifier.replace(':','-')+'-DRAFT-target.png'))
            examples[identifier]=y
            if publish:
                old=store.reviews().get(identifier)
                assert old is None or (old['decision']=='draft' and old['reviewer']=='Codex AI draft'),'Do not overwrite another reviewer decision'
                store.submit({'id':identifier,'decision':'draft','reviewer':'Codex AI draft','polygons':polys,
                    'identity_checked':False,'coverage_checked':False,
                    'notes':'AI DRAFT — NOT HUMAN VERIFIED. Partial interior ROIs only; no full-image coverage claim. '+r['notes']})
        records.append(r)
    selected=['AIFS:202','AIFS:234','AIFS:378'];canvas=Image.new('RGB',(1536,438),'white');draw=ImageDraw.Draw(canvas)
    for i,identifier in enumerate(selected):
        im=Image.open(io.BytesIO(store.source(identifier,'image'))).convert('RGB');rgb=np.array(im);y=examples[identifier]
        for label,color in [(0,[0,225,225]),(1,[255,40,40])]:
            rgb[y==label]=(.45*rgb[y==label]+.55*np.array(color)).astype('uint8')
        canvas.paste(Image.fromarray(rgb).resize((512,384)),(i*512,28))
        draw.text((i*512+8,8),identifier+' AI DRAFT: cyan=clear, red=flooded',fill='black')
    draw.text((8,420),'Partial road interiors only. All other pixels ignored. AI annotations are not independently verified road truth.',fill='black')
    canvas.save(SPEC/'ai_draft_examples.jpg')
    report={'reviewer':'Codex AI','human_verified':False,'training_candidates_triaged':len(records),
      'native_images_inspected':sorted(NATIVE_INSPECTED),'images_with_partial_draft_polygons':len(DRAFTS),
      'images_without_targets':len(tasks)-len(DRAFTS),'validation_images_loaded':False,'test_images_loaded':False,
      'test_scores_or_predictions_used':False,'human_label_freeze_created':False,'new_training_started':False,
      'source_partition_sha256':sha(SPEC/'source_partition.json'),'historical_files_unchanged':verify_history(),
      'limitation':'AI drafts may support an explicitly weakly supervised training arm, but cannot substitute for independent test ground truth. Unmarked pixels are unknown, never clear.',
      'records':records}
    save(SPEC/'ai_training_review.json',report)
    print({k:v for k,v in report.items() if k!='records'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--publish-drafts',action='store_true');a=p.parse_args();prepare(a.publish_drafts)
