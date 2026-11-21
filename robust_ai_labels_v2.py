"""Completed AI-only development review; unknown pixels never become negatives."""
from collections import Counter,defaultdict
import io
import numpy as np
from PIL import Image,ImageDraw
from matched_common import ROOT,read,save,sha
from robust_sources import SPEC,WORK,partition,verify_history
from road_label_review import ReviewStore,target_mask
from robust_ai_review import DRAFTS,NOTES

BASE=SPEC/'ai_v2'
OUT=WORK/'ai_v2'

# All points refer to acquisition coordinates. These are sparse interiors, not
# exhaustive masks. Water channels, yards, vegetation and doubtful roads ignored.
ADDITIONS={
 '080':[('clear',[(28,470),(41,470),(56,565),(38,565)])],
 '094':[('flooded',[(320,575),(400,590),(400,615),(320,600)])],
 '201':[('flooded',[(520,610),(600,610),(600,650),(520,650)])],
 '204':[('flooded',[(420,620),(500,620),(500,700),(420,700)])],
 '205':[('flooded',[(900,550),(980,550),(980,650),(900,650)])],
 '208':[('flooded',[(740,610),(820,610),(820,650),(740,650)])],
 '209':[('flooded',[(750,690),(850,690),(850,740),(750,740)])],
 '211':[('clear',[(320,39),(405,39),(405,52),(320,52)])],
 '214':[('flooded',[(480,450),(560,450),(560,610),(480,610)])],
 '216':[('flooded',[(480,600),(650,600),(650,630),(480,630)])],
 '218':[('flooded',[(430,45),(530,45),(530,75),(430,75)])],
 '222':[('flooded',[(475,520),(610,520),(610,670),(475,670)])],
 '223':[('flooded',[(420,470),(560,490),(560,530),(420,510)])],
 '225':[('flooded',[(575,465),(640,465),(640,560),(575,560)])],
 '226':[('flooded',[(400,380),(570,380),(570,520),(400,520)])],
 '227':[('flooded',[(860,300),(920,300),(920,410),(860,410)])],
 '233':[('flooded',[(520,345),(650,325),(650,420),(520,440)])],
 # Validation roles are fixed by the metadata partition, never optimizer inputs.
 '109':[('flooded',[(110,360),(165,360),(140,430),(90,430)])],
 '111':[('flooded',[(300,370),(370,370),(370,430),(300,430)])],
 '116':[('clear',[(298,700),(315,700),(313,750),(296,750)])],
 '139':[('clear',[(655,661),(670,655),(690,696),(677,702)])],
 '140':[('clear',[(510,465),(590,491),(588,498),(508,472)])],
}
WHY={
 '076':'Tree lines and poles do not establish a precise submerged road footprint.',
 '077':'Construction equipment and submerged median visible; cannot reliably distinguish unfinished road from construction ground.',
 '078':'Flooded vegetation and property access; road surface obscured.',
 '079':'Winding water feature may be a channel. Do not label it as a road.',
 '081':'Winding channel and palms; no defensible road support.',
 '082':'Crowded small bridge; pedestrians/vehicles and blur prevent reliable clean support in this pass.',
 '083':'Small crowded elevated bridge and inundated yards; surface pixels not sufficiently assessable.',
 '085':'Floodwater and fields; no assessable road surface.',
 '086':'Bridge packed with vehicles; water-covered approach boundary uncertain.',
 '088':'Wide water corridor may be a river; do not infer a submerged road.',
 '089':'Distant settlement and floodplain; no reliable road footprint.',
 '091':'Flooded fields and yards; road boundaries not established.',
 '092':'Distant roads too small to label reliably.',
 '096':'Submerged village access routes too narrow/obscured to trace reliably.',
 '098':'Crowded bridge at oblique angle; insufficient clean visible surface.',
 '206':'Orchard flooding, not a road annotation.',
 '212':'Flooded property and tree cover; road extent uncertain.',
 '213':'Gray surface could include shallow water or wet pavement; status not reliable from appearance.',
 '215':'Road versus flooded property boundary unclear; tree shadows and cars omitted.',
 '217':'Floodplain and water corridor; no sufficiently identifiable road.',
 '220':'Flooded orchard, not road support.',
 '221':'Washed-out embankment and construction; road condition differs from visible inundation target.',
 '224':'Barn and fenced grounds; no established road surface.',
 '228':'Flooded warehouse yards; cannot equate industrial ground with roads.',
 '230':'Flooded agricultural compound; no reliable road pixels.',
 '231':'Vehicles alone do not establish the width of a road under this broad water body.',
 '232':'Vehicles and building in broad inundation; parking/road boundaries unclear.',
 '235':'Water and embankment/channel; road status uncertain.',
 '236':'Winding embankment/channel; do not infer a road.',
 '238':'Submerged farm parcel boundaries; no clear road support.',
 '239':'Flooded farm/fields; no assessable road support.',
 '240':'Flooded agricultural yard; road footprint uncertain.',
 '368':'Roofs and broad floodwater; road boundaries hidden.',
 '369':'Broad water corridor could be a river; no road inferred.',
 '371':'Crowded embankment and inundated lanes; pavement/ground visibility insufficient.',
 '372':'Broad inundation and compounds; roads hidden.',
 '374':'Distant street and extensive water; road status and boundary not reliable.',
 '375':'Small settlement paths and flooded fields; no sufficiently reliable road support.',
 '377':'Flooded settlement; roads hidden.',
 '379':'Flooded settlement; roads hidden.',
 '103':'Distant bridge/roads blurry at acquisition resolution.',
 '104':'Flooded fields/property and poles; no defensible road footprint.',
 '105':'Submerged property boundaries, not identifiable roads.',
 '106':'Flooded fields/compound, no reliable road support.',
 '107':'Rural floodplain with submerged access routes of uncertain width.',
 '108':'Flooded forecourt and residential area; road versus courtyard boundary uncertain.',
 '110':'Water crossing embankment; surface may be dirt track rather than road.',
 '112':'Large river/floodplain; adjacent road waterline and status uncertain.',
 '113':'Debris and gravel with flowing water; cannot reliably separate road from deposited ground.',
 '114':'Flooded neighborhood; exact road support uncertain at this view.',
 '115':'Road/property boundaries submerged in dense settlement; uncertain pixels ignored.',
 '141':'Distant flooded neighborhood; no reliable native road support.',
}


def build():
    assert not (BASE/'labels_lock.json').exists(),'AI label version already frozen; verify rather than overwrite'
    tasks=[t for t in partition()['tasks'] if t['role'] in ['train','validation']]
    assert len(tasks)==82
    polygons=dict(DRAFTS)
    polygons.update({'AIFS:'+k:v for k,v in ADDITIONS.items()})
    assert set(polygons)<=set(t['id'] for t in tasks)
    store=ReviewStore();records=[];manifests={'train':[],'validation':[]};groups=defaultdict(Counter)
    for t in tasks:
        identifier=t['id'];entries=polygons.get(identifier,[])
        ps=[{'label':label,'points':[list(p) for p in pts],'mask_checked':False} for label,pts in entries]
        # All 82 sources were viewed as unscaled 1024x768 panels in native mosaics.
        mask=np.array(Image.open(io.BytesIO(store.source(identifier,'mask'))))
        y=target_mask(mask,ps);positive=int((y==1).sum());clear=int((y==0).sum())
        assert np.isin(y,[0,1,255]).all()
        note=NOTES.get(identifier) or WHY.get(identifier.split(':')[1])
        if ps and not note:note='Sparse road interior established by adjacent road frontage/curb, pavement or lane continuity. Vehicle, vegetation, waterline and uncertain surroundings omitted.'
        assert note,(identifier,'Explicit decision required for every source')
        record={'id':identifier,'role':t['role'],'event':t['event_group'],'image_sha256':t['image_sha256'],
                'mask_sha256':t['mask_sha256'],'polygons':ps,'positive_pixels':positive,'clear_pixels':clear,
                'decision':'ai_sparse_support' if ps else 'unknown_only_not_used',
                'reviewer':'Codex AI','independently_verified':False,'inspection':'1024x768 source panels in native mosaics; selected individual native views',
                'source_identity':'publisher metadata, not independently authenticated acquisition','notes':note}
        records.append(record);group=groups[t['role']+' / '+t['event_group']]
        group['candidates']+=1;group['usable_images']+=bool(ps);group['positive_images']+=positive>0
        group['clear_images']+=clear>0;group['positive_pixels']+=positive;group['clear_pixels']+=clear
        if not ps:continue
        dest=OUT/t['role'];dest.mkdir(parents=True,exist_ok=True);stem=identifier.replace(':','-')
        image=dest/(stem+'.jpg');target=dest/(stem+'-target.png')
        image.write_bytes(store.source(identifier,'image'));Image.fromarray(y).save(target)
        row={'id':identifier,'event':t['event_group'],'source_group':identifier,
             'image':image.relative_to(ROOT).as_posix(),'target':target.relative_to(ROOT).as_posix(),
             'image_sha256':sha(image),'target_sha256':sha(target),'positive_pixels':positive,'clear_pixels':clear,
             'label_provenance':'AI sparse interior annotation, no independent road verification','role':t['role']}
        manifests[t['role']].append(row)
    import json
    for role,rows in manifests.items():
        assert rows and any(r['positive_pixels'] for r in rows) and any(r['clear_pixels'] for r in rows)
        (OUT/(role+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    for key,values in groups.items():
        assert values['usable_images']>0,key
        # Weak-label support disclosure, not an inherited human-review gate bypass.
        values['both_classes_present']=bool(values['positive_pixels'] and values['clear_pixels'])
    save(BASE/'decisions.json',records)
    save(BASE/'summary.json',{'review_complete_for_candidates':82,'training_candidates':65,'validation_candidates':17,
        'usable':{k:len(v) for k,v in manifests.items()},'groups':dict(groups),'labels_are_AI_only':True,
        'uncertain_and_unmarked_pixels':255,'test_RGB_viewed':False,'new_test_qualified':False,
        'previous_drafts_preserved':True,'historical_files_unchanged':verify_history(),
        'limitations':['Sparse easy interiors are not complete road masks','AI validation shares annotation bias',
                      'Nearby/overlapping images within an event are correlated','Some events have very little clear-road support']})
    save(BASE/'labels_lock.json',{'partition_sha256':sha(SPEC/'source_partition.json'),
         'files':{p.relative_to(ROOT).as_posix():sha(p) for p in [BASE/'decisions.json',BASE/'summary.json',OUT/'train.jsonl',OUT/'validation.jsonl']},
         'label_version':'AI-v2','human_verified':False,'permitted_roles':['train','validation'],'heldout_test_included':False})
    print(read(BASE/'summary.json'))


def verify():
    lock=read(BASE/'labels_lock.json');assert not lock['human_verified'] and not lock['heldout_test_included']
    assert lock['partition_sha256']==sha(SPEC/'source_partition.json')
    for name,digest in lock['files'].items():assert sha(ROOT/name)==digest,name
    tasks={t['id']:t for t in partition()['tasks']}
    for role in ['train','validation']:
        for line in (OUT/(role+'.jsonl')).read_text().splitlines():
            import json
            r=json.loads(line);assert r['role']==role==tasks[r['id']]['role']
            assert sha(ROOT/r['image'])==r['image_sha256'] and sha(ROOT/r['target'])==r['target_sha256']
            y=np.array(Image.open(ROOT/r['target']));assert np.isin(y,[0,1,255]).all() and (y!=255).any()
    return read(BASE/'summary.json')


if __name__=='__main__':build()
