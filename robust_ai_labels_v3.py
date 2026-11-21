"""Conservative post-QA development version; retains all earlier drafts/locks."""
import io,json
from collections import defaultdict,Counter
import numpy as np
from PIL import Image
from matched_common import ROOT,read,save,sha
from robust_sources import SPEC,WORK,partition,verify_history
from road_label_review import ReviewStore,target_mask

BASE=SPEC/'ai_v3'
OUT=WORK/'ai_v3'


def build():
    assert not (BASE/'labels_lock.json').exists(),'Version frozen; verify rather than overwrite'
    old=SPEC/'ai_v2';lock=read(old/'labels_lock.json')
    for name,digest in lock['files'].items():assert sha(ROOT/name)==digest
    records=read(old/'decisions.json');assert len(records)==82
    s=ReviewStore();groups=defaultdict(Counter);manifests={'train':[],'validation':[]}
    excluded={'AIFS:218':'QA found branches within proposed support; entire ROI removed.',
              'AIFS:223':'QA found shrubs within proposed support; entire ROI removed.',
              'AIFS:233':'QA found a street sign within proposed support; entire ROI removed.'}
    outputs=[]
    for r in records:
        identifier=r['id'];assert r['role'] in manifests
        with Image.open(io.BytesIO(s.source(identifier,'mask'))) as f:source=np.array(f)
        polygons=r['polygons']
        if identifier in excluded:polygons=[]
        if identifier=='AIFS:109':polygons=polygons+[{'label':'unknown','points':[[65,330],[145,330],[145,460],[65,460]]}]
        if identifier=='AIFS:111':polygons=polygons+[{'label':'unknown','points':[[322,355],[358,355],[358,440],[322,440]]}]
        y=target_mask(source,polygons)
        # Conservative agreement filter. Never flip a disputed label to the other class.
        disagree=((y==1)&(source!=255))|((y==0)&(source!=0));removed=int(disagree.sum());y[disagree]=255
        known=int((y!=255).sum());positive=int((y==1).sum());clear=int((y==0).sum())
        result={**r,'polygons':polygons,'positive_pixels':positive,'clear_pixels':clear,
                'consensus_filtered_pixels':removed,'decision':'ai_sparse_support' if known else 'unknown_only_not_used',
                'qa_note':excluded.get(identifier,'Publisher-water disagreement, building/sky and explicit occlusion support become unknown; no class flipping.')}
        outputs.append(result);g=groups[r['role']+' / '+r['event']];g['candidates']+=1;g['usable_images']+=known>0
        g['positive_images']+=positive>0;g['clear_images']+=clear>0;g['positive_pixels']+=positive;g['clear_pixels']+=clear
        if not known:continue
        dest=OUT/r['role'];dest.mkdir(parents=True,exist_ok=True);stem=identifier.replace(':','-')
        image=dest/(stem+'.jpg');target=dest/(stem+'-target.png');image.write_bytes(s.source(identifier,'image'));Image.fromarray(y).save(target)
        manifests[r['role']].append({'id':identifier,'role':r['role'],'event':r['event'],'source_group':identifier,
            'image':image.relative_to(ROOT).as_posix(),'target':target.relative_to(ROOT).as_posix(),
            'image_sha256':sha(image),'target_sha256':sha(target),'positive_pixels':positive,'clear_pixels':clear,
            'label_provenance':'AI sparse road interiors restricted to agreement with publisher-reviewed water/background masks; not human road truth'})
    for role,rows in manifests.items():(OUT/(role+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    save(BASE/'decisions.json',outputs)
    summary={'candidates_decided':82,'usable':{k:len(v) for k,v in manifests.items()},'groups':dict(groups),
             'label_type':'AI-assisted weak labels','unknown_id':255,'test_images_loaded':False,'independent_test_qualified':False,
             'source_identity_authenticated':False,'earlier_versions_preserved':True,'historical_files_unchanged':verify_history(),
             'limitations':['Sparse interiors, not complete road masks','Only five AI validation images',
                           'Maiduguri clear candidate conflicts with publisher water mask and is now unknown',
                           'AI road interpretation and publisher water masks can both be wrong','This is insufficient to claim deployment reliability']}
    save(BASE/'summary.json',summary)
    save(BASE/'labels_lock.json',{'version':'AI-v3','human_verified':False,'partition_sha256':sha(SPEC/'source_partition.json'),
             'parent_lock_sha256':sha(old/'labels_lock.json'),
             'files':{p.relative_to(ROOT).as_posix():sha(p) for p in [BASE/'decisions.json',BASE/'summary.json',OUT/'train.jsonl',OUT/'validation.jsonl']}})
    print(summary)


def verify(root=ROOT):
    lock=read(root/'results/robust_roads/ai_v3/labels_lock.json')
    assert not lock['human_verified']
    assert sha(root/'results/robust_roads/source_partition.json')==lock['partition_sha256']
    for name,digest in lock['files'].items():assert sha(root/name)==digest,name
    tasks={t['id']:t for t in read(root/'results/robust_roads/source_partition.json')['tasks']}
    manifests={}
    for role in ['train','validation']:
        manifests[role]=[json.loads(line) for line in (root/f'work/robust_roads/ai_v3/{role}.jsonl').read_text().splitlines()]
        for r in manifests[role]:
            assert tasks[r['id']]['role']==role==r['role']
            assert tasks[r['id']]['image_sha256']==r['image_sha256']
            for k in ['image','target']:assert sha(root/r[k])==r[k+'_sha256'],r['id']
            y=np.array(Image.open(root/r['target']));assert y.shape==(768,1024) and np.isin(y,[0,1,255]).all()
            assert int((y==0).sum())==r['clear_pixels'] and int((y==1).sum())==r['positive_pixels']
            assert r['positive_pixels']+r['clear_pixels']>0
    assert not ({r['event'] for r in manifests['train']}&{r['event'] for r in manifests['validation']})
    return manifests


if __name__=='__main__':build()
