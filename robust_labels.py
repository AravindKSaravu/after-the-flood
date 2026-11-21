"""Export only genuinely reviewed, frozen road targets; never infer a road from water alone."""
import io
import json
from PIL import Image
import numpy as np
from matched_common import ROOT,read,save,sha
from robust_sources import SPEC,WORK,partition,verify_history
from road_label_review import ReviewStore,target_mask


def export():
    freeze=SPEC/'road_label_freeze.json'
    assert freeze.exists(),'Human road-label review is incomplete. Open road_label_review.py first; no training data exported.'
    fixed=read(freeze);assert fixed['demo_only'] is False
    assert fixed['source_partition_sha256']==sha(SPEC/'source_partition.json')
    store=ReviewStore();assert sha(store.path)==fixed['reviews_sha256'],'Review file changed after freezing'
    assert read(store.path)==fixed['reviews']
    verify_history();out=WORK/'reviewed';out.mkdir(exist_ok=True)
    result={'train':[],'validation':[],'test':[]}
    for task in partition()['tasks']:
        record=fixed['reviews'][task['id']]
        assert record['role']==task['role'] and record['event_group']==task['event_group']
        if record['decision']=='excluded':continue
        assert record['decision']=='reviewed' and record['identity_checked'] and record['coverage_checked']
        payload=store.source(task['id'],'mask')
        with Image.open(io.BytesIO(payload)) as mask:y=target_mask(np.array(mask),record['polygons'],True)
        assert int((y==1).sum())==record['positive_pixels'] and int((y==0).sum())==record['clear_pixels']
        base=out/task['role'];base.mkdir(exist_ok=True);name=task['id'].replace(':','-')
        image=base/(name+'.jpg');target=base/(name+'-target.png')
        image.write_bytes(store.source(task['id'],'image'));Image.fromarray(y).save(target)
        result[task['role']].append({'id':task['id'],'event':task['event_group'],
            'image':image.relative_to(ROOT).as_posix(),'target':target.relative_to(ROOT).as_posix(),
            'image_sha256':sha(image),'target_sha256':sha(target),'positive_pixels':record['positive_pixels'],
            'clear_pixels':record['clear_pixels'],'ignore_id':255,'road_identity_available':False})
    for role,rows in result.items():
        (out/(role+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    save(SPEC/'reviewed_export.json',{'road_label_freeze_sha256':sha(freeze),
        'role_counts':{k:len(v) for k,v in result.items()},
        'manifests':{k:sha(out/(k+'.jsonl')) for k in result},
        'test_not_for_training_or_selection':True,'training_started':False})
    print('Reviewed targets exported. Test manifest must remain outside all training and model selection.')


if __name__=='__main__':export()
