"""Registered new-source partition and label-review tasks; no training or test scoring."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
from matched_common import ROOT,read,save,sha

SPEC=ROOT/'results/robust_roads'
WORK=ROOT/'work/robust_roads'
ARCHIVE=ROOT/'data/robust_roads/AIFloodSense-v1.zip'
ARCHIVE_SHA='36d526330d4c9bad9fb1f5d556e0d53a854626719300cd0b3be97976602fc172'


def verify_history():
    reference=read(SPEC/'historical_reference.json')
    for name,digest in reference.items():assert sha(ROOT/name)==digest,name
    return len(reference)


def role(row):
    country,year,event=row['COUNTRY'],row['YEAR'],row['FLOOD_NAME']
    if country=='Greece' and year=='2023':return 'test','Greece Daniel 2023'
    if country in ['Libya','Turkey','Türkiye','Bulgaria'] and year=='2023':return 'embargo','Potential Daniel-related 2023'
    if country=='United States' and year=='2023' and event in ['California Atmospheric Rivers Floods','Tulare Lake Floods']:
        return 'train','California floods 2023'
    if country=='Nigeria' and year=='2024' and event=='Maiduguri Floods':return 'train','Maiduguri floods 2024'
    if year=='2024' and ((country=='Philippines' and event=='Tropical Storm Kristine') or (country=='Vietnam' and event=='Tropical Storm Trami')):
        return 'train','Trami-Kristine 2024'
    if country=='Italy' and year=='2023':return 'validation','Italy floods 2023'
    if country=='Slovenia' and year=='2023':return 'validation','Slovenia floods 2023'
    return 'unused','Not authorized as development/test in this experiment'


def prepare():
    assert sha(ARCHIVE)==ARCHIVE_SHA
    assert not (SPEC/'source_partition.json').exists(),'Partition already registered; verify instead'
    count=verify_history();tasks=[];inventory=[]
    with zipfile.ZipFile(ARCHIVE) as archive:
        for split in ['train','test']:
            base='AIFloodSense/AIFloodSense/'
            metadata=archive.read(base+f'AIFloodSense-{split}.csv')
            for row in csv.DictReader(io.StringIO(metadata.decode('utf-8-sig'))):
                image_id=row['IMAGE_ID'].zfill(3);image=base+f'{split}/images/{image_id}.jpg';mask=base+f'{split}/masks/{image_id}.png'
                image_bytes=archive.read(image);mask_bytes=archive.read(mask)
                with Image.open(io.BytesIO(image_bytes)) as f:width,height=f.size
                with Image.open(io.BytesIO(mask_bytes)) as f:assert f.size==(width,height) and f.mode=='L'
                assignment,event=role(row)
                item={'id':'AIFS:'+image_id,'role':assignment,'event_group':event,'image_member':image,'mask_member':mask,
                    'image_sha256':hashlib.sha256(image_bytes).hexdigest(),'mask_sha256':hashlib.sha256(mask_bytes).hexdigest(),
                    'width':width,'height':height,'publisher_metadata':row,'road_labels_status':'MISSING_REQUIRES_HUMAN_REVIEW'}
                inventory.append(item)
                if assignment in ['train','validation','test']:tasks.append(item)
    assert len(inventory)==470 and len({r['id'] for r in inventory})==470
    assert len({r['image_sha256'] for r in tasks})==len(tasks),'Exact repeated source images need exclusion before roles are fixed'
    groups={r['event_group']:{x['role'] for x in tasks if x['event_group']==r['event_group']} for r in tasks}
    assert all(len(v)==1 for v in groups.values())
    data={'source':'AIFloodSense','source_version':1,'source_url':'https://www.kaggle.com/datasets/cpanag/aifloodsense/versions/1',
        'archive_sha256':ARCHIVE_SHA,'tasks':sorted(tasks,key=lambda r:r['id']),
        'event_role_counts':dict(Counter((r['role']+' / '+r['event_group']) for r in tasks)),
        'new_test':'Entire Greece2023event; source folder names do not define experiment roles',
        'related_storms':'Trami/Kristine grouped; Libya/Turkey/Bulgaria2023embargoed; all unused sources excluded from fitting',
        'label_contract':'Visible inundation within human-reviewed road support. Do not treat water masks or empty annotations as road truth.',
        'required_review':'Human reviewer identity, all task decisions, source identity/view quality and polygon labels; blind to model scores',
        'test_model_developer_preview':False,'training_started':False,
        'licence':'Publisher README saysCC-BY4.0; Kaggle metadata saysCC-BY-NC4.0. Treat usage as noncommercial and record this discrepancy.',
        'historical_files_verified':count}
    save(SPEC/'source_inventory.json',inventory);save(SPEC/'source_partition.json',data)
    save(SPEC/'source_partition_lock.json',{'sha256':sha(SPEC/'source_partition.json'),'inventory_sha256':sha(SPEC/'source_inventory.json')})
    save(WORK/'status.json',{'stage':'AWAITING_HUMAN_ROAD_LABEL_REVIEW','gpu_training_started':False,'test_inference_started':False})
    print(json.dumps(data['event_role_counts']),flush=True)


def partition():
    lock=read(SPEC/'source_partition_lock.json')
    assert sha(SPEC/'source_partition.json')==lock['sha256'] and sha(SPEC/'source_inventory.json')==lock['inventory_sha256']
    return read(SPEC/'source_partition.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','verify']);a=p.parse_args()
    if a.action=='prepare':prepare()
    else:print({'protected':verify_history(),'registered_tasks':len(partition()['tasks'])})
