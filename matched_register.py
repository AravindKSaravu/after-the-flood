"""Register acquisition-matched inputs and experiment rules before GPU fitting."""
import hashlib
import re
import shutil
import urllib.request
from pathlib import Path

from matched_common import ROOT,SPEC,WORK,RAW,read,save,sha,rows
from matched_sources import freeze_history


def main():
    assert not (SPEC/'protocol.json').exists(),'Do not replace a registered protocol'
    freeze_history();research=WORK/'research'
    revision=read(research/'fwisd_api.json')['sha'];url=f'https://huggingface.co/api/datasets/kevinxue112/FWISD/tree/{revision}?recursive=true&limit=1000'
    entries=[]
    while url:
        with urllib.request.urlopen(url,timeout=90) as response:
            import json
            entries+=json.loads(response.read());link=response.headers.get('Link','')
        found=re.search(r'<([^>]+)>;\s*rel="next"',link);url=found.group(1) if found else None
    files={v['path']:v for v in entries if v['type']=='file'}
    pairs=[]
    for name,record in sorted(files.items()):
        if not name.startswith('img_dir/'):continue
        label='ann_dir/'+name.split('/',1)[1].rsplit('.',1)[0]+'.png'
        assert label in files,(name,label)
        pairs.append({'id':name,'event':'Hurricane Francine 2024','image':record,'labels':files[label]})
    assert len(pairs)==3750,len(pairs)
    save(SPEC/'fwisd_files.json',{'dataset':'kevinxue112/FWISD','revision':revision,'pairs':pairs})
    inventory=read(ROOT/'results/distinct_roads/source_inventory.json')
    metadata={}
    for name,record in inventory['scenes'].items():
        if record['event'] not in ['Hurricane Harvey 2017','Hurricane Ian 2022','Hurricane Laura 2020']:continue
        metadata[name]={'event':record['event']}
        for kind in ['labels','alignment']:
            original=ROOT/'data/distinct_roads/annotations'/Path(record[kind]['path']).name
            if kind=='alignment':original=original.with_name(original.stem+'-alignment.json')
            payload=original.read_bytes()
            assert hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()==record[kind]['oid'],original
            target=RAW/'annotations'/f'{name}-{kind}.json';target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
            metadata[name][kind]={'path':target.relative_to(ROOT).as_posix(),'sha256':sha(target),'publisher_record':record[kind]}
    save(SPEC/'crasar_sources.json',{'dataset':'CRASAR/CRASAR-U-DROIDs','revision':inventory['revision'],'scenes':metadata})
    sources={}
    for split in ['train','validation']:
        path=ROOT/f'work/distinct_roads/rutgers/1362432/{split}.jsonl'
        target=WORK/f'source_{split}.jsonl';shutil.copyfile(path,target)
        sources[split]={'path':target.relative_to(ROOT).as_posix(),'sha256':sha(target)}
    shutil.copyfile(ROOT/'results/distinct_roads/cache_reference.json',SPEC/'cache_reference.json')
    archive=read(SPEC/'jiujiang_archive_inventory.json')
    p={'version':1,'objective':'Road-pixel flood status on acquisition-matched reviewed road labels; no distinct-road identity claim',
       'train_events':['Hurricane Harvey 2017','Jiujiang flood 2022'],
       'validation_events':['Hurricane Ian 2022','Hurricane Laura 2020'],'test_event':'Hurricane Francine 2024',
       'protected_test_events':['Germany flood 2021 held-out east','Hurricane Ida 2021','Hurricane Idalia 2023',
            'Hurricane Michael 2018','Hurricane Florence 2018','Valencia flood October 2024','Rio Grande do Sul flood May 2024'],
       'seeds':[2026,2027,2028],'methods':['frozen','tuned'],'epochs':20,'patience':4,'steps_per_epoch':128,'batch_size':16,
       'input_pixels':256,'architecture':'MobileNetV3-Small RGB-only dense decoder; 24/48/576 skip features; no target mask input',
       'trainable_encoder':'last3 blocks in tuned; none in frozen; BatchNorm always frozen',
       'optimizer':{'encoder_lr':1e-5,'decoder_lr':3e-4,'weight_decay':1e-3,'gradient_clip':1},
       'loss':'BCE over known road pixels + 0.5 soft Dice; all other pixels ignored',
       'sampling':'Events balanced per batch; positive-containing and entirely clear labelled road crops balanced within event where both available',
       'selection':'Maximize macro event F0.5 with each validation event recall>=0.5; else maximize minimum recall then F0.5. Tie macroIoU then earliest epoch. Thresholds0.05..0.95 step0.05; validation only.',
       'metrics':'Conditional on reviewed road pixels only. Pixel precision,recall,flooded-road IoU,F0.5 and integer confusion counts; no automatic road extraction/passability claim.',
       'validation_overlap':'Merge identical source windows; deterministic first-window ownership of shared scene/grid road pixels',
       'jiujiang':{'doi':'10.57760/sciencedb.j00001.01622','version':'V1','archive':archive['archive'],
            'url':archive['download_url'],'clear_rgb':[128,0,0],'flood_rgb':[0,128,0],
            'all_rgb_colors':[[128,0,128],[128,128,0],[0,0,128],[128,0,0],[0,128,0],[0,0,0]],
            'annotation':'Manual same-image masks; independent reviewer process not established; entire event training only'},
       'fwisd':{'dataset':'kevinxue112/FWISD','revision':revision,'clear_id':3,'flood_id':4,
            'annotation':'Publisher LabelMe self-inspection,manager review,final inspection; same image-specific masks',
            'imagery_dates':'2024-09-16 to 2024-09-17 according to publisher; individual EXIF identity not assumed',
            'publisher_splits':'Both folders are one completely held-out event; no fitting or selection'},
       'development_manifests':sources,'crasar_clear':'Unmarked aligned road corridor, publisher default clear; exclude other adverse/unknown polygons',
       'affine_max_residual_m':.001,'minimum_known_road_pixels':64,'known_road_mask_radius_m':4,
       'source_notes':'Aerial imagery; missing geographic road IDs and physical resolution for new JPEG/PNG data; no satellite deployment claim',
       'test_gate':'No test input preparation or inference until all six checkpoint hashes and validation thresholds/family are frozen',
       'test_minimums':{'flood_pixels':1000,'clear_pixels':1000,'images_with_flooded_road':10},
       'historical_file_count':len(read(SPEC/'historical_reference.json')),
       'spec_hashes':{name:sha(SPEC/name) for name in ['historical_reference.json','fwisd_files.json','crasar_sources.json',
            'cache_reference.json','jiujiang_archive_inventory.json','jiujiang_metadata_feasibility.json']}}
    save(SPEC/'protocol.json',p);save(SPEC/'protocol_lock.json',{'sha256':sha(SPEC/'protocol.json')})
    print({'registered':True,'test_event':p['test_event'],'fwisd_images':len(pairs),'crasar_scenes':len(metadata)})


if __name__=='__main__':main()
