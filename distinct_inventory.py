"""Pre-model source-road matching and immutable experiment registration."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request

from distinct_common import ROOT,RAW,WORK,SPEC,REVISION,read,rows,save,sha,ParentMatcher,cache_path

EVENT_DATES={'Hurricane Harvey 2017':'2017-08-24','Hurricane Ian 2022':'2022-09-27','Hurricane Laura 2020':'2020-08-26'}


def fetch_record(record):
    path=RAW/'annotations'/Path(record['path']).name
    if '/road_alignment_adjustments/' in record['path']:
        path=path.with_name(path.stem+'-alignment.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        url=f'https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs/resolve/{REVISION}/'+urllib.parse.quote(record['path'])
        path.write_bytes(urllib.request.urlopen(url,timeout=90).read())
    content=path.read_bytes()
    assert hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()==record['oid']
    return path


def inventory():
    tree=read(ROOT/'work/crasar-tree.json')
    source={}
    for split in ['train','validation']:
        for r in rows(ROOT/f'work/event_expansion/rutgers/1358082/{split}.jsonl'):
            if 'Hurricane' in r['event'] and not r['event'].endswith('2016'):
                source[r['scene']]=r['event']
    records={}
    for name,event in source.items():
        suffix='/'+name+'.geo.tif.json'
        label=next(x for x in tree if '/road_damage_assessment/' in x['path'] and x['path'].endswith(suffix))
        align=next(x for x in tree if x['path']==label['path'].replace('road_damage_assessment','road_alignment_adjustments'))
        image=next(x for x in tree if x['path']==label['path'].replace('annotations/UAS/road_damage_assessment','imagery/UAS')[:-5])
        records[name]={'event':event,'labels':label,'alignment':align,'image':image}
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(fetch_record,[r[k] for r in records.values() for k in ['labels','alignment']]))
    matchers={};osm_info={}
    for event,date in EVENT_DATES.items():
        queries=[]
        for name,r in records.items():
            if r['event']!=event:continue
            annotation=read(fetch_record(r['labels']))
            pts=[p for rd in annotation['road_lines'] for p in rd['EPSG:4326']]
            xs=[v['lon'] for v in pts];ys=[v['lat'] for v in pts]
            bb=(min(ys)-.002,min(xs)-.002,max(ys)+.002,max(xs)+.002)
            queries.append('way[highway]('+','.join(map(str,bb))+');')
        # Development candidates are already frozen publisher roads; this reference
        # only recovers parent IDs. The fresh test additionally uses pre-event OSM.
        time_clause=f'[date:"{date}T00:00:00Z"]' if 'Ida ' in event else ''
        query=f'[out:json][timeout:120]{time_clause};('+''.join(queries)+');out geom;'
        slug=event.replace(' ','_');path=RAW/(slug+'-osm.json')
        if not path.exists() and 'Ida ' in event and (RAW/'screen/ida_all_osm.json').exists():
            path.write_bytes((RAW/'screen/ida_all_osm.json').read_bytes())
            query=(RAW/'screen/ida_all_osm.query.txt').read_text(encoding='utf8')
        if not path.exists():
            for attempt in range(3):
                try:
                    request=urllib.request.Request('https://overpass-api.de/api/interpreter',data=urllib.parse.urlencode({'data':query}).encode(),headers={'User-Agent':'AfterTheFlood-research/1.0'})
                    data=urllib.request.urlopen(request,timeout=150).read()
                    break
                except Exception:
                    if attempt==2:raise
                    time.sleep(2)
            parsed=json.loads(data);assert not parsed.get('remark'),parsed.get('remark')
            path.write_bytes(data)
        osm=read(path);assert osm['elements']
        map_date=date if 'Ida ' in event else 'snapshot at retrieval; development grouping only'
        save(path.with_suffix('.query.json'),{'url':'https://overpass-api.de/api/interpreter','historical_date':map_date,'query':query})
        epsg=32615 if event in ['Hurricane Harvey 2017','Hurricane Laura 2020'] else 32616 if 'Ida ' in event else 32617
        matchers[event]=ParentMatcher(osm,epsg)
        osm_info[event]={'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'date':map_date,'ways':len(osm['elements'])}
        print(json.dumps({'event':event,'reference_osm_ways':len(osm['elements'])}),flush=True)
    matched={};counts={}
    for name,r in records.items():
        result={};excluded=Counter()
        for rd in read(fetch_record(r['labels']))['road_lines']:
            parent,error=matchers[r['event']].match(rd)
            if error:excluded[error]+=1
            else:result[rd['id']]=parent
        matched[name]=result
        counts[name]={'matched':len(result),'unique_parents':len({v['parent_id'] for v in result.values()}),'excluded':dict(excluded)}
        print(json.dumps({'scene':name,**counts[name]}),flush=True)
    save(WORK/'parent_groups.json',matched)
    files={fetch_record(r[k]) for r in records.values() for k in ['labels','alignment']}
    for v in osm_info.values():
        path=ROOT/v['path'];files.update([path,path.with_suffix('.query.json')])
    files.update(f for f in (RAW/'porto').iterdir() if f.is_file() and f.suffix!='.tif' and f.name not in ['osm.json','osm.query.txt'])
    save(WORK/'source_inventory.json',{'revision':REVISION,'scenes':records,'osm':osm_info,'matching':counts,
                                      'sources_sha256':{f.relative_to(ROOT).as_posix():sha(f) for f in sorted(files)}})


def freeze():
    assert not SPEC.exists(), 'This experiment is already registered.'
    source=read(WORK/'source_inventory.json')
    history={f.relative_to(ROOT).as_posix():sha(f) for f in (ROOT/'results').rglob('*') if f.is_file()}
    old=read(ROOT/'results/valencia/protocol.json')['models']
    for rec in old.values():assert sha(ROOT/rec['path'])==rec['sha256']
    cache={}
    groups=[(ROOT/'work/multievent/germany/provenance.json',ROOT/'work/multievent'),
            *[(f,ROOT/'work/multievent') for f in (ROOT/'work/multievent/rutgers/1357150/scene_metadata').glob('*provenance.json')],
            *[(f,ROOT/'work/event_expansion') for f in (ROOT/'work/event_expansion/rutgers/1358082/source_metadata').glob('*provenance.json')]]
    for path,base in groups:
        for name,digest in read(path)['derived_sha256'].items():
            target=cache_path(base.relative_to(ROOT).as_posix(),name)
            if target in cache:assert cache[target]==digest,target
            cache[target]=digest
    dev={split:{'local':f'work/event_expansion/rutgers/1358082/{split}.jsonl',
                'remote':f'work/event_expansion/{split}.jsonl',
                'sha256':sha(ROOT/f'work/event_expansion/rutgers/1358082/{split}.jsonl')}
         for split in ['train','validation']}
    for split,rec in dev.items():
        for row in rows(ROOT/rec['local']):
            for c in row['crops']:
                for key in ['image','mask']:
                    rel=cache_path('work/event_expansion',c[key])
                    assert rel in cache, f'Missing original input hash: {rel}'
    SPEC.mkdir(parents=True)
    save(SPEC/'historical_reference.json',history)
    save(SPEC/'cache_reference.json',cache)
    save(SPEC/'parent_groups.json',read(WORK/'parent_groups.json'))
    save(SPEC/'source_inventory.json',source)
    from distinct_porto import geometry
    _,_,_,items,_=geometry()
    imagery={}
    for item in items:
        name=item['id'].replace('/','_')+'-visual.tif';path=RAW/'porto'/name
        imagery[name]={'url':urllib.parse.urljoin(item['_source_url'],item['assets']['visual']['href']),
                       'bytes':path.stat().st_size,'sha256':sha(path),'stac':item}
    test_files={f.relative_to(ROOT).as_posix():sha(f) for f in (RAW/'porto').iterdir()
                if f.is_file() and f.suffix!='.tif' and f.name not in ['osm.json','osm.query.txt']}
    save(SPEC/'test_sources.json',{'files':test_files,'imagery':imagery,'metadata_feasibility':read(WORK/'porto_screen.json'),
        'extent_count':4086,'extent_url':'https://arcgis-maps.jrc.ec.europa.eu/hosted_server/rest/services/Hosted/EMSN194_Vector_Layers_Extent_Temporal_Evolution_08_05_2024/FeatureServer/0',
        'aoi_url':'https://arcgis-maps.jrc.ec.europa.eu/hosted_server/rest/services/Hosted/EMSN194_Vector_Layers_Area_of_Interest/FeatureServer/0',
        'source_label_time':'2024-05-08T22:00:00Z','rgb_time':'2024-05-08T13:24:13Z','offset_hours':8.5964,
        'qualification':'CEMS P06 model-assisted extent, not independently observed road flooding; timing and boundary uncertainty remain.'})
    save(SPEC/'test_candidates.json',read(WORK/'porto_candidates.json'))
    p={'version':1,'objective':'Maximize precision of the first 20 checked locations on DISTINCT source OSM roads',
       'dataset':'CRASAR/CRASAR-U-DROIDs','revision':REVISION,'seeds':[2026,2027,2028],
       'train_events':['Germany flood 2021','Hurricane Harvey 2017','Hurricane Matthew 2016'],
       'validation_events':['Hurricane Ian 2022','Hurricane Laura 2020'],
       'test_event':'Rio Grande do Sul flood May 2024','test_scenes':['Porto-Alegre-south-20240508'],
       'protected_test_events':['Hurricane Ida 2021','Hurricane Idalia 2023','Hurricane Michael 2018','Hurricane Florence 2018','Valencia flood October 2024'],
       'test_source_reason':'New Brazil event, CEMS EMSN194 P06 May8 exposure extent and same-day public WorldView3 acquisition, ~8h36 apart. Entire cloud-free two-tile footprint inside official AOI; positive interiors eroded5m, clear targets outside5m buffer, ambiguous/bridge/tunnel excluded. Ida was explicitly rejected because SpaceNet Louisiana already tests that event.',
       'positive_labels':['Partial Flooding','Total Flooding'],'unknown_labels':['Not Able To Determine'],
       'parent_matching':'Original unadjusted publisher geography to OSM: development grouping uses a pinned retrieval-time snapshot to recover parent identities of ALREADY fixed candidates, not to generate roads or targets. >=80% coverage within8m, median distance<=5m; exclude near-tied alternatives within1m median and5pp overlap. No flooding labels/tags used. Germany retains source OSM IDs; Matthew retains Census LINEARID for training only. Development parent segmentation may differ from historical map segmentation. Brazil test uses actual OSM way IDs from2024-04-25 before the event.',
       'metric':'Sort road-location rows; keep only the first row per event/sourceway until20; score SELECTED ROW label, no credit for flooding elsewhere on that way',
       'selection':'Mean full-event distinct-road precision@20 on Ian and Laura; tie mean full-row AP, then earliest epoch. Family recommended by three-seed mean of same validation criteria BEFORE test preparation. Evaluate all methods/seeds; no test winner selection.',
       'methods':['mean_bce','top2_bce','top2_rank'],'epochs':12,'patience':4,'steps_per_epoch':128,'bag_batch_size':16,'bag_max_crops':8,
       'training':'Event-balanced batches, at most one row per sourceway per batch, positive/negative parent-balanced; random row within parent/class. Include one known locally-positive crop in a positive training bag if available; inference uses ALL crops.',
       'pooling':{'mean_bce':'mean logits','top2_bce':'mean of two largest crop logits, or one when only one exists','top2_rank':'same top2 pooling'},
       'loss':{'bag_bce':1.,'known_local_crop_bce':.5,'top2_rank_same_event_pairwise_softplus_margin1_hardest4_negatives':.25},
       'architecture':'Unchanged RoadFocused MobileNetV3-Small, last3 blocks+head trainable, frozen BatchNorm. Each seed warm-starts its previously validation-selected expanded_road checkpoint; identical initialization across its three methods.',
       'optimizer':{'name':'AdamW','encoder_lr':3e-6,'head_lr':3e-4,'weight_decay':1e-3,'gradient_clip':1.},
       'cache':'Read and hash existing development PNGs once, then cache uint8 RGB/masks on the GPU across all nine runs; no held-out imagery in cache.',
       'test_rules':{'minimum_length_m':10,'gsd_m':.3,'crop_pixels':128,'step_m':25,'road_radius_m':4,'minimum_valid_fraction':.85,
                     'unit':'100m along original OSM way before label intersections; tails<10m excluded',
                     'labels':'positive >=5m and10% overlap with5m-eroded extent; clear zero overlap with5m-buffered extent; >=95% observed line length; tagged bridges/tunnels excluded',
                     'duplicate_geometry':'within3m and>=80% shorter-line overlap, directions within20deg; keep longest, exclude label conflicts',
                     'minimum_source_roads':500,'minimum_positive_source_roads':40,
                     'minimum_all_clear_source_roads':100,'budget':20,
                     'random_reference':'20000 random row rankings with identical one-sourceway cap; RNG20261120'},
       'test_access':'No test image preparation or inference until all9 checkpoint hashes and validation family recommendation are frozen.',
       'baselines':old,'development':dev,
       'historical_files':len(history),
       'spec_hashes':{name:sha(SPEC/name) for name in ['historical_reference.json','cache_reference.json','parent_groups.json','source_inventory.json','test_sources.json','test_candidates.json']},
       'limitations':'Selected sourceway IDs are not necessarily different named streets; no rescue routing/passability claim. One event, shared test across seeds. Preflood source matching can exclude changed/ambiguous road geometry; exclusions reported without prediction-based filtering.'}
    save(SPEC/'protocol.json',p);save(SPEC/'protocol_lock.json',{'sha256':sha(SPEC/'protocol.json')})
    legacy=WORK/'legacy';legacy.mkdir(exist_ok=True)
    for name in ['multievent_train.py','multievent_data.py','finetune.py']:
        shutil.copyfile(ROOT/name,legacy/name)
    print(json.dumps({'registered':True,'historical_files':len(history),'baseline_checkpoints':len(old),'runs':9}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['inventory','freeze']);args=parser.parse_args()
    {'inventory':inventory,'freeze':freeze}[args.stage]()
