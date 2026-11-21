"""Reuse only permitted development caches; prepare Ida only after checkpoint freeze."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image,ImageDraw
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.warp import calculate_default_transform,Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window,transform as window_transform
from shapely.geometry import Polygon,LineString,box
from shapely import unary_union

from distinct_common import ROOT,RAW,WORK,SPEC,read,rows,save,sha,write_rows,protocol,transform,historical,cache_path


def original_metadata_path(record,kind):
    path=RAW/'annotations'/Path(record['path']).name
    if kind=='alignment':path=path.with_name(path.stem+'-alignment.json')
    return path


def development(check_files=True):
    p=protocol();assert not (WORK/'train.jsonl').exists() and not (WORK/'test.jsonl').exists()
    parents=read(SPEC/'parent_groups.json');reference=read(SPEC/'cache_reference.json');audit={}
    for split,record in p['development'].items():
        source=ROOT/record['remote']
        if not source.exists():source=ROOT/record['local']
        assert sha(source)==record['sha256'],source
        kept=[];excluded=Counter();before=Counter()
        for row in rows(source):
            before[row['event']]+=1
            if row['scene']=='Germany-west' or row['event']=='Hurricane Matthew 2016':
                parent=row['source_road_id']
            else:
                match=parents.get(row['scene'],{}).get(row['source_road_id'])
                if not match:
                    excluded[(row['event'],row['label'])]+=1;continue
                parent=match['parent_id']
            crops=[]
            for crop in row['crops']:
                c={**crop}
                for key in ['image','mask']:
                    relative=cache_path('work/event_expansion',c[key])
                    path=ROOT/relative
                    assert relative in reference and (not check_files or path.exists()),relative
                    # Original hashes are checked again while constructing the GPU cache.
                    c[key]=relative
                crops.append(c)
            kept.append({**row,'parent_id':str(parent),'crops':crops})
        counts={}
        for event in sorted({r['event'] for r in kept}):
            subset=[r for r in kept if r['event']==event]
            pp={r['parent_id'] for r in subset if r['label']};nn={r['parent_id'] for r in subset if not r['label']}
            assert len(pp)>=8 and len(nn-pp)>=8,(event,len(pp),len(nn-pp))
            assert len(subset)>=.4*before[event],f'Parent mapping loses most of {event}; stop before GPU training'
            counts[event]={'rows':len(subset),'source_roads':len(pp|nn),'positive_source_roads':len(pp),
                           'all_clear_source_roads':len(nn-pp),'positive_rows':sum(r['label'] for r in subset),
                           'precision_ceiling_at_20':min(20,len(pp))/20}
        write_rows(WORK/f'{split}.jsonl',kept)
        audit[split]={'events':counts,'exclusions_by_event_label':{str(k):v for k,v in excluded.items()},
                      'source_manifest_sha256':sha(source),'retained_crops':sum(len(r['crops']) for r in kept)}
    train=rows(WORK/'train.jsonl');val=rows(WORK/'validation.jsonl')
    assert not {r['event'] for r in train}&{r['event'] for r in val}
    assert 'Hurricane Ida 2021' not in {r['event'] for r in train+val}
    assert not {r['segment_id'] for r in train}&{r['segment_id'] for r in val}
    save(WORK/'development_summary.json',audit)
    save(WORK/'development_lock.json',{name:sha(WORK/name) for name in ['train.jsonl','validation.jsonl','development_summary.json']})
    print(json.dumps(audit),flush=True)


def aligned_line(road,vectors):
    points=np.array([(v['x'],v['y']) for v in road['pixels']])
    if road.get('geometry_source',road.get('source')).lower()!='custom':
        nearest=((points[:,None]-vectors[None,:,0])**2).sum(2).argmin(1)
        points=points+vectors[nearest,1]-vectors[nearest,0]
    return LineString(points)



def prepare_test():
    from distinct_porto import prepare_test as prepare
    p=protocol()
    assert p['test_event']=='Rio Grande do Sul flood May 2024'
    assert p['test_event'] not in p['train_events']+p['validation_events']+p['protected_test_events']
    prepare(p)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['development','test']);parser.add_argument('--metadata-only',action='store_true');args=parser.parse_args()
    if args.stage=='development':development(not args.metadata_only)
    else:
        assert not args.metadata_only
        prepare_test()
