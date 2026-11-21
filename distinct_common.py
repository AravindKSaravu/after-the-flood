"""Isolated distinct-source-road experiment utilities; historical outputs are read-only."""
from collections import Counter
import hashlib
import json
import posixpath
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString
from shapely.strtree import STRtree
from shapely import transform as shp_transform

ROOT = Path(__file__).resolve().parent
SPEC = ROOT/'results/distinct_roads'
WORK = ROOT/'work/distinct_roads'
RAW = ROOT/'data/distinct_roads'
REVISION = '5b7d32ca39ec441edcf79390c04ff61a34763417'
sys.path.insert(0, str(WORK/'legacy'))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines()]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temporary.replace(path)


def write_rows(path,items):
    path=Path(path);assert not path.exists(),path
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in items),encoding='utf8')


def cache_path(base,name):
    """Normalize frozen cache references without probing 100k OneDrive/NFS paths."""
    relative=posixpath.normpath(base.rstrip('/')+'/'+name)
    assert relative.startswith(('work/multievent/','work/event_expansion/')),relative
    return relative


def transform(function,geom):
    return shp_transform(geom,function,interleaved=False)


def protocol():
    p=read(SPEC/'protocol.json')
    assert sha(SPEC/'protocol.json')==read(SPEC/'protocol_lock.json')['sha256']
    for name,digest in p['spec_hashes'].items():assert sha(SPEC/name)==digest,name
    return p


def historical(local=True):
    p=protocol();checked=0
    for name,digest in read(SPEC/'historical_reference.json').items():
        path=ROOT/name
        if path.exists():
            assert sha(path)==digest, f'Protected result changed: {name}'
            checked+=1
        else:
            assert not local, f'Missing historical local output: {name}'
    for name,rec in p['baselines'].items():
        staged=WORK/'baselines'/(name+('.joblib' if name=='original_post_logistic' else '.pt'))
        path=ROOT/rec['path'] if local else staged
        assert sha(path)==rec['sha256'],name
    return checked


def distinct_queue(predictions,budget=20):
    """Select a LOCATION on each source way; never credit a different flooded piece."""
    selected=[];seen=set()
    for r in sorted(predictions,key=lambda r:(-r['score'],r['segment_id'])):
        key=(r['event'],r['parent_id'])
        if key in seen:
            continue
        seen.add(key);selected.append(r)
        if len(selected)==budget:break
    return selected


def metrics(predictions,budget=20):
    from sklearn.metrics import average_precision_score
    q=distinct_queue(predictions,budget)
    assert len(q)==budget
    positive_parents={(r['event'],r['parent_id']) for r in predictions if r['label']}
    hits=sum(r['label'] for r in q)
    return {'found_distinct':hits,'precision_distinct_at_20':hits/budget,
            'recall_positive_source_roads_at_20':hits/len(positive_parents),
            'source_roads':len({(r['event'],r['parent_id']) for r in predictions}),
            'positive_source_roads':len(positive_parents),
            'precision_ceiling':min(budget,len(positive_parents))/budget,
            'row_ap':float(average_precision_score([r['label'] for r in predictions],[r['score'] for r in predictions]))}


def event_metrics(predictions):
    by={event:metrics([r for r in predictions if r['event']==event])
        for event in sorted({r['event'] for r in predictions})}
    return {'mean_event_distinct_precision':float(np.mean([v['precision_distinct_at_20'] for v in by.values()])),
            'mean_event_row_ap':float(np.mean([v['row_ap'] for v in by.values()])), 'events':by}


class ParentMatcher:
    """Match unadjusted publisher geometry to a pinned OSM reference without labels."""
    def __init__(self,osm,epsg):
        self.project=Transformer.from_crs(4326,epsg,always_xy=True).transform
        allowed={'motorway','trunk','primary','secondary','tertiary','unclassified','residential',
                 'living_street','service','track','motorway_link','trunk_link','primary_link','secondary_link','tertiary_link'}
        self.records=[v for v in osm['elements'] if v.get('tags',{}).get('highway') in allowed and len(v.get('geometry',[]))>=2]
        self.geoms=[transform(self.project,LineString([(p['lon'],p['lat']) for p in v['geometry']])) for v in self.records]
        self.tree=STRtree(self.geoms)

    def match(self,road):
        if not road.get('EPSG:4326'):
            return None,'missing_original_geometry'
        g=transform(self.project,LineString([(p['lon'],p['lat']) for p in road['EPSG:4326']]))
        if g.length<10:return None,'short'
        eligible=[]
        for index in self.tree.query(g.buffer(8)):
            index=int(index);h=self.geoms[index]
            cover=g.intersection(h.buffer(8)).length/g.length
            distance=float(np.median([g.interpolate(t,normalized=True).distance(h) for t in np.linspace(.05,.95,7)]))
            if cover>=.8 and distance<=5:
                eligible.append((distance,-cover,str(self.records[index]['id'])))
        if not eligible:return None,'unmatched'
        eligible.sort()
        if len(eligible)>1 and eligible[1][0]<=eligible[0][0]+1 and eligible[1][1]<=eligible[0][1]+.05:
            return None,'ambiguous'
        dist,negative_cover,identifier=eligible[0]
        return {'parent_id':'OSM:'+identifier,'median_distance_m':dist,'covered_fraction':-negative_cover},None
