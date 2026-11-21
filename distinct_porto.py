"""Frozen Brazil event: conservative CEMS exposure targets, source-road-capped queues."""
from collections import Counter
import hashlib
import math
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image,ImageDraw
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from affine import Affine
from shapely.geometry import shape,LineString,box
from shapely import unary_union
from shapely.ops import substring
from shapely.strtree import STRtree

from distinct_common import ROOT,RAW,WORK,SPEC,read,save,sha,transform,write_rows,protocol

PORTO=RAW/'porto'
ALLOWED={'motorway','trunk','primary','secondary','tertiary','unclassified','residential',
         'living_street','service','track','motorway_link','trunk_link','primary_link','secondary_link','tertiary_link'}


def geometry():
    project=Transformer.from_crs(4326,32722,always_xy=True).transform
    stacs=[read(f) for f in sorted(PORTO.glob('22_*.json')) if read(f)['properties'].get('tile:clouds_percent')==0]
    assert len(stacs)==2
    footprints=[transform(project,shape(s['geometry'])) for s in stacs]
    aoi=unary_union([transform(project,shape(f['geometry'])) for f in read(PORTO/'aoi.geojson')['features']
                    if 'P04' in f['properties']['prod_type']])
    features=read(PORTO/'extent.geojson')['features'];assert len(features)==4086
    assert {f['properties']['date_time'] for f in features}=={'08/05/2024 T22:00:00Z'}
    wet=unary_union([transform(project,shape(f['geometry'])) for f in features])
    valid=aoi.intersection(unary_union(footprints))
    return project,valid,wet,stacs,footprints


def candidates():
    project,valid,wet,_,_=geometry();positive=wet.buffer(-5);uncertain=wet.buffer(5)
    result=[];excluded=Counter()
    for record in read(PORTO/'osm_preflood.json')['elements']:
        tags=record.get('tags',{})
        if tags.get('highway') not in ALLOWED:excluded['non_motor_road']+=1;continue
        if any(tags.get(k,'no') not in ['no','0','false'] for k in ['bridge','tunnel']):
            excluded['bridge_or_tunnel']+=1;continue
        line=transform(project,LineString([(p['lon'],p['lat']) for p in record['geometry']]))
        for index in range(math.ceil(line.length/100)):
            unit=substring(line,index*100,min((index+1)*100,line.length))
            if unit.length<10:excluded['short']+=1;continue
            if unit.intersection(valid).length/unit.length<.95:excluded['unobserved_or_outside']+=1;continue
            length=unit.intersection(positive).length
            if length>=5 and length/unit.length>=.1:label=1
            elif unit.intersection(uncertain).length<1e-8:label=0
            else:excluded['boundary_or_ambiguous']+=1;continue
            result.append({'segment_id':f'Porto2024:OSM{record["id"]}:{index}','source_road_id':record['id'],
                'parent_id':'OSM:'+str(record['id']),'scene':'Porto-Alegre-south-20240508',
                'event':'Rio Grande do Sul flood May 2024','split':'test','label':label,
                'label_standard':'CEMS model-assisted extent-derived exposure, conservative interior/buffer rules; not passability truth',
                'metric_epsg':32722,'geometry_metric':list(unit.coords),'length_m':unit.length,
                'interior_flood_length_m':length,'tags':tags})
    geoms=[LineString(r['geometry_metric']) for r in result];tree=STRtree(geoms);parent=list(range(len(result)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,g in enumerate(geoms):
        a=np.asarray(g.coords[-1])-g.coords[0]
        for j in tree.query(g.buffer(3)):
            j=int(j)
            if j<=i:continue
            h=geoms[j];b=np.asarray(h.coords[-1])-h.coords[0]
            if abs(np.dot(a,b))/max(np.linalg.norm(a)*np.linalg.norm(b),1e-9)<math.cos(math.radians(20)):continue
            short,long=(g,h) if g.length<=h.length else (h,g)
            if short.intersection(long.buffer(3)).length/short.length>=.8:parent[find(j)]=find(i)
    groups={}
    for i,r in enumerate(result):groups.setdefault(find(i),[]).append(r)
    kept=[]
    for group in groups.values():
        if len({r['label'] for r in group})>1:excluded['duplicate_label_conflict']+=len(group);continue
        kept.append(min(group,key=lambda r:(-r['length_m'],r['segment_id'])));excluded['duplicate']+=len(group)-1
    return sorted(kept,key=lambda r:r['segment_id']),dict(excluded)


def register():
    data,excluded=candidates()
    positive={r['parent_id'] for r in data if r['label']};negative={r['parent_id'] for r in data if not r['label']}
    assert len(positive)>=40 and len(negative-positive)>=100
    save(WORK/'porto_candidates.json',data)
    save(WORK/'porto_screen.json',{'rows':len(data),'positive_rows':sum(r['label'] for r in data),
        'source_roads':len(positive|negative),'positive_source_roads':len(positive),'all_clear_source_roads':len(negative-positive),
        'excluded':excluded,'model_inference_performed':False,'date_offset_hours':8+36/60,
        'reason':'Complete available cloud-free May8 image footprint inside official CEMS AOI; no label balancing or model-score choice.'})
    print(read(WORK/'porto_screen.json'),flush=True)


def prepare_test(p):
    selected=read(WORK/'selected_checkpoints.json');recommend=read(WORK/'family_selection.json')
    assert len(selected)==9 and recommend['validation_only']
    assert sha(WORK/'selected_checkpoints.json')==recommend['selected_sha256']
    for r in selected.values():assert sha(ROOT/r['path'])==r['sha256']
    assert not (WORK/'test.jsonl').exists()
    source=read(SPEC/'test_sources.json')
    for relative,digest in source['files'].items():assert sha(ROOT/relative)==digest,relative
    data=read(SPEC/'test_candidates.json');_,valid,_,stacs,footprints=geometry()
    opened=[]
    try:
        for s,g in zip(stacs,footprints):
            name=s['id'].replace('/','_')+'-visual.tif';path=PORTO/name
            if not path.exists():
                url=urllib.parse.urljoin(s['_source_url'],s['assets']['visual']['href'])
                temporary=path.with_suffix('.partial')
                with urllib.request.urlopen(url,timeout=180) as response,temporary.open('wb') as target:
                    while True:
                        b=response.read(4*1024*1024)
                        if not b:break
                        target.write(b)
                temporary.replace(path)
            assert path.stat().st_size==source['imagery'][name]['bytes']
            assert sha(path)==source['imagery'][name]['sha256']
            opened.append((rasterio.open(path),g.intersection(valid)))
        target=WORK/'test_inputs';(target/'crops').mkdir(parents=True,exist_ok=True);(target/'masks').mkdir(exist_ok=True)
        kept=[];hashes={};excluded=Counter()
        with rasterio.Env(GDAL_CACHEMAX=256*1024*1024):
            for index,row in enumerate(data):
                line=LineString(row['geometry_metric']);crops=[];count=math.ceil(line.length/25)
                for i in range(count):
                    point=line.interpolate((i+.5)/count,normalized=True)
                    left=(math.floor(point.x/.3)-64)*.3;top=(math.ceil(point.y/.3)+64)*.3
                    grid=Affine(.3,0,left,0,-.3,top);bounds=box(left,top-38.4,left+38.4,top)
                    rgb=np.full((128,128,3),128,dtype=np.uint8);observed=np.zeros((128,128),bool)
                    for src,geom in opened:
                        if not geom.intersects(bounds):continue
                        mask=rasterize([(geom,1)],out_shape=(128,128),transform=grid,dtype='uint8').astype(bool)&~observed
                        if not mask.any():continue
                        win=from_bounds(*bounds.bounds,transform=src.transform)
                        inside=win.col_off>=0 and win.row_off>=0 and win.col_off+win.width<=src.width and win.row_off+win.height<=src.height
                        x=src.read((1,2,3),window=win,out_shape=(3,128,128),resampling=Resampling.bilinear,boundless=not inside).transpose(1,2,0)
                        rgb[mask]=x[mask];observed|=mask
                    if observed.mean()<.85:excluded['invalid_crop']+=1;continue
                    m=rasterize([(line.buffer(4),1)],out_shape=(128,128),transform=grid,dtype='uint8').astype(bool)&observed
                    if m.sum()<25:continue
                    stem=hashlib.sha256(f'{row["segment_id"]}:{i}'.encode()).hexdigest()[:24]+'.png'
                    image=target/'crops'/stem;mp=target/'masks'/stem
                    Image.fromarray(rgb).save(image);Image.fromarray(m.astype(np.uint8)*255).save(mp)
                    for f in [image,mp]:hashes[f.relative_to(ROOT).as_posix()]=sha(f)
                    crops.append({'image':image.relative_to(ROOT).as_posix(),'mask':mp.relative_to(ROOT).as_posix(),
                                  'valid_fraction':float(observed.mean()),'transform':list(grid)[:6]})
                if crops:kept.append({**row,'crops':crops})
                else:excluded['no_crop']+=1
                if index%500==0:print({'test_prepared':index,'total':len(data)},flush=True)
        pp={r['parent_id'] for r in kept if r['label']};nn={r['parent_id'] for r in kept if not r['label']}
        assert len(pp)>=40 and len(nn-pp)>=100
        write_rows(WORK/'test.jsonl',kept)
        save(WORK/'test_input_hashes.json',hashes)
        save(WORK/'test_summary.json',{'rows':len(kept),'positive_rows':sum(r['label'] for r in kept),
            'source_roads':len(pp|nn),'positive_source_roads':len(pp),'all_clear_source_roads':len(nn-pp),
            'crops':sum(len(r['crops']) for r in kept),'exclusions':dict(excluded),
            'selected_checkpoints_sha256':sha(WORK/'selected_checkpoints.json'),'family_selection_sha256':sha(WORK/'family_selection.json')})
    finally:
        for src,_ in opened:src.close()


if __name__=='__main__':register()
