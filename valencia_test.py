"""New-event comparison. No training, test-time selection, or historical writes."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone

import numpy as np
import shapefile
from pyproj import Transformer
from shapely.geometry import LineString, shape, mapping, box
from shapely import wkt
from shapely.ops import transform, unary_union, substring
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/valencia'
WORK = ROOT / 'work/valencia'
OUT = ROOT / 'results/valencia'
EVENT = 'Valencia flood October 2024'
ALLOWED = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified',
           'residential', 'living_street', 'service', 'track', 'motorway_link',
           'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf8')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def geometries():
    project = Transformer.from_crs(4326, 32630, always_xy=True).transform
    frozen_product=OUT/'source_product.json'
    p = read(frozen_product if frozen_product.exists() else ROOT/'work/algemesi_product.json')
    aoi = transform(project, wkt.loads(p['extent']))
    with zipfile.ZipFile(DATA / 'algemesi_product.zip') as z:
        n = next(n for n in z.namelist() if '_imageFootprintA_' in n and n.endswith('.shp'))
        crs = z.read(n[:-4] + '.prj').decode()
        t = Transformer.from_crs(crs, 32630, always_xy=True).transform
        reader = shapefile.Reader(shp=io.BytesIO(z.read(n)), shx=io.BytesIO(z.read(n[:-4] + '.shx')),
                                  dbf=io.BytesIO(z.read(n[:-4] + '.dbf')))
        fps = [(transform(t, shape(v.shape.__geo_interface__)), v.record.as_dict())
               for v in reader.iterShapeRecords()]
    stacs = [read(f) for f in sorted(DATA.glob('30_*.json'))]
    observed = aoi.intersection(unary_union([g for g, a in fps
                if a['obj_type'] == 'Image Footprint' and a['or_src_id'] == 2]))
    observed = observed.difference(unary_union([g for g, a in fps if a['obj_type'] == 'Not Analysed']))
    valid = observed.intersection(unary_union([transform(project, shape(s['geometry'])) for s in stacs]))
    events = read(next(DATA.glob('*AOI04*observedEventA*')))['features']
    flood = unary_union([transform(project, shape(v['geometry'])) for v in events
                         if v['properties']['notation'] == 'Flooded area'])
    trace = unary_union([transform(project, shape(v['geometry'])) for v in events
                         if v['properties']['notation'] == 'Flood trace'])
    return project, valid, flood, trace, stacs


def candidates():
    project, valid, flood, trace, stacs = geometries()
    rows, excluded = [], Counter()
    for v in read(DATA / 'algemesi_osm_20241028.json')['elements']:
        tags = v.get('tags', {})
        if tags.get('highway') not in ALLOWED:
            excluded['non_motor_road'] += 1
            continue
        if any(tags.get(k, 'no') not in ('no', 'false', '0') for k in ('bridge', 'tunnel')):
            excluded['elevated_or_tunnel_way'] += 1
            continue
        g = transform(project, LineString([(n['lon'], n['lat']) for n in v['geometry']]))
        if g.length < 10:
            excluded['short'] += 1
            continue
        # Fixed-length operational units, split before consulting any flood geometry.
        # Units are correlated within source ways; they are never independent events.
        for index in range(math.ceil(g.length / 100)):
            unit = substring(g, index * 100, min((index + 1) * 100, g.length))
            if unit.length < 10:
                excluded['short_tail'] += 1
                continue
            coverage = unit.intersection(valid).length / unit.length
            if coverage < .95:
                excluded['unobserved_or_outside'] += 1
                continue
            wet = unit.intersection(flood).length
            if wet >= 5 and wet / unit.length >= .1:
                label = 1
            elif wet < 1e-8 and unit.intersection(trace).length < 1e-8:
                label = 0
            else:
                excluded['ambiguous_or_flood_trace'] += 1
                continue
            sid = f'osm/{v["id"]}:{index}'
            rows.append({'segment_id': sid, 'source_road_id': v['id'], 'scene': 'Algemesi',
                         'event': EVENT, 'split': 'test', 'label': label, 'tags': tags,
                         'length_m': unit.length, 'flood_length_m': wet, 'observed_fraction': coverage,
                         'geometry_metric': list(unit.coords), 'metric_epsg': 32630})
    # Collapse duplicate physical centerlines without looking at predictions.
    gs = [LineString(r['geometry_metric']) for r in rows]
    tree = STRtree(gs)
    parents = list(range(len(gs)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, g in enumerate(gs):
        for j in tree.query(g.buffer(3)):
            j = int(j)
            if j <= i:
                continue
            h = gs[j]
            shorter, longer = (g, h) if g.length <= h.length else (h, g)
            if shorter.intersection(longer.buffer(3)).length / shorter.length >= .8:
                a, b = np.array(g.coords[-1])-g.coords[0], np.array(h.coords[-1])-h.coords[0]
                if abs(float(np.dot(a, b))) / max(float(np.linalg.norm(a)*np.linalg.norm(b)), 1e-9) >= math.cos(math.radians(20)):
                    parents[find(j)] = find(i)
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    kept = []
    for indices in groups.values():
        if len({rows[i]['label'] for i in indices}) > 1:
            excluded['overlap_label_conflict'] += len(indices)
            continue
        keep = min(indices, key=lambda i: (-gs[i].length, rows[i]['segment_id']))
        kept.append(rows[keep])
        excluded['physical_duplicate'] += len(indices)-1
    return sorted(kept, key=lambda r: r['segment_id']), dict(excluded)


def verify_history(protocol):
    for name, digest in protocol['historical_results'].items():
        assert sha(ROOT / name) == digest, f'Protected result changed: {name}'
    for name, rec in protocol['models'].items():
        assert sha(ROOT / rec['path']) == rec['sha256'], f'Checkpoint changed: {name}'


def freeze():
    assert not OUT.exists(), 'This test protocol already exists; never replace it.'
    rows, excluded = candidates()
    assert sum(r['label'] for r in rows) >= 40
    assert sum(1-r['label'] for r in rows) >= 100
    previous = read(ROOT / 'results/event_expansion/protocol.json')
    models = {n: {'path': p, 'sha256': sha(ROOT/p)} for n, p in previous['prior_models'].items()}
    for method in ['road', 'global']:
        for seed in [2026, 2027, 2028]:
            p = f'work/event_expansion/rutgers/1358082/runs/{method}-{seed}/best.pt'
            models[f'expanded_{method}_{seed}'] = {'path': p, 'sha256': sha(ROOT/p)}
    history = {f.relative_to(ROOT).as_posix(): sha(f) for f in sorted((ROOT/'results').rglob('*')) if f.is_file()}
    sources = {f.relative_to(ROOT).as_posix(): sha(f) for f in sorted(DATA.iterdir()) if f.is_file()}
    product = read(ROOT/'work/algemesi_product.json')
    save(OUT/'source_product.json', product)
    save(OUT/'candidates.json', rows)
    protocol = {'frozen_utc': datetime.now(timezone.utc).isoformat(), 'event': EVENT,
        'activation': 'EMSR773', 'product': 'AOI04_DEL_PRODUCT_v1', 'aoi': 'Algemesi',
        'test_only': True, 'fitting_or_selection': 'none; all 22 existing checkpoints, no winner selection',
        'candidate_design': 'Complete official AOI intersected with same-pass public GeoEye imagery and analysed footprint. No prevalence balancing or model-score screening.',
        'feasibility_screening': 'Before any inference: Dorian rejected for NOAA/map date mismatch; Brazil initial grading rejected as affected-only roads; Horta Sud public image intersection had only 6 positive source ways; Algemesi whole source ways had 25 positives. Fixed 100m operational road units give 61 positives, with natural prevalence retained. Segment unit differs from previous source-road tests.',
        'road_source': 'Historical OpenStreetMap 2024-10-28T00:00:00Z, motor-road ways; snapshot before flood event',
        'unit': '100m intervals along each complete source way before any AOI/extent intersections; tails <10m excluded',
        'label_standard': 'Reviewed CEMS extent-derived road inundation exposure; not direct road/passability annotation',
        'label_rules': {'positive': 'at least 5m and 10% of unit within current Flooded area',
                        'clear': 'zero current flood and zero flood-trace intersection; at least 95% observed',
                        'unknown': 'Not Analysed footprint and unmapped image area excluded',
                        'elevation': 'exclude all tagged bridges and tunnels regardless of label',
                        'deduplication': 'within 3m, >=80% shorter-line overlap, direction within 20 degrees; consistent groups keep longest, label conflicts excluded'},
        'imagery': {'catalog_id': '1050050090DE8700', 'platform': 'GeoEye-1', 'datetime': '2024-10-31T10:22:18Z/2024-10-31T10:22:23Z',
                    'cems_label_acquisition': '2024-10-31T10:22:16Z', 'native_gsd_m': [.75, .76],
                    'ard_grid_m': .30517578125, 'model_grid_m': .3,
                    'note': 'Pansharpened RGB visual. Resampling does not create native 0.3m detail. Off-nadir ~42 degrees; georegistration and label uncertainty remain.'},
        'crop_rules': {'pixels': 128, 'gsd_m': .3, 'step_m': 25, 'road_radius_m': 4,
                       'minimum_valid_fraction': .85, 'invalid_rgb': 128,
                       'validity': 'CEMS analysed footprint intersected with Maxar image footprint; cloud/unobserved pixels neutralized, no flood polygons used in input masks',
                       'aggregation': 'mean crop logits per road unit; original logistic uses mean embeddings then its frozen head',
                       'tile_overlap': 'lexically first tile with valid footprint wins; no image alignment fitted on labels'},
        'budget': 20, 'primary': 'flooded units found in first 20 checks / precision@20',
        'secondary': ['recall@20', 'average precision', 'random shortlist expectation', 'top20 unique source ways and spatial cells'],
        'minimum_after_crops': {'flooded': 40, 'clear': 100},
        'candidate_count': len(rows), 'positive_count_before_crops': sum(r['label'] for r in rows),
        'candidate_sha256': sha(OUT/'candidates.json'), 'exclusions_before_crops': excluded,
        'sources_sha256': sources, 'models': models, 'historical_results': history,
        'limitations': 'One event, correlated neighboring 100m units; new unit/labels/sensor differ from prior tests. CEMS labels were interpreted from related imagery. No 80-85% generalization claim from a single test.',
        'source_links': ['https://mapping.emergency.copernicus.eu/activations/EMSR773/',
                         'https://maxar-opendata.s3.amazonaws.com/events/Floods-Spain-Oct24/collection.json',
                         'https://www.openstreetmap.org/copyright'],
        'license': 'Maxar imagery CC-BY-NC-4.0, educational/noncommercial research; OpenStreetMap contributors ODbL; European Union Copernicus EMS 2024'}
    save(OUT/'protocol.json', protocol)
    verify_history(protocol)
    save(OUT/'protocol_lock.json', {p.name: sha(p) for p in [OUT/'protocol.json', OUT/'source_product.json', OUT/'candidates.json']})
    print(json.dumps({'frozen': True, 'models': len(models), 'historical_files': len(history), 'roads':len(rows), 'flooded':sum(r['label'] for r in rows)}), flush=True)


def verify_inputs():
    for name, digest in read(OUT/'protocol_lock.json').items():
        assert sha(OUT/name) == digest, name
    p = read(OUT/'protocol.json')
    for name, digest in p['sources_sha256'].items():
        assert sha(ROOT/name) == digest, name
    verify_history(p)
    return p


def prepare():
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import from_bounds
    from rasterio.enums import Resampling
    from affine import Affine
    from PIL import Image, ImageDraw
    from contextlib import ExitStack
    p = verify_inputs()
    assert not (WORK/'test.json').exists() and not (OUT/'input_manifest.json').exists(), 'Prepared test is immutable.'
    rows = read(OUT/'candidates.json')
    _, valid, _, _, stacs = geometries()
    assets = []
    for s in stacs:
        path = DATA/(s['id'].replace('/', '_')+'-visual.tif')
        if path.exists():
            assets.append((path, transform(Transformer.from_crs(4326,32630,always_xy=True).transform, shape(s['geometry'])).intersection(valid)))
    assets.sort(key=lambda a:a[0].name)
    WORK.mkdir(parents=True, exist_ok=True)
    prepared, excluded = [], Counter()
    payload_hashes = {}
    with ExitStack() as stack, rasterio.Env(GDAL_CACHEMAX=256*1024*1024):
        archive=stack.enter_context(zipfile.ZipFile(WORK/'inputs.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1))
        opened = [(stack.enter_context(rasterio.open(path)), geom) for path, geom in assets]
        for row_index, row in enumerate(rows):
            line = LineString(row['geometry_metric'])
            crops = []
            count = math.ceil(line.length/25)
            for i in range(count):
                point = line.interpolate((i+.5)/count, normalized=True)
                left, top = (math.floor(point.x/.3)-64)*.3, (math.ceil(point.y/.3)+64)*.3
                grid = Affine(.3, 0, left, 0, -.3, top)
                bounds = box(left, top-38.4, left+38.4, top)
                rgb = np.full((128,128,3), 128, dtype=np.uint8)
                observed = np.zeros((128,128),dtype=bool)
                for source, geom in opened:
                    if not geom.intersects(bounds):
                        continue
                    local_valid = rasterize([(geom,1)],out_shape=(128,128),transform=grid,dtype='uint8').astype(bool)
                    take = local_valid & ~observed
                    if not take.any():
                        continue
                    window = from_bounds(*bounds.bounds, transform=source.transform)
                    inside = window.col_off >= 0 and window.row_off >= 0 and window.col_off+window.width <= source.width and window.row_off+window.height <= source.height
                    data = source.read((1,2,3),window=window,out_shape=(3,128,128),boundless=not inside,
                                       resampling=Resampling.bilinear).transpose(1,2,0)
                    rgb[take] = data[take]
                    observed |= take
                if observed.mean() < .85:
                    excluded['invalid_crop'] += 1
                    continue
                mask = rasterize([(line.buffer(4),1)],out_shape=(128,128),transform=grid,dtype='uint8').astype(bool) & observed
                if mask.sum() < 25:
                    excluded['small_geometry_mask'] += 1
                    continue
                stem = hashlib.sha256(f'{row["segment_id"]}:{i}'.encode()).hexdigest()[:24]+'.bin'
                payload=rgb.tobytes()+np.packbits(mask).tobytes()
                archive.writestr(stem,payload)
                payload_hashes[stem]=hashlib.sha256(payload).hexdigest()
                crops.append({'archive_member':stem,'valid_fraction':float(observed.mean()),
                              'transform':list(grid)[:6], 'center_metric':[point.x,point.y]})
            if crops:
                prepared.append({**row,'crops':crops})
            else:
                excluded['no_eligible_crop'] += 1
            if row_index%250 == 0:
                print(json.dumps({'prepared_roads':row_index+1,'total':len(rows)}),flush=True)
    assert sum(r['label'] for r in prepared) >= 40
    assert sum(1-r['label'] for r in prepared) >= 100
    save(WORK/'test.json',prepared)
    save(OUT/'input_manifest.json',prepared)
    save(OUT/'input_hashes.json',{'inputs.zip':sha(WORK/'inputs.zip')})
    save(OUT/'input_payload_hashes.json',payload_hashes)
    qa=[]
    for label in [1,0]:
        qa += sorted([r for r in prepared if r['label']==label],key=lambda r:hashlib.sha256(r['segment_id'].encode()).hexdigest())[:8]
    canvas = Image.new('RGB',(4*280,4*175),'white');draw=ImageDraw.Draw(canvas)
    with zipfile.ZipFile(WORK/'inputs.zip') as archive:
        for i,r in enumerate(qa):
            crop=r['crops'][len(r['crops'])//2]
            rgb,mask=decode(archive.read(crop['archive_member']))
            arr=rgb.copy();arr[mask]=(arr[mask].astype(float)*.65+np.array([255,40,20])*.35).astype(np.uint8)
            x,y=(i%4)*280,(i//4)*175
            canvas.paste(Image.fromarray(rgb),(x,y+25));canvas.paste(Image.fromarray(arr),(x+140,y+25))
            draw.text((x+4,y+4),f'{r["segment_id"]} label={r["label"]}',fill='black')
            draw.text((x+4,y+155),'RGB / geometry-only overlay',fill='black')
    canvas.save(OUT/'input_qa.jpg',quality=92)
    summary={'roads':len(prepared),'flooded':sum(r['label'] for r in prepared),
             'clear':sum(1-r['label'] for r in prepared),'crops':sum(len(r['crops']) for r in prepared),
             'unique_source_ways':len({r['source_road_id'] for r in prepared}),
             'positive_source_ways':len({r['source_road_id'] for r in prepared if r['label']}),
             'exclusions':dict(excluded)}
    save(OUT/'input_summary.json',summary)
    save(OUT/'prepared_lock.json',{f.name:sha(f) for f in [OUT/'input_manifest.json',OUT/'input_hashes.json',OUT/'input_payload_hashes.json',OUT/'input_summary.json',OUT/'input_qa.jpg']})
    verify_inputs()
    print(json.dumps(summary),flush=True)


def decode(payload):
    assert len(payload)==128*128*3+128*128//8
    rgb=np.frombuffer(payload[:128*128*3],dtype=np.uint8).reshape(128,128,3)
    mask=np.unpackbits(np.frombuffer(payload[128*128*3:],dtype=np.uint8)).reshape(128,128).astype(bool)
    return rgb,mask


def evaluate():
    import time
    import joblib
    import torch
    from PIL import Image
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    from multievent_train import RoadFocused
    from finetune import RoadModel
    from sklearn.metrics import average_precision_score
    p = verify_inputs()
    for name, digest in read(OUT/'prepared_lock.json').items():
        assert sha(OUT/name) == digest, name
    for name, digest in read(OUT/'input_hashes.json').items():
        assert sha(WORK/name) == digest, name
    rows = read(OUT/'input_manifest.json')
    assert rows == read(WORK/'test.json')
    destination = OUT/'predictions'
    destination.mkdir(exist_ok=False)
    assert not (OUT/'execution.json').exists()
    execution={'started_utc':datetime.now(timezone.utc).isoformat(),'torch':torch.__version__,
               'numpy':np.__version__,'device':'CPU','threads':4,
               'source_sha256':{name:sha(ROOT/name) for name in ['valencia_test.py','multievent_train.py','finetune.py']},
               'supplement_sha256':sha(OUT/'supplement.json')}
    save(OUT/'execution.json',execution)
    examples = [(j,c) for j,r in enumerate(rows) for c in r['crops']]
    indexes = np.array([j for j,c in examples])
    counts = np.bincount(indexes,minlength=len(rows))
    archive=zipfile.ZipFile(WORK/'inputs.zip')
    torch.set_num_threads(4)
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    metrics={}
    for name,rec in p['models'].items():
        start=time.perf_counter()
        original=name=='original_post_logistic'
        focused='multievent_' in name or 'expanded_' in name
        if original:
            model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features.eval()
            sums=np.zeros((len(rows),576),dtype=np.float64)
        else:
            model=RoadFocused('_road_' in name,pretrained=False) if focused else RoadModel(False,pretrained=False)
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                checkpoint=torch.load(ROOT/rec['path'],map_location='cpu',weights_only=True)
            model.load_state_dict(checkpoint['model'])
            model.eval()
            sums=np.zeros(len(rows),dtype=np.float64)
        with torch.inference_mode():
            for begin in range(0,len(examples),64):
                end=min(begin+64,len(examples))
                batch=[decode(archive.read(c['archive_member'])) for j,c in examples[begin:end]]
                x=torch.from_numpy(np.stack([rgb for rgb,mask in batch])).permute(0,3,1,2).float()/255
                x=(x-mean)/std
                if original:
                    values=model(x).mean((2,3)).numpy()
                elif focused:
                    mask=torch.from_numpy(np.stack([mask for rgb,mask in batch])).float()[:,None]
                    values=model(x,mask).numpy()
                else:
                    values=model(torch.stack([x,x],dim=1)).numpy()
                np.add.at(sums,indexes[begin:end],values)
        values=sums/counts[:,None] if original else sums/counts
        if original:
            fitted=joblib.load(ROOT/rec['path'])
            values=fitted['head'].decision_function(fitted['reducer'].transform(values.astype(np.float32)))
        predictions=sorted([{**{k:r[k] for k in ['segment_id','source_road_id','label','scene']},'score':float(v)}
                            for r,v in zip(rows,values)],key=lambda r:(-r['score'],r['segment_id']))
        for suffix,items in [('predictions',predictions),('top20',predictions[:20])]:
            with (destination/f'{name}_{suffix}.csv').open('w',newline='',encoding='utf8') as f:
                fields=['rank','segment_id','source_road_id','scene','label','score']
                writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
                writer.writerows({'rank':i,**r} for i,r in enumerate(items,1))
        positives=sum(r['label'] for r in predictions)
        found=sum(r['label'] for r in predictions[:20])
        distinct=[];seen=set()
        for r in predictions:
            if r['source_road_id'] not in seen:
                distinct.append(r);seen.add(r['source_road_id'])
            if len(distinct)==20:break
        with (destination/f'{name}_distinct_way_top20.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=['rank','segment_id','source_road_id','scene','label','score']);writer.writeheader()
            writer.writerows({'rank':i,**r} for i,r in enumerate(distinct,1))
        metrics[name]={'found':found,'precision_at_20':found/20,'recall_at_20':found/positives,
                       'average_precision':float(average_precision_score([r['label'] for r in predictions],[r['score'] for r in predictions])),
                       'top20_unique_source_ways':len({r['source_road_id'] for r in predictions[:20]}),
                       'distinct_way_found':sum(r['label'] for r in distinct),
                       'distinct_way_precision_at_20':sum(r['label'] for r in distinct)/20,
                       'seconds':time.perf_counter()-start}
        print(json.dumps({'test':name,**metrics[name]}),flush=True)
        del model
    n=len(rows);positive=sum(r['label'] for r in rows)
    groups={}
    for group in ['Germany_only','frozen_head','FloodNet','multievent_road','multievent_global','expanded_road','expanded_global']:
        members=[metrics[f'{group}_{seed}'] for seed in [2026,2027,2028]]
        groups[group]={'found_by_seed':[r['found'] for r in members],
                       'mean_precision_at_20':float(np.mean([r['precision_at_20'] for r in members])),
                       'mean_recall_at_20':float(np.mean([r['recall_at_20'] for r in members])),
                       'mean_average_precision':float(np.mean([r['average_precision'] for r in members]))}
    save(OUT/'metrics.json',{'event':EVENT,'area':'Algemesi, CEMS AOI04 intersected with published GeoEye footprint',
        'label_standard':p['label_standard'],'unit':p['unit'],'roads':n,'flooded':positive,'clear':n-positive,
        'prevalence':positive/n,'random_expected_hits_at_20':20*positive/n,'maximum_precision_at_20':min(20,positive)/20,
        'models':metrics,'groups':groups,'device':'CPU','training_performed':False,
        'evaluated_utc':datetime.now(timezone.utc).isoformat()})
    audit()


def audit():
    import math
    p=verify_inputs()
    execution=read(OUT/'execution.json')
    for name,digest in execution['source_sha256'].items():assert sha(ROOT/name)==digest,name
    assert sha(OUT/'supplement.json')==execution['supplement_sha256']
    for name,digest in read(OUT/'prepared_lock.json').items():
        assert sha(OUT/name)==digest,name
    for name,digest in read(OUT/'input_hashes.json').items():
        assert sha(WORK/name)==digest,name
    rows=read(OUT/'input_manifest.json')
    payload_hashes=read(OUT/'input_payload_hashes.json')
    with zipfile.ZipFile(WORK/'inputs.zip') as archive:
        assert len(archive.namelist())==len(set(archive.namelist()))==len(payload_hashes)
        for name,digest in payload_hashes.items():
            payload=archive.read(name)
            assert hashlib.sha256(payload).hexdigest()==digest,name
            rgb,mask=decode(payload)
            assert rgb.shape==(128,128,3) and mask.sum()>=25
    development={}
    for split in ['train','validation']:
        manifest=ROOT/f'work/event_expansion/rutgers/1358082/{split}.jsonl'
        old=[json.loads(line) for line in manifest.read_text(encoding='utf8').splitlines()]
        assert EVENT not in {r['event'] for r in old}
        oldids={r['segment_id'] for r in old}
        assert not oldids.intersection(r['segment_id'] for r in rows)
        development[split]={'rows':len(old),'events':sorted({r['event'] for r in old}),
                            'manifest_sha256':sha(manifest),'overlapping_segment_ids':0}
    expected={r['segment_id']:r['label'] for r in rows}
    assert len(expected)==len(rows)
    assert all(r['event']==EVENT and r['split']=='test' for r in rows)
    assert p['imagery']['catalog_id']=='1050050090DE8700'
    metrics=read(OUT/'metrics.json')
    for name,m in metrics['models'].items():
        with (OUT/'predictions'/f'{name}_predictions.csv').open(encoding='utf8',newline='') as f:
            ranking=list(csv.DictReader(f))
        with (OUT/'predictions'/f'{name}_top20.csv').open(encoding='utf8',newline='') as f:
            top=list(csv.DictReader(f))
        assert len(ranking)==len(expected)
        assert {r['segment_id']:int(r['label']) for r in ranking}==expected
        assert ranking==sorted(ranking,key=lambda r:(-float(r['score']),r['segment_id']))
        assert [int(r['rank']) for r in ranking]==list(range(1,len(rows)+1))
        assert all(math.isfinite(float(r['score'])) for r in ranking)
        assert top==ranking[:20]
        distinct=[];seen=set()
        for r in ranking:
            if r['source_road_id'] not in seen:
                distinct.append(r);seen.add(r['source_road_id'])
            if len(distinct)==20:break
        with (OUT/'predictions'/f'{name}_distinct_way_top20.csv').open(encoding='utf8',newline='') as f:
            distinct_export=list(csv.DictReader(f))
        assert [{k:v for k,v in r.items() if k!='rank'} for r in distinct_export]==[{k:v for k,v in r.items() if k!='rank'} for r in distinct]
        assert [int(r['rank']) for r in distinct_export]==list(range(1,21))
        assert len({r['source_road_id'] for r in distinct_export})==20
        assert sum(int(r['label']) for r in distinct_export)==m['distinct_way_found']
        found=sum(int(r['label']) for r in top)
        assert found==m['found'] and found/20==m['precision_at_20']
        assert abs(found/sum(expected.values())-m['recall_at_20'])<1e-12
        # Independent grouped precision-recall integration, including score ties.
        tp=0;previous_tp=0;ap=0.
        for i,r in enumerate(ranking):
            tp+=int(r['label'])
            if i+1==len(ranking) or float(ranking[i+1]['score'])!=float(r['score']):
                ap+=(tp-previous_tp)/sum(expected.values())*tp/(i+1)
                previous_tp=tp
        assert abs(ap-m['average_precision'])<1e-10,(name,ap,m['average_precision'])
    verification={'historical_result_files_unchanged':len(p['historical_results']),
        'checkpoint_hashes_unchanged':len(p['models']),'rankings_audited':len(metrics['models']),
        'same_candidates_and_labels':True,'counts_ranks_sort_top20_and_independent_ap':True,
        'protocol_and_prepared_inputs_locked':True,'no_training_or_checkpoint_selection':True,
        'protocol_sha256':sha(OUT/'protocol.json'),'input_manifest_sha256':sha(OUT/'input_manifest.json')}
    verification['development_separation']=development
    path=OUT/'verification.json'
    if path.exists():
        assert read(path)==verification
    else:
        save(path,verification)
    lock=OUT/'frozen_outputs.json'
    if lock.exists():
        for name,digest in read(lock).items():assert sha(OUT/name)==digest,name
    print(json.dumps({'audit':'PASSED',**verification}),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['screen','freeze','prepare','evaluate','audit','lock'])
    args = parser.parse_args()
    if args.stage == 'screen':
        rows, excluded = candidates()
        summary = {'roads': len(rows), 'flooded': sum(r['label'] for r in rows),
                   'clear': sum(1-r['label'] for r in rows), 'excluded': excluded,
                   'crops_at_32m': sum(math.ceil(r['length_m']/32) for r in rows)}
        save(WORK / 'screen.json', summary)
        print(json.dumps(summary), flush=True)
    elif args.stage == 'freeze':
        freeze()
    elif args.stage == 'prepare':
        prepare()
    elif args.stage == 'evaluate':
        evaluate()
    elif args.stage == 'audit':
        audit()
    elif args.stage == 'lock':
        audit()
        assert not (OUT/'frozen_outputs.json').exists()
        save(OUT/'frozen_outputs.json',{f.relative_to(OUT).as_posix():sha(f) for f in sorted(OUT.rglob('*')) if f.is_file()})


if __name__ == '__main__':
    main()
