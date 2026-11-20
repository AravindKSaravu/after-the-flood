"""Pinned multi-event road data with geometry-only masks and disjoint test preparation."""
import argparse
from collections import Counter
import hashlib
import errno
import json
import math
import os
from pathlib import Path
import shutil
import time
from urllib.request import urlopen

import numpy as np
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.warp import calculate_default_transform, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import LineString, Polygon, shape, box
from shapely import transform as shapely_transform
from shapely import unary_union

ROOT = Path(__file__).resolve().parent
EXPERIMENT = os.environ.get('FLOOD_EXPERIMENT', 'multievent')
assert EXPERIMENT in ('multievent', 'event_expansion')
SPEC = ROOT / 'results' / EXPERIMENT
WORK = ROOT / 'work' / EXPERIMENT
RAW = Path(os.environ.get('FLOOD_RAW_DIR', str(ROOT / 'data' / EXPERIMENT))).resolve()


def transform(function, geometry):
    return shapely_transform(geometry, function, interleaved=False)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def specs():
    p = json.loads((SPEC / 'protocol.json').read_text())
    s = json.loads((SPEC / 'supplement.json').read_text())
    assert sha(SPEC / 'protocol.json') == s['protocol_sha256']
    return p, s


def read_rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists(), f'Refuse to overwrite {path}'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def download(record, path, p):
    def valid():
        if not path.exists() or path.stat().st_size != record['size']:
            return False
        if 'lfs' in record:
            return sha(path) == record['lfs']['oid']
        content = path.read_bytes()
        return hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest() == record['oid']
    if valid():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/datasets/{p["dataset"]}/resolve/{p["revision"]}/{record["path"]}'
    for attempt in range(3):
        print(json.dumps({'stage': 'DOWNLOAD', 'file': record['path'], 'bytes': record['size'], 'attempt': attempt + 1}), flush=True)
        try:
            with urlopen(url, timeout=120) as response, path.open('wb') as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            if valid():
                return
        except OSError as error:
            if error.errno in (errno.EDQUOT, errno.ENOSPC):
                raise RuntimeError(f'Raster storage is out of quota/space at {path}: {error}. No retry or alternate test selection.') from error
            print(str(error), flush=True)
        time.sleep(2)
    raise RuntimeError(f'Download checksum failed: {path}')


def aligned_line(road, vectors):
    points = np.array([(v['x'], v['y']) for v in road['pixels']])
    if road.get('geometry_source', road.get('source')).lower() != 'custom':
        nearest = ((points[:, None] - vectors[None, :, 0]) ** 2).sum(2).argmin(1)
        points = points + vectors[nearest, 1] - vectors[nearest, 0]
    return LineString(points)


def qa_panel(rows, target):
    """First source-ID example per class; no model-dependent selection."""
    from PIL import ImageDraw
    selected = [next((r for r in rows if r['label'] == y), None) for y in (0, 1)]
    selected = [r for r in selected if r]
    panel = Image.new('RGB', (700, 290 * len(selected)), 'white')
    draw = ImageDraw.Draw(panel)
    for i, row in enumerate(selected):
        crop = row['crops'][len(row['crops']) // 2]
        rgb = Image.open(WORK / crop['image']).convert('RGB')
        mask = np.asarray(Image.open(WORK / crop['mask'])) > 0
        overlay = np.array(rgb)
        overlay[mask] = (.65 * overlay[mask] + .35 * np.array([0, 255, 255])).astype(np.uint8)
        panel.paste(rgb.resize((256, 256)), (5, i * 290 + 25))
        panel.paste(Image.fromarray(overlay).resize((256, 256)), (270, i * 290 + 25))
        draw.text((5, i * 290 + 5), f'{row["scene"]} label={row["label"]} road={row["segment_id"]}', fill='black')
    panel.save(target)


def scene_prepare(scene, keep_raw=False):
    p, sup = specs()
    name = scene['name']
    target = WORK / 'scenes' / name
    if (target / 'manifest.jsonl').exists():
        provenance = json.loads((target / 'provenance.json').read_text())
        assert provenance['protocol_sha256'] == sha(SPEC / 'protocol.json')
        assert provenance['supplement_sha256'] == sha(SPEC / 'supplement.json')
        for relative, digest in provenance['derived_sha256'].items():
            assert sha(WORK / relative) == digest, relative
        return read_rows(target / 'manifest.jsonl')
    paths = {}
    for kind, record in scene['files'].items():
        suffix = '.geo.tif' if kind == 'image' else f'-{kind}.json'
        paths[kind] = RAW / (name + suffix)
        download(record, paths[kind], p)
    annotation = json.loads(paths['labels'].read_text())
    vectors = np.array(json.loads(paths['alignment'].read_text()))
    polygons = [(Polygon([(v['x'], v['y']) for v in poly['pixels']]), poly['label'])
                for poly in annotation['polygons']]
    assert all(poly.is_valid for poly, _ in polygons)
    for directory in ['crops', 'masks']:
        (target / directory).mkdir(parents=True, exist_ok=True)
    rows, excluded = [], Counter()
    with rasterio.Env(GDAL_CACHEMAX=256 * 1024 * 1024), rasterio.open(paths['image']) as source:
        assert source.dtypes[0] == 'uint8' and source.count in (3, 4)
        bounds_wgs84 = transform(Transformer.from_crs(source.crs, 4326, always_xy=True).transform,
                                box(*source.bounds)).bounds
        longitude = (bounds_wgs84[0] + bounds_wgs84[2]) / 2
        epsg = 32600 + int((longitude + 180) // 6) + 1
        to_metric = Transformer.from_crs(source.crs, epsg, always_xy=True).transform
        flood_regions = unary_union([transform(to_metric, transform(
            lambda x, y, z=None: source.transform * (np.asarray(x), np.asarray(y)), poly))
            for poly, label in polygons if label in p['positive_labels']])
        grid, width, height = calculate_default_transform(source.crs, epsg, source.width, source.height,
                    *source.bounds, resolution=p['meters_per_pixel'])
        with WarpedVRT(source, crs=f'EPSG:{epsg}', transform=grid, width=width, height=height,
                       resampling=Resampling.bilinear, add_alpha=source.count == 3) as vrt:
            for road in sorted(annotation['road_lines'], key=lambda r: r['id']):
                pixels = aligned_line(road, vectors)
                labels = {label for poly, label in polygons if pixels.intersection(poly).length > 1e-8}
                if labels & set(p['exclude_unknown']):
                    excluded['unknown_annotation'] += 1
                    continue
                native = transform(lambda x, y, z=None: source.transform * (np.asarray(x), np.asarray(y)), pixels)
                metric = transform(to_metric, native)
                if metric.length < p['minimum_road_length_m']:
                    excluded['short_line'] += 1
                    continue
                row = {'segment_id': f'{name}:{road["id"]}', 'source_road_id': road['id'], 'scene': name,
                       'event': sup['event_by_scene'][name], 'split': scene['split'],
                       'label': int(bool(labels & set(p['positive_labels']))), 'annotation_labels': sorted(labels),
                       'metric_epsg': epsg, 'geometry_metric': list(metric.coords), 'length_m': metric.length, 'crops': []}
                count = max(1, math.ceil(metric.length / p['sampling_step_m']))
                windows = set()
                for index in range(count):
                    point = metric.interpolate((index + .5) / count, normalized=True)
                    x, y = (~grid) * (point.x, point.y)
                    if not (0 <= x < width and 0 <= y < height):
                        continue
                    left, top = min(width - 128, max(0, round(x) - 64)), min(height - 128, max(0, round(y) - 64))
                    if (left, top) in windows:
                        continue
                    windows.add((left, top))
                    win = Window(left, top, 128, 128)
                    rgba = vrt.read((1, 2, 3, 4), window=win)
                    valid = rgba[3] > 0
                    if valid.mean() < p['minimum_valid_fraction']:
                        continue
                    mask = rasterize([(metric.buffer(p['road_mask_radius_m']), 1)], out_shape=(128, 128),
                                     transform=window_transform(win, grid)).astype(bool) & valid
                    if mask.sum() < 25:
                        continue
                    rgb = rgba[:3].transpose(1, 2, 0).copy()
                    rgb[~valid] = 128
                    stem = f'{road["id"]}-{index}.png'
                    image_path, mask_path = target / 'crops' / stem, target / 'masks' / stem
                    Image.fromarray(rgb).save(image_path)
                    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                    row['crops'].append({'image': image_path.relative_to(WORK).as_posix(),
                                         'mask': mask_path.relative_to(WORK).as_posix(),
                                         'crop_label': int(metric.intersection(flood_regions).intersection(
                                             box(*(grid * (left, top + 128)), *(grid * (left + 128, top)))).length > 1e-8),
                                         'window': [left, top], 'valid_fraction': float(valid.mean())})
                if row['crops']:
                    rows.append(row)
                else:
                    excluded['no_eligible_crop'] += 1
    qa_panel(rows, target / 'qa.jpg')
    provenance = {'scene': name, 'event': sup['event_by_scene'][name], 'split': scene['split'],
                  'eligible': len(rows), 'flooded': sum(r['label'] for r in rows), 'excluded': dict(excluded),
                  'bounds_wgs84': list(bounds_wgs84), 'source_sha256': {k: sha(v) for k, v in paths.items()},
                  'protocol_sha256': sha(SPEC / 'protocol.json'), 'supplement_sha256': sha(SPEC / 'supplement.json'),
                  'derived_sha256': {c[k]: sha(WORK / c[k]) for r in rows for c in r['crops'] for k in ('image', 'mask')}}
    save(target / 'provenance.json', provenance)
    write_rows(target / 'manifest.jsonl', rows)
    if not keep_raw:
        # Only the newly downloaded, pinned raster cache is removed. Derived crops and source hashes remain.
        assert paths['image'].resolve().parent == RAW.resolve()
        paths['image'].unlink()
    print(json.dumps({k: v for k, v in provenance.items() if k not in ('derived_sha256', 'source_sha256')}), flush=True)
    return rows


def germany_export():
    """Generate geometry masks locally; transfer training-only RGB and masks together."""
    from dataset import metric_transforms
    p, _ = specs()
    rows = []
    target = WORK / 'germany'
    if (target / 'manifest.jsonl').exists():
        return read_rows(target / 'manifest.jsonl')
    (target / 'crops').mkdir(parents=True, exist_ok=True)
    (target / 'masks').mkdir(exist_ok=True)
    for row in read_rows(ROOT / 'work/manifest.jsonl'):
        if row['status'] != 'eligible' or row['split'] != 'train':
            continue
        with rasterio.open(ROOT / 'data/Germany' / row['pre']) as source:
            to_meters, to_wgs = metric_transforms(32632)
            polygon = transform(Transformer.from_crs(4326, source.crs, always_xy=True).transform,
                                transform(to_wgs, transform(to_meters, shape(row['geometry'])).buffer(p['road_mask_radius_m'])))
            crops = []
            for i, crop in enumerate(row['crops']):
                stem = f'{row["segment_id"]}-{i}.png'
                mask = rasterize([(polygon, 1)], out_shape=(128, 128),
                                 transform=window_transform(Window(*crop['window']), source.transform))
                assert mask.sum() >= 25
                image_path, mask_path = target / 'crops' / stem, target / 'masks' / stem
                shutil.copyfile(ROOT / 'work/crops' / crop['images'][1], image_path)
                Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                crops.append({'image': image_path.relative_to(WORK).as_posix(), 'mask': mask_path.relative_to(WORK).as_posix()})
        rows.append({'segment_id': 'germany:' + row['segment_id'], 'source_road_id': row['source_road_id'],
                     'scene': 'Germany-west', 'event': 'Germany flood 2021', 'split': 'train',
                     'label': row['label'], 'crops': crops})
    assert len(rows) == 385 and sum(r['label'] for r in rows) == 95
    write_rows(target / 'manifest.jsonl', rows)
    qa_panel(rows, target / 'qa.jpg')
    save(target / 'provenance.json', {'source_manifest_sha256': sha(ROOT / 'work/manifest.jsonl'),
         'train_only': True, 'roads': len(rows), 'source_ids': len({r['source_road_id'] for r in rows}),
         'derived_sha256': {c[k]: sha(WORK / c[k]) for r in rows for c in r['crops'] for k in ('image', 'mask')}})
    return rows


def prepare(split):
    p, _ = specs()
    path = WORK / f'{split}.jsonl'
    if path.exists():
        raise RuntimeError(f'Refuse to overwrite {path}')
    if split == 'test':
        assert (WORK / 'selected_checkpoints.json').exists(), 'Freeze selected models before test preparation'
    rows = read_rows(WORK / 'germany/manifest.jsonl') if split == 'train' else []
    for scene in p['scenes']:
        if scene['split'] == split:
            rows.extend(scene_prepare(scene))
    seen, unique, duplicates = set(), [], []
    for row in rows:
        if 'geometry_metric' in row:
            coords = tuple((round(x), round(y)) for x, y in row['geometry_metric'])
            key = (row['event'], row['metric_epsg'], min(coords, tuple(reversed(coords))))
            if key in seen:
                duplicates.append(row['segment_id'])
                continue
            seen.add(key)
        unique.append(row)
    assert len({r['segment_id'] for r in unique}) == len(unique)
    assert len({r['label'] for r in unique}) == 2, f'{split}: require both labels, no alternate test selection'
    write_rows(path, unique)
    counts = Counter((r['event'], r['label']) for r in unique)
    save(WORK / f'{split}_summary.json', {'rows_by_event_label': [{'event': e, 'label': y, 'count': n}
         for (e, y), n in sorted(counts.items())], 'duplicates_excluded': duplicates,
         'roads': len(unique), 'flooded': sum(r['label'] for r in unique),
         'crops': sum(len(r['crops']) for r in unique), 'manifest_sha256': sha(path),
         'maximum_precision_at_20': min(20, sum(r['label'] for r in unique)) / 20})
    # Every available scene must be spatially separated across event splits and from protected Idalia.
    scenes = [json.loads(f.read_text()) for f in (WORK / 'scenes').glob('*/provenance.json')]
    protected = box(267925, 3283898, 271493, 3285328)
    protected = transform(Transformer.from_crs(32617, 4326, always_xy=True).transform, protected)
    for i, a in enumerate(scenes):
        assert not box(*a['bounds_wgs84']).intersects(protected), 'Protected Idalia overlap'
        for b in scenes[:i]:
            if a['split'] != b['split']:
                assert not box(*a['bounds_wgs84']).intersects(box(*b['bounds_wgs84'])), 'Cross-split footprint overlap'
    save(WORK / 'spatial_audit.json', {'scene_bounds': [{k: v[k] for k in ('scene', 'split', 'event', 'bounds_wgs84')}
         for v in scenes], 'cross_split_bounding_boxes_disjoint': True, 'protected_idalia_disjoint': True,
         'protected_ida_event_excluded_by_inventory': True})
    print(json.dumps(json.loads((WORK / f'{split}_summary.json').read_text())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['germany', 'train', 'validation', 'test', 'smoke-scene'])
    args = parser.parse_args()
    if args.stage == 'germany':
        germany_export()
    elif args.stage == 'smoke-scene':
        scene_prepare(next(s for s in specs()[0]['scenes'] if s['name'] == '0827-B-02'), keep_raw=True)
    else:
        prepare(args.stage)
