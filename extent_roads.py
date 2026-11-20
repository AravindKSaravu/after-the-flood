"""Reviewed-extent-derived road exposure data; never presents these targets as direct road truth."""
import os
os.environ.setdefault('FLOOD_EXPERIMENT', 'event_expansion')
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import hashlib
import errno
import json
import math
from pathlib import Path
import re
import shutil
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image
import rasterio
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, Resampling
from rasterio.windows import Window, transform as window_transform
from pyproj import Transformer
import shapefile
from shapely.geometry import shape, box, LineString
from shapely.strtree import STRtree

from multievent_data import ROOT, SPEC, WORK, RAW, specs, sha, save, transform, write_rows, read_rows, qa_panel


def normalized(value):
    return re.sub('[^a-z0-9]', '', value.lower())


def fetch_archive():
    p, _ = specs()
    source = p['new_source']
    path = RAW / 'Inundation2Depth-Raw.zip'
    RAW.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == source['bytes']:
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'md5').hexdigest() == source['md5']:
                return path
    marker = RAW / 'archive_parts.json'
    block = 32 * 1024 ** 2
    completed = set(json.loads(marker.read_text()) if marker.exists() else [])
    if not path.exists() or path.stat().st_size != source['bytes']:
        with path.open('wb') as output:
            output.truncate(source['bytes'])
        completed = set()
    def part(index):
        start, end = index * block, min(source['bytes'], (index + 1) * block) - 1
        for attempt in range(5):
            try:
                with urlopen(Request(source['url'], headers={'Range': f'bytes={start}-{end}'}), timeout=180) as response:
                    assert response.status == 206 and response.headers['Content-Range'].startswith(f'bytes {start}-')
                    data = response.read(end - start + 1)
                assert len(data) == end - start + 1
                with path.open('r+b') as output:
                    output.seek(start)
                    output.write(data)
                return index
            except OSError as error:
                if error.errno in (errno.EDQUOT, errno.ENOSPC):
                    raise
                if attempt == 4:
                    raise
                time.sleep(min(10 * (attempt + 1), 60))
    pending = [i for i in range(math.ceil(source['bytes'] / block)) if i not in completed]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index in pool.map(part, pending):
            completed.add(index)
            save(marker, sorted(completed))
            print(json.dumps({'stage': 'INUNDATION_ARCHIVE', 'completed_parts': len(completed),
                              'total_parts': math.ceil(source['bytes'] / block)}), flush=True)
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'md5').hexdigest()
    assert digest == source['md5'], 'Published archive MD5 mismatch; do not use partial data'
    save(WORK / 'archive_provenance.json', {'url': source['url'], 'bytes': path.stat().st_size,
                                          'md5': digest, 'sha256': sha(path)})
    return path


def full_scenes_archive():
    path = fetch_archive()
    target = RAW / 'FullScenes.zip'
    marker = RAW / 'fullscene_cache.json'
    if target.exists() and marker.exists():
        assert sha(target) == json.loads(marker.read_text())['sha256']
        return target
    with ZipFile(path) as outer, outer.open('Raw Data/Full Scenes.zip') as source, target.open('wb') as output:
        shutil.copyfileobj(source, output, length=8 * 1024 ** 2)
    save(marker, {'sha256': sha(target), 'bytes': target.stat().st_size})
    return target


def discover(archive):
    p, sup = specs()
    sites = p['new_source']['training_sites'] + p['new_source']['test_sites']
    site_by_key = {normalized(s): s for s in sites}
    site_by_key.update(sup['site_aliases'])
    selected = {s: {} for s in sites}
    inventory = []
    for info in archive.infolist():
        if Path(info.filename).suffix.lower() not in ('.tif', '.tiff'):
            continue
        inventory.append({'name': info.filename, 'bytes': info.file_size, 'crc32': info.CRC})
        stem = normalized(Path(info.filename).stem)
        site = site_by_key.get(stem)
        if site is None:
            choices = {s for k, s in site_by_key.items() if stem == k + '1' and normalized(s) + '2' not in site_by_key}
            if len(choices) == 1:
                site = choices.pop()
        parent = normalized(str(Path(info.filename).parent))
        kind = 'image' if any(s in parent for s in ('image', 'imagery', 'rgb', 'orthophoto')) else 'extent' if any(s in parent for s in ('extent', 'floodmask', 'inundationmask')) and 'depth' not in parent else None
        if site and kind:
            assert kind not in selected[site], f'Ambiguous {site}/{kind}'
            selected[site][kind] = info.filename
    missing = {s: sorted({'image', 'extent'} - set(v)) for s, v in selected.items() if set(v) != {'image', 'extent'}}
    save(WORK / 'source_layout.json', {'files': inventory, 'selected': selected, 'missing': missing})
    assert not missing, f'Documented source layout not found: {missing}; see source_layout.json. No training started.'
    return selected


def road_geometries():
    p, sup = specs()
    directory = RAW / 'roads'
    directory.mkdir(exist_ok=True)
    roads = []
    for county, record in sup['roads'].items():
        path = directory / f'{county}.zip'
        if not path.exists():
            with urlopen(record['url'], timeout=90) as source, path.open('wb') as target:
                shutil.copyfileobj(source, target)
        assert sha(path) == record['sha256']
        with ZipFile(path) as archive:
            names = {Path(n).suffix.lower(): n for n in archive.namelist()}
            import io
            reader = shapefile.Reader(shp=io.BytesIO(archive.read(names['.shp'])),
                                      shx=io.BytesIO(archive.read(names['.shx'])),
                                      dbf=io.BytesIO(archive.read(names['.dbf'])))
            projection = archive.read(names['.prj']).decode()
            converter = Transformer.from_crs(projection, 32617, always_xy=True).transform
            for item in reader.iterShapeRecords():
                attrs = item.record.as_dict()
                if attrs['MTFCC'] not in p['road_source']['mtfcc']:
                    continue
                line = transform(converter, shape(item.shape.__geo_interface__))
                roads.append({'id': f'TIGER2016:{county}:{attrs["LINEARID"]}', 'geometry': line,
                              'county': county, 'road_class': attrs['MTFCC']})
    return roads


def sample_exposure(line, extent, valid, affine, to_extent):
    parts = [line] if line.geom_type == 'LineString' else [p for p in getattr(line, 'geoms', []) if p.geom_type == 'LineString']
    flooded, observed, length = 0., 0., 0.
    for part in parts:
        if not part.length:
            continue
        count = max(1, math.ceil(part.length / .3))
        xy = np.array([part.interpolate((i + .5) / count, normalized=True).coords[0] for i in range(count)])
        x, y = to_extent(xy[:, 0], xy[:, 1])
        col, row = (~affine) * (x, y)
        col, row = np.floor(col).astype(int), np.floor(row).astype(int)
        inside = (col >= 0) & (row >= 0) & (col < extent.shape[1]) & (row < extent.shape[0])
        indices = np.flatnonzero(inside)
        indices = indices[valid[row[indices], col[indices]]]
        observed += len(indices) * part.length / count
        flooded += np.count_nonzero(extent[row[indices], col[indices]]) * part.length / count
        length += part.length
    return flooded, observed / length if length else 0.


def road_target(length, flooded, coverage, rules):
    if coverage < .95 or length < rules['minimum_clipped_length_m']:
        return None
    if flooded == 0:
        return 0
    if flooded >= rules['positive_min_flood_length_m'] and flooded / length >= rules['positive_min_flood_fraction']:
        return 1
    return None


def prepare_site(site, image, extent_path, roads, split):
    p, _ = specs()
    target = WORK / 'extent_sites' / normalized(site)
    if (target / 'manifest.jsonl').exists():
        provenance = json.loads((target / 'provenance.json').read_text())
        assert provenance['protocol_sha256'] == sha(SPEC / 'protocol.json')
        for name, digest in provenance['derived_sha256'].items():
            assert sha(WORK / name) == digest
        return read_rows(target / 'manifest.jsonl')
    (target / 'crops').mkdir(parents=True, exist_ok=True)
    (target / 'masks').mkdir(exist_ok=True)
    counts, rows = Counter(), []
    with rasterio.Env(GDAL_CACHEMAX=256 * 1024 ** 2), rasterio.open(image) as source, rasterio.open(extent_path) as labels:
        assert source.count >= 3, 'Require RGB imagery, not a terrain or depth layer'
        if source.dtypes[0] != 'uint8':
            probe = source.read((1, 2, 3), out_shape=(3, 128, 128), masked=True).compressed()
            assert len(probe) and probe.min() >= 0 and 1 < probe.max() <= 255, 'Require original raw RGB DN 0..255'
        values = labels.read(1)
        valid = np.isfinite(values)
        if labels.nodata is not None and labels.nodata != 0:
            valid &= values != labels.nodata
        unique = set(np.unique(values[valid]).tolist())
        assert unique <= {0, 1, 255}, f'Unexpected reviewed extent values {unique}'
        extent = (values != 0) & valid
        del values
        bounds = transform(Transformer.from_crs(source.crs, 32617, always_xy=True).transform, box(*source.bounds))
        bounds = bounds.intersection(transform(Transformer.from_crs(labels.crs, 32617, always_xy=True).transform, box(*labels.bounds)))
        grid, width, height = calculate_default_transform(source.crs, 32617, source.width, source.height,
                        *source.bounds, resolution=p['meters_per_pixel'])
        to_extent = Transformer.from_crs(32617, labels.crs, always_xy=True).transform
        tree = STRtree([r['geometry'] for r in roads])
        has_alpha = rasterio.enums.ColorInterp.alpha in source.colorinterp
        with WarpedVRT(source, crs='EPSG:32617', transform=grid, width=width, height=height,
                       add_alpha=not has_alpha, resampling=Resampling.bilinear) as vrt:
            for index in sorted(tree.query(bounds)):
                original = roads[index]
                geometry = original['geometry'].intersection(bounds)
                parts = [geometry] if geometry.geom_type == 'LineString' else list(geometry.geoms) if geometry.geom_type == 'MultiLineString' else []
                for part_index, line in enumerate(parts):
                    flooded, coverage = sample_exposure(line, extent, valid, labels.transform, to_extent)
                    label = road_target(line.length, flooded, coverage, p['derived_road_labels'])
                    if label is None:
                        counts['ambiguous_short_or_unobserved'] += 1
                        continue
                    sid = original['id'] + f':{part_index}'
                    row = {'segment_id': sid, 'source_road_id': original['id'], 'scene': site,
                           'event': 'Hurricane Matthew 2016' if split == 'train' else 'Hurricane Florence 2018',
                           'split': split, 'label': label, 'label_source': 'reviewed extent-derived road exposure',
                           'length_m': line.length, 'flood_length_m': flooded, 'geometry_metric': list(line.coords),
                           'metric_epsg': 32617, 'crops': []}
                    count = max(1, math.ceil(line.length / p['sampling_step_m']))
                    seen = set()
                    for i in range(count):
                        point = line.interpolate((i + .5) / count, normalized=True)
                        x, y = (~grid) * (point.x, point.y)
                        left, top = min(width - 128, max(0, round(x) - 64)), min(height - 128, max(0, round(y) - 64))
                        if (left, top) in seen:
                            continue
                        seen.add((left, top))
                        window = Window(left, top, 128, 128)
                        rgb = np.clip(vrt.read((1, 2, 3), window=window).transpose(1, 2, 0), 0, 255).round().astype(np.uint8)
                        observed = vrt.dataset_mask(window=window) > 0
                        if observed.mean() < p['minimum_valid_fraction']:
                            continue
                        local = window_transform(window, grid)
                        mask = rasterize([(line.buffer(4), 1)], out_shape=(128, 128), transform=local).astype(bool) & observed
                        if mask.sum() < 25:
                            continue
                        rgb[~observed] = 128
                        visible = line.intersection(box(*(grid * (left, top + 128)), *(grid * (left + 128, top))))
                        local_flood, _ = sample_exposure(visible, extent, valid, labels.transform, to_extent)
                        if split == 'train' and 0 < local_flood < p['derived_road_labels']['training_crop_positive_min_flood_length_m']:
                            continue
                        stem = hashlib.sha256(f'{site}:{sid}:{i}'.encode()).hexdigest()[:24] + '.png'
                        image_path, mask_path = target / 'crops' / stem, target / 'masks' / stem
                        Image.fromarray(rgb).save(image_path)
                        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                        row['crops'].append({'image': image_path.relative_to(WORK).as_posix(), 'mask': mask_path.relative_to(WORK).as_posix(),
                                             'crop_label': int(local_flood >= 3), 'valid_fraction': float(observed.mean())})
                    if row['crops']:
                        rows.append(row)
                    else:
                        counts['no_eligible_crop'] += 1
        bbox = transform(Transformer.from_crs(32617, 4326, always_xy=True).transform, bounds).bounds
    qa_panel(rows, target / 'qa.jpg')
    save(target / 'provenance.json', {'site': site, 'event': row['event'] if rows else None, 'bounds_wgs84': list(bbox),
         'roads': len(rows), 'flooded': sum(r['label'] for r in rows), 'exclusions': dict(counts),
         'source_sha256': {'image': sha(image), 'extent': sha(extent_path)}, 'protocol_sha256': sha(SPEC / 'protocol.json'),
         'derived_sha256': {c[k]: sha(WORK / c[k]) for r in rows for c in r['crops'] for k in ('image', 'mask')}})
    write_rows(target / 'manifest.jsonl', rows)
    print(json.dumps({'site': site, 'roads': len(rows), 'flooded': sum(r['label'] for r in rows)}), flush=True)
    return rows


def prepare(split):
    p, _ = specs()
    if split == 'test':
        assert (WORK / 'selected_checkpoints.json').exists(), 'Freeze all checkpoints before Florence label processing'
    source = full_scenes_archive()
    roads = road_geometries()
    result = []
    with ZipFile(source) as archive:
        selected = discover(archive)
        for site in p['new_source']['training_sites' if split == 'train' else 'test_sites']:
            files = {}
            for kind, member in selected[site].items():
                target = RAW / f'current-{kind}.tif'
                with archive.open(member) as data, target.open('wb') as output:
                    shutil.copyfileobj(data, output, length=8 * 1024 ** 2)
                files[kind] = target
            site_rows = prepare_site(site, files['image'], files['extent'], roads, split)
            assert site_rows, f'No eligible roads for declared site {site}; do not silently omit it'
            result.extend(site_rows)
            for file in files.values():
                file.unlink()
        if split == 'train':
            # Inspect only test RGB headers for geographic leakage; never open Florence extent arrays here.
            test_bounds = {}
            for site in p['new_source']['test_sites']:
                temporary = RAW / 'header-only-image.tif'
                with archive.open(selected[site]['image']) as source, temporary.open('wb') as output:
                    shutil.copyfileobj(source, output, length=8 * 1024 ** 2)
                with rasterio.open(temporary) as image:
                    bounds = transform(Transformer.from_crs(image.crs, 4326, always_xy=True).transform, box(*image.bounds)).bounds
                test_bounds[site] = list(bounds)
                temporary.unlink()
            train_bounds = {s: json.loads((WORK / 'extent_sites' / normalized(s) / 'provenance.json').read_text())['bounds_wgs84']
                            for s in p['new_source']['training_sites']}
            for train_site, bounds in train_bounds.items():
                for test_site, other in test_bounds.items():
                    assert not box(*bounds).intersects(box(*other)), f'Cross-event site overlap: {train_site}/{test_site}; stop before training'
            save(WORK / 'source_image_bounds.json', {'training_sites': train_bounds, 'heldout_RGB_header_bounds': test_bounds,
                 'Matthew_Florence_site_bounds_disjoint': True, 'Florence_extent_arrays_opened': False})
    # The same physical Census source line remains one inspection candidate across sites.
    merged = {}
    for row in result:
        if row['segment_id'] not in merged:
            merged[row['segment_id']] = row
        else:
            old = merged[row['segment_id']]
            old['label'] = max(old['label'], row['label'])
            old['crops'].extend(row['crops'])
    return list(merged.values())
