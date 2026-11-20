"""Inference-only external road ranking; protocol is fixed before target inspection."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, Resampling
from rasterio.windows import Window
from shapely.geometry import LineString, Polygon
from shapely.ops import transform
from sklearn.metrics import average_precision_score
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from finetune import RoadModel

OUT = Path('results/independent_idalia')
WORK = Path('work/idalia')
DATA = Path('data/CRASAR_Idalia')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def verify(protocol):
    reference = json.loads((OUT / 'historical_reference.json').read_text())
    for path, digest in reference.items():
        assert sha(path) == digest, path
    for name, path in protocol['model_paths'].items():
        assert sha(path) == protocol['model_sha256'][name], name
    return len(reference)


def prepare(p):
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'crops').mkdir(exist_ok=True)
    a = json.loads((DATA / '20230830-SteinhatcheeRiver.geo.tif.json').read_text())
    vectors = np.array(json.loads((DATA / 'alignment.json').read_text()))
    polygons = [(Polygon([(q['x'], q['y']) for q in v['pixels']]), v['label']) for v in a['polygons']]
    assert all(poly.is_valid for poly, _ in polygons)
    exclusions, rows, geometry_keys = Counter(), [], set()
    audit = []
    with rasterio.open(DATA / '20230830-SteinhatcheeRiver.geo.tif') as src:
        affine, w, h = calculate_default_transform(src.crs, 'EPSG:32617', src.width, src.height,
                                                  *src.bounds, resolution=p['output_meters_per_pixel'])
        with WarpedVRT(src, crs='EPSG:32617', transform=affine, width=w, height=h,
                       resampling=Resampling.bilinear) as vrt:
            for road in sorted(a['road_lines'], key=lambda r: r['id']):
                points = np.array([(q['x'], q['y']) for q in road['pixels']])
                if road['source'].lower() != 'custom':
                    nearest = ((points[:, None, :] - vectors[None, :, 0, :]) ** 2).sum(2).argmin(1)
                    points = points + (vectors[nearest, 1] - vectors[nearest, 0])
                pixel_line = LineString(points)
                labels = sorted({label for polygon, label in polygons
                                 if pixel_line.intersection(polygon).length > 1e-8})
                line = transform(lambda x, y, z=None: src.transform * (np.asarray(x), np.asarray(y)), pixel_line)
                row = {'segment_id': road['id'], 'label': int(bool(set(labels) & set(p['positive_labels']))),
                       'annotation_labels': labels, 'length_m': line.length, 'crops': [],
                       'aligned_pixels': points.tolist(), 'metric_coordinates': list(line.coords)}
                reason = None
                if set(labels) & set(p['exclude_unknown']):
                    reason = 'unknown_annotation'
                elif line.length < p['minimum_road_length_meters']:
                    reason = 'short_road'
                key = min(tuple(map(tuple, points)), tuple(map(tuple, points[::-1])))
                if key in geometry_keys:
                    reason = 'duplicate_geometry'
                geometry_keys.add(key)
                if not reason:
                    count = max(1, math.ceil(line.length / p['sampling_step_meters']))
                    windows = set()
                    for i in range(count):
                        pt = line.interpolate((i + .5) / count, normalized=True)
                        x, y = (~affine) * (pt.x, pt.y)
                        if not (0 <= x < w and 0 <= y < h):
                            continue
                        left, top = min(w - 128, max(0, round(x) - 64)), min(h - 128, max(0, round(y) - 64))
                        if (left, top) in windows:
                            continue
                        windows.add((left, top))
                        rgba = vrt.read((1, 2, 3, 4), window=Window(left, top, 128, 128))
                        valid = rgba[3] > 0
                        if valid.mean() < p['minimum_valid_crop_fraction']:
                            continue
                        rgb = rgba[:3].transpose(1, 2, 0).copy()
                        rgb[~valid] = 128
                        name = f'{road["id"]}-{i}.png'
                        Image.fromarray(rgb).save(WORK / 'crops' / name)
                        row['crops'].append({'image': name, 'window': [left, top], 'valid_fraction': float(valid.mean())})
                    if not row['crops']:
                        reason = 'no_eligible_crop'
                row['status'] = reason or 'eligible'
                audit.append(row)
                if reason:
                    exclusions[reason] += 1
                else:
                    rows.append(row)
    assert len({r['segment_id'] for r in audit}) == len(audit)
    save(OUT / 'manifest.json', audit)
    save(OUT / 'preprocessing.json', {'source_roads': len(audit), 'eligible': len(rows),
         'flooded': sum(r['label'] for r in rows), 'crops': sum(len(r['crops']) for r in rows),
         'exclusions': dict(exclusions), 'source_sha256': {f.name: sha(f) for f in DATA.iterdir()},
         'native_resolution_m': .127, 'native_crs': 'EPSG:32617',
         'annotation_polygon_counts': dict(Counter(label for _, label in polygons)),
         'grid_transform': list(affine), 'grid_width': w, 'grid_height': h})
    save(OUT / 'schema_decisions.json', {
        'alignment': 'Publisher nearest-start-vector displacement applied to each OSM vertex; custom roads unchanged.',
        'labels': 'Positive if aligned line overlaps any flooding polygon by nonzero line length; unknown overlap excludes entire road.',
        'negative': 'Default clear road or other labeled damage without flooding. This target is flooding, not general passability.',
        'eligibility': 'At least one crop passes alpha validity. Full source-road label retained, including portions outside retained crops.',
        'sampling': 'Uniform interval midpoints at <=25m; shared 128x128 grid at 0.3m/pixel. Duplicate windows within a road removed.',
        'limitations': 'One aerial scene; source road units and annotation rules differ from SpaceNet. Adjacent roads and crops are correlated.'})
    print(json.loads((OUT / 'preprocessing.json').read_text()), flush=True)
    return rows


def score(p, rows):
    torch.set_num_threads(4)
    flat = [(i, crop['image']) for i, row in enumerate(rows) for crop in row['crops']]
    counts = np.bincount([i for i, _ in flat], minlength=len(rows))
    means = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]
    results = {}
    for name, path in p['model_paths'].items():
        if name == 'original_post_logistic':
            model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features.eval()
            totals = np.zeros((len(rows), 576), dtype=np.float64)
        else:
            model = RoadModel(False, pretrained=False)
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                ckpt = torch.load(path, map_location='cpu', weights_only=True)
            model.load_state_dict(ckpt['model'])
            model.eval()
            totals = np.zeros(len(rows), dtype=np.float64)
        with torch.inference_mode():
            for offset in range(0, len(flat), 32):
                batch = flat[offset:offset + 32]
                x = torch.from_numpy(np.stack([np.asarray(Image.open(WORK / 'crops' / f).convert('RGB'))
                                               for _, f in batch])).permute(0, 3, 1, 2).float() / 255
                x = (x - means) / std
                if name == 'original_post_logistic':
                    values = model(x).mean((2, 3)).numpy()
                else:
                    # Post-event path reads index 1 only. No before image is supplied or inferred.
                    values = model(torch.stack([x, x], dim=1)).numpy()
                np.add.at(totals, [i for i, _ in batch], values)
        if name == 'original_post_logistic':
            saved = joblib.load(path)
            scores = saved['head'].decision_function(saved['reducer'].transform((totals / counts[:, None]).astype(np.float32)))
        else:
            scores = totals / counts
        ranked = sorted([{'segment_id': r['segment_id'], 'label': r['label'], 'score': float(s)}
                         for r, s in zip(rows, scores)], key=lambda r: (-r['score'], r['segment_id']))
        for i, row in enumerate(ranked, 1):
            row['rank'] = i
        for suffix, subset in [('predictions', ranked), ('top20', ranked[:20])]:
            with (OUT / f'{name}_{suffix}.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=['segment_id', 'label', 'score', 'rank'])
                writer.writeheader()
                writer.writerows(subset)
        found = sum(r['label'] for r in ranked[:20])
        results[name] = {'found': found, 'precision_at_20': found / 20,
                         'recall_at_20': found / sum(r['label'] for r in rows),
                         'average_precision': float(average_precision_score([r['label'] for r in ranked], [r['score'] for r in ranked]))}
        print(name, results[name], flush=True)
    save(OUT / 'metrics.json', {'eligible': len(rows), 'flooded': sum(r['label'] for r in rows),
         'prevalence': sum(r['label'] for r in rows) / len(rows), 'budget': 20, 'models': results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare', 'score'], required=True)
    args = parser.parse_args()
    p = json.loads((OUT / 'protocol.json').read_text())
    n = verify(p)
    if args.stage == 'prepare':
        assert not (OUT / 'manifest.json').exists(), 'Refuse to overwrite frozen candidate manifest'
        prepare(p)
    else:
        assert not (OUT / 'metrics.json').exists(), 'Refuse to overwrite frozen evaluation'
        rows = [r for r in json.loads((OUT / 'manifest.json').read_text()) if r['status'] == 'eligible']
        score(p, rows)
    assert verify(p) == n
    save(OUT / f'{args.stage}_verification.json', {'historical_files_unchanged': n,
         'checkpoint_hashes_match': True, 'protocol_sha256': sha(OUT / 'protocol.json')})


if __name__ == '__main__':
    main()
