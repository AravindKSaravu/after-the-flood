"""Audit unused road labels for validation expansion; no fitting or test scoring."""
from collections import Counter
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from shapely.geometry import Polygon

from multievent_data import aligned_line, save, sha

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/event_expansion'
REV = '5b7d32ca39ec441edcf79390c04ff61a34763417'
BASE = f'https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs/resolve/{REV}/'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / 'work/event_expansion/metadata'
    cache.mkdir(parents=True, exist_ok=True)
    tree = json.loads((ROOT / 'work/crasar-tree.json').read_text())
    lookup = {r['path']: r for r in tree}
    scenes = sorted(r['path'] for r in tree if '/road_damage_assessment/100' in r['path'])
    result = []
    for path in scenes:
        name = Path(path).name.removesuffix('.geo.tif.json')
        split = path.split('/')[0]
        paths = {'labels': path, 'alignment': path.replace('road_damage_assessment', 'road_alignment_adjustments'),
                 'image': f'{split}/imagery/UAS/{name}.geo.tif'}
        loaded = {}
        hashes = {}
        for kind in ('labels', 'alignment'):
            target = cache / f'{name}-{kind}.json'
            if not target.exists():
                target.write_bytes(urlopen(BASE + paths[kind], timeout=60).read())
            loaded[kind] = json.loads(target.read_text())
            hashes[kind] = sha(target)
        polygons = [(Polygon([(q['x'], q['y']) for q in p['pixels']]), p['label'])
                    for p in loaded['labels']['polygons']]
        counts = Counter()
        positives = []
        for road in loaded['labels']['road_lines']:
            line = aligned_line(road, np.array(loaded['alignment']))
            labels = {label for poly, label in polygons if line.intersection(poly).length > 1e-8}
            if 'Not Able To Determine' in labels:
                counts['unknown'] += 1
            else:
                flooded = int(bool(labels & {'Partial Flooding', 'Total Flooding'}))
                counts[str(flooded)] += 1
                if flooded:
                    positives.append(road['id'])
        item = {'scene': name, 'event': 'Hurricane Ian 2022', 'counts_before_image_eligibility': dict(counts),
                'positive_source_ids': positives, 'source_sha256': hashes,
                'files': {k: lookup[v] for k, v in paths.items()},
                'was_previous_validation_scene': split == 'valid'}
        result.append(item)
        print(name, dict(counts), flush=True)
    save(OUT / 'ian_inventory.json', {'dataset': 'CRASAR/CRASAR-U-DROIDs', 'revision': REV, 'scenes': result,
         'note': 'Development-label feasibility only, before fitting. Counts precede spatial deduplication and image eligibility. Existing validation predictions unchanged.'})
    print('Metadata positive source lines:', sum(s['counts_before_image_eligibility'].get('1', 0) for s in result))


if __name__ == '__main__':
    main()
