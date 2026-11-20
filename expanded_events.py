"""Prepare expanded event-separated development data and one frozen Florence exposure test."""
import os
os.environ.setdefault('FLOOD_EXPERIMENT', 'event_expansion')
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, box
from shapely.strtree import STRtree

import multievent_data as data
from multievent_data import ROOT, SPEC, WORK, sha, save, specs, read_rows, write_rows, transform
import extent_roads


def historical():
    p, _ = specs()
    reference = json.loads((SPEC / 'historical_reference.json').read_text())
    checked = 0
    for name, digest in reference.items():
        path = ROOT / name
        if path.exists():
            assert sha(path) == digest, name
            checked += 1
        else:
            assert os.name != 'nt', 'All original local evaluation files must be present'
    for name, path in p['prior_models'].items():
        staged = WORK / 'baselines' / (name + ('.joblib' if path.endswith('.joblib') else '.pt'))
        assert sha(staged if staged.exists() else ROOT / path) == p['prior_sha256'][name], name
    return {'historical_files_checked': checked, 'not_mirrored_on_server': len(reference) - checked, 'checkpoints_checked': len(p['prior_models'])}


def old_rows(kind):
    path = ROOT / f'work/multievent/{kind}.jsonl'
    if not path.exists():
        path = ROOT / f'work/multievent/rutgers/1357150/{kind}.jsonl'
    rows = read_rows(path)
    assert sha(path) == specs()[1]['reuse_manifest_sha256'][kind]
    result = []
    for row in rows:
        crops = [{**c, 'image': '../multievent/' + c['image'], 'mask': '../multievent/' + c['mask']} for c in row['crops']]
        result.append({**row, 'crops': crops})
    return result


def deduplicate_validation(rows):
    """Collapse spatially redundant near-parallel same-event lines, excluding label conflicts."""
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    geometries = [LineString(r['geometry_metric']) for r in rows]
    tree = STRtree(geometries)
    for i, geometry in enumerate(geometries):
        delta = np.array(geometry.coords[-1]) - np.array(geometry.coords[0])
        norm = np.linalg.norm(delta)
        if norm == 0:
            continue
        for j in tree.query(geometry.buffer(3)):
            if j >= i or rows[i]['event'] != rows[j]['event'] or rows[i]['metric_epsg'] != rows[j]['metric_epsg']:
                continue
            other = geometries[j]
            d = np.array(other.coords[-1]) - np.array(other.coords[0])
            if np.linalg.norm(d) == 0 or abs(np.dot(delta, d) / norm / np.linalg.norm(d)) < np.cos(np.deg2rad(20)):
                continue
            short, long = (geometry, other) if geometry.length <= other.length else (other, geometry)
            if short.intersection(long.buffer(3, cap_style=2)).length >= .8 * short.length:
                parent[find(i)] = find(j)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(find(i), []).append(row)
    selected, audit = [], []
    for group in groups.values():
        conflict = len({r['label'] for r in group}) > 1
        best = min(group, key=lambda r: (-r['length_m'], r['segment_id']))
        if not conflict:
            selected.append(best)
        if conflict or len(group) > 1:
            audit.append({'members': [r['segment_id'] for r in group],
                          'kept': None if conflict else best['segment_id'], 'conflicting_targets': conflict})
    return sorted(selected, key=lambda r: r['segment_id']), audit


def audit_geometry(train, validation, test=None):
    events = [{r['event'] for r in train}, {r['event'] for r in validation}]
    assert not events[0] & events[1]
    if test:
        assert not ({r['event'] for r in test} & (events[0] | events[1]))
    all_groups = [train, validation] + ([test] if test else [])
    id_sets = [{r['segment_id'] for r in g} for g in all_groups]
    for i, group in enumerate(id_sets):
        for other in id_sets[:i]:
            assert not group & other
    bboxes = {}
    for rows in all_groups:
        for row in rows:
            if 'geometry_metric' not in row:
                continue
            geometry = transform(Transformer.from_crs(row['metric_epsg'], 4326, always_xy=True).transform,
                                 LineString(row['geometry_metric']))
            bboxes.setdefault(row['event'], []).append(geometry.bounds)
    envelopes = {event: [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
                 for event, bs in bboxes.items()}
    protected = specs()[1]['protected_Michael_bounds_wgs84']
    idalia = transform(Transformer.from_crs(32617, 4326, always_xy=True).transform, box(267925, 3283898, 271493, 3285328))
    for event, bounds in envelopes.items():
        assert not box(*bounds).intersects(box(*protected)), event
        assert not box(*bounds).intersects(idalia), event
    save(WORK / 'spatial_audit.json', {'event_envelopes_wgs84': envelopes, 'event_roles_disjoint': True,
         'IDs_disjoint': True, 'protected_Michael_Idalia_bounds_disjoint': True,
         'Ida_event_excluded_by_inventory': True, 'Germany_only_original_train': True})


def summary(rows, duplicates=None):
    counts = Counter((r['event'], r['label']) for r in rows)
    return {'roads': len(rows), 'flooded': sum(r['label'] for r in rows), 'crops': sum(len(r['crops']) for r in rows),
            'rows_by_event_label': [{'event': event, 'label': label, 'count': count} for (event, label), count in sorted(counts.items())],
            'spatial_groups_collapsed_or_excluded': len(duplicates or [])}


def development():
    historical()
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK / 'train.jsonl').exists() and (WORK / 'validation.jsonl').exists():
        stamp = json.loads((WORK / 'development_verified.json').read_text())
        for name, digest in stamp['files_sha256'].items():
            assert sha(WORK / name) == digest
        assert stamp['protocol_sha256'] == sha(SPEC / 'protocol.json')
        print('Verified cached development manifests; no overwrite', flush=True)
        return
    original_train = old_rows('train')
    for name, digest in specs()[1]['reused_crops_sha256'].items():
        assert sha(ROOT / 'work/multievent' / name) == digest, name
    train = [r for r in original_train if r['event'] != 'Hurricane Laura 2020']
    validation = [{**r, 'split': 'validation'} for r in original_train if r['event'] == 'Hurricane Laura 2020'] + old_rows('validation')
    train.extend(extent_roads.prepare('train'))
    inventory = json.loads((SPEC / 'ian_inventory.json').read_text())
    for item in inventory['scenes']:
        if item['was_previous_validation_scene']:
            continue
        validation.extend(data.scene_prepare({'name': item['scene'], 'split': 'validation', 'event': item['event'], 'files': item['files']}))
    validation, dedup = deduplicate_validation(validation)
    p, _ = specs()
    assert {r['event'] for r in train} == set(p['train_event_names'])
    assert {r['event'] for r in validation} == set(p['validation_event_names'])
    assert sum(r['label'] for r in validation) >= 50, 'Require >=50 spatially deduplicated validation positives; no claim from crop count'
    for event in p['validation_event_names']:
        assert sum(r['label'] for r in validation if r['event'] == event) >= 10
    for row in train + validation:
        assert all((WORK / c[k]).is_file() for c in row['crops'] for k in ('image', 'mask'))
    audit_geometry(train, validation)
    save(WORK / 'validation_deduplication.json', dedup)
    write_rows(WORK / 'train.jsonl', train)
    write_rows(WORK / 'validation.jsonl', validation)
    save(WORK / 'train_summary.json', summary(train))
    save(WORK / 'validation_summary.json', summary(validation, dedup))
    save(WORK / 'development_verified.json', {'protocol_sha256': sha(SPEC / 'protocol.json'),
         'supplement_sha256': sha(SPEC / 'supplement.json'),
         'files_sha256': {f.name: sha(f) for f in WORK.glob('*.jsonl')},
         'historical_files_unchanged': historical()})
    print('DEVELOPMENT DATA READY ' + json.dumps({'train': summary(train), 'validation': summary(validation, dedup)}), flush=True)


def test():
    assert (WORK / 'selected_checkpoints.json').exists()
    rows = extent_roads.prepare('test')
    assert len(rows) >= 20 and 0 < sum(r['label'] for r in rows) < len(rows)
    audit_geometry(read_rows(WORK / 'train.jsonl'), read_rows(WORK / 'validation.jsonl'), rows)
    write_rows(WORK / 'test.jsonl', rows)
    save(WORK / 'test_summary.json', {**summary(rows), 'label_standard': 'reviewed extent-derived road exposure',
         'maximum_precision_at_20': min(20, sum(r['label'] for r in rows)) / 20})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['development', 'test'])
    args = parser.parse_args()
    {'development': development, 'test': test}[args.stage]()
