"""Audit saved independent predictions and summarize seed robustness; no training."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from independent_idalia import OUT, WORK, sha, save, verify


def main():
    p = json.loads((OUT / 'protocol.json').read_text())
    n = verify(p)
    frozen = OUT / 'frozen_outputs.json'
    if frozen.exists():
        for name, digest in json.loads(frozen.read_text()).items():
            assert sha(OUT / name) == digest, name
    rows = [r for r in json.loads((OUT / 'manifest.json').read_text()) if r['status'] == 'eligible']
    labels = {r['segment_id']: r['label'] for r in rows}
    metrics = json.loads((OUT / 'metrics.json').read_text())
    shortlists = {}
    for name, m in metrics['models'].items():
        ranked = list(csv.DictReader((OUT / f'{name}_predictions.csv').open()))
        assert len(ranked) == len(labels) == len({r['segment_id'] for r in ranked})
        assert {r['segment_id']: int(r['label']) for r in ranked} == labels
        assert [int(r['rank']) for r in ranked] == list(range(1, len(labels) + 1))
        assert ranked == sorted(ranked, key=lambda r: (-float(r['score']), r['segment_id']))
        assert ranked[:20] == list(csv.DictReader((OUT / f'{name}_top20.csv').open()))
        assert sum(int(r['label']) for r in ranked[:20]) == m['found']
        assert np.isclose(average_precision_score([int(r['label']) for r in ranked],
                                                 [float(r['score']) for r in ranked]), m['average_precision'])
        shortlists[name] = {r['segment_id'] for r in ranked[:20]}
    summary = {}
    for group in ['Germany_only', 'frozen_head', 'FloodNet']:
        members = [metrics['models'][f'{group}_{seed}'] for seed in (2026, 2027, 2028)]
        summary[group] = {'found_by_seed': [m['found'] for m in members],
                          'mean_precision_at_20': float(np.mean([m['precision_at_20'] for m in members])),
                          'sd_precision_at_20': float(np.std([m['precision_at_20'] for m in members], ddof=1)),
                          'mean_average_precision': float(np.mean([m['average_precision'] for m in members]))}
    differences = {}
    original = shortlists['original_post_logistic']
    for seed in (2026, 2027, 2028):
        selected = shortlists[f'FloodNet_{seed}']
        differences[str(seed)] = {
            'shared_picks': sorted(original & selected),
            'original_only_flooded': sorted(s for s in original - selected if labels[s]),
            'FloodNet_only_flooded': sorted(s for s in selected - original if labels[s])}
    summary_output = {'groups': summary, 'shortlist_differences_vs_original': differences,
         'random_expected_hits_at_20': 20 * sum(labels.values()) / len(labels),
         'interpretation': 'Seed repeats use the same scene and are not independent geographic replications.'}
    audit_output = {'historical_files_unchanged': n, 'checkpoint_hashes_match': True,
        'all_predictions_and_top20_verified': True, 'models': len(metrics['models']),
        'crop_sha256': {c['image']: sha(WORK / 'crops' / c['image']) for r in rows for c in r['crops']},
        'protocol_sha256': sha(OUT / 'protocol.json'), 'manifest_sha256': sha(OUT / 'manifest.json')}
    for name, obj in [('seed_summary.json', summary_output), ('audit.json', audit_output)]:
        path = OUT / name
        if path.exists():
            assert json.loads(path.read_text()) == obj, f'Frozen audit changed: {name}'
        else:
            save(path, obj)
    print(json.dumps(summary, indent=2))
    print('Historical hashes and all ten ranked exports verified.')


if __name__ == '__main__':
    main()
