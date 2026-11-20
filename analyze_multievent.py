"""Audit downloaded Rutgers multi-event results and publish a separate immutable comparison."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from sklearn.metrics import average_precision_score

from multievent_data import ROOT, WORK, SPEC, read_rows, save, sha, specs


def analyze(job, verify_only=False):
    p, _ = specs()
    run = WORK / 'rutgers' / str(job)
    evaluation = run / 'evaluation'
    n = 0
    for name, digest in json.loads((SPEC / 'historical_reference.json').read_text()).items():
        assert sha(ROOT / name) == digest, name
        n += 1
    for name, digest in json.loads((evaluation / 'frozen_outputs.json').read_text()).items():
        assert sha(evaluation / name) == digest, name
    metrics = json.loads((evaluation / 'metrics.json').read_text())
    verification = json.loads((evaluation / 'verification.json').read_text())
    assert verification['protocol_sha256'] == sha(SPEC / 'protocol.json')
    assert verification['supplement_sha256'] == sha(SPEC / 'supplement.json')
    rows = read_rows(run / 'test.jsonl')
    train_rows = read_rows(run / 'train.jsonl')
    validation_rows = read_rows(run / 'validation.jsonl')
    assert {r['event'] for r in train_rows} == set(p.get('train_event_names', ['Germany flood 2021', 'Hurricane Harvey 2017', 'Hurricane Laura 2020']))
    assert {r['event'] for r in validation_rows} == set(p.get('validation_event_names', ['Hurricane Ian 2022']))
    test_event = 'Hurricane Florence 2018' if p.get('version') == 2 else 'Hurricane Michael 2018'
    assert {r['event'] for r in rows} == {test_event}
    id_sets = [{r['segment_id'] for r in group} for group in (train_rows, validation_rows, rows)]
    assert not (id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2])
    labels = {r['segment_id']: r['label'] for r in rows}
    assert len(labels) == metrics['eligible']
    assert sum(labels.values()) == metrics['flooded']
    for name, result in metrics['models'].items():
        ranked = list(csv.DictReader((evaluation / f'{name}_predictions.csv').open()))
        assert len(ranked) == len(labels)
        assert {r['segment_id']: int(r['label']) for r in ranked} == labels
        assert ranked == sorted(ranked, key=lambda r: (-float(r['score']), r['segment_id']))
        assert [int(r['rank']) for r in ranked] == list(range(1, len(labels) + 1))
        assert ranked[:20] == list(csv.DictReader((evaluation / f'{name}_top20.csv').open()))
        assert sum(int(r['label']) for r in ranked[:20]) == result['found']
        assert np.isclose(result['average_precision'], average_precision_score(
            [int(r['label']) for r in ranked], [float(r['score']) for r in ranked]))
    selected = json.loads((run / 'selected_checkpoints.json').read_text())
    for name, record in selected.items():
        method, seed = name.rsplit('_', 1)
        folder = run / 'runs' / f'{method}-{seed}'
        assert sha(folder / 'best.pt') == record['sha256'] == verification['checkpoint_sha256'][name]
        config = json.loads((folder / 'config.json').read_text())
        assert config['train_manifest_sha256'] == sha(run / 'train.jsonl')
        assert config['validation_manifest_sha256'] == sha(run / 'validation.jsonl')
        history = json.loads((folder / 'history.json').read_text())
        chosen = max(history, key=lambda h: (h['mean_scene_ap'], h.get('mean_group_found', h['found']) if p.get('selection_group') == 'event' else h['found']))
        import torch
        checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
        assert checkpoint['epoch'] == chosen['epoch']
        assert checkpoint['validation']['mean_scene_ap'] == chosen['mean_scene_ap']
        val_predictions = list(csv.DictReader((folder / 'validation_predictions.csv').open()))
        assert sum(int(r['label']) for r in val_predictions[:20]) == chosen['found']
    for name, path in p['prior_models'].items():
        assert sha(ROOT / path) == p['prior_sha256'][name] == verification['checkpoint_sha256'][name]
    target = SPEC / 'heldout'
    if verify_only:
        if target.exists():
            for name, digest in json.loads((target / 'frozen_outputs.json').read_text()).items():
                assert sha(target / name) == digest, name
            assert sha(target / 'metrics.json') == sha(evaluation / 'metrics.json')
        print(f'Verified {n:,} historical files, all {len(metrics["models"])} rankings, six selected checkpoint epochs/hashes, {len(p["prior_models"])} prior checkpoints, event separation, and frozen downloaded {test_event} outputs. Published={target.exists()}. No files changed.')
        return
    if target.exists():
        raise RuntimeError('Held-out comparison already published; refusing overwrite')
    shutil.copytree(evaluation, target)
    for name in ['train_summary.json', 'validation_summary.json', 'test_summary.json', 'spatial_audit.json']:
        shutil.copyfile(run / name, SPEC / name)
    table = '\n'.join(f'| {name} | {m["found"]} | {m["precision_at_20"]:.1%} | {m["average_precision"]:.3f} |'
                      for name, m in metrics['models'].items())
    road, control = metrics['groups']['road'], metrics['groups']['global']
    text = f'''# Multi-event road-focused results

Rutgers job {job} completed six matched runs. The new held-out event is {metrics['area']}.
All {metrics['eligible']} candidate roads, including {metrics['flooded']} flooded roads, were scored without test fitting or checkpoint selection.

Road-focused mean precision at 20: **{road['mean_precision_at_20']:.1%}**. Matched multi-event whole-crop control: **{control['mean_precision_at_20']:.1%}**.
The observed road-focus difference was {(road['mean_precision_at_20'] - control['mean_precision_at_20'])*100:.1f} percentage points.
Individual seed counts were {road['found_by_seed']} versus {control['found_by_seed']}.

| Model | Flooded found / 20 | Precision at 20 | AP |
| --- | ---: | ---: | ---: |
{table}

The maximum possible precision at 20 on this candidate set is **{metrics['maximum_possible_precision_at_20']:.1%}** because of the number of flooded roads available.
A random shortlist would find {metrics['random_expected_hits_at_20']:.2f} flooded roads on average.
Report recall at 20 and AP alongside precision; an 80–85% target may be mathematically impossible on this event.
The three seeds reuse the same test event and are not independent geographic replications. No winner should be chosen using these test scores.

Training events: {', '.join(p.get('train_event_names', ['Germany flood 2021', 'Hurricane Harvey 2017', 'Hurricane Laura 2020']))}. Validation events: {', '.join(p.get('validation_event_names', ['Hurricane Ian 2022']))}.
The road-focused model pools features using known road geometry; its input masks contain no flooding labels. The global control shares the architecture and training data but uses all-ones masks.
CRASAR training crops use localized polygon/road-overlap targets; Germany retains its source-road labels. Test labels describe any flooding along the full source road, with fixed mean-logit aggregation.
The dataset is aerial imagery with annotation rules and road units different from SpaceNet. This is one event and does not establish broad reliability or satellite deployment performance.

All {n:,} earlier result-file hashes and every prior checkpoint matched their frozen reference. Full rankings and top-20 exports passed independent count, ID, label, sort, and AP audits.
The {test_event} evaluation is now frozen; preserve it outside future fitting and model selection.

Read [MULTIEVENT_PLAN.md](MULTIEVENT_PLAN.md), [metrics](results/multievent/heldout/metrics.json), [input QA](results/multievent/heldout/test_input_qa.jpg), and [verification](results/multievent/heldout/verification.json).
'''
    if p.get('version') == 2:
        text = text.replace('# Multi-event road-focused results', '# Expanded-event results: Florence road-inundation exposure\n\n**Label standard:** reviewed extent-derived road exposure, authorized by the user. This is not direct human road-flood ground truth or vehicle passability.')
        text = text.replace('MULTIEVENT_PLAN.md', 'EVENT_EXPANSION_PLAN.md').replace('results/multievent/', 'results/event_expansion/')
        text += '\nThe new test labels measure reviewed extent-derived road inundation exposure, not direct human road labels or vehicle passability. Extent mapping used model assistance plus visual review; positional errors, bridges and image timing can affect these labels. Do not compare this score as if it had the same label standard as the older road-annotation tests.\n'
    if metrics['prevalence'] >= .9:
        text = text.replace('\nRutgers job', f'\n**Interpretation warning:** {metrics["flooded"]} of {metrics["eligible"]} candidates ({metrics["prevalence"]:.1%}) are positive. Randomly checking 20 roads already finds {metrics["random_expected_hits_at_20"]:.2f} positives on average. A perfect top-20 shortlist therefore provides little evidence of discrimination; these results cannot establish a best architecture or broad reliability.\n\nRutgers job', 1)
    report = ROOT / ('EVENT_EXPANSION_RESULTS.md' if p.get('version') == 2 else 'MULTIEVENT_RESULTS.md')
    assert not report.exists()
    report.write_text(text, encoding='utf-8')
    save(SPEC / 'completion_audit.json', {'job': str(job), 'historical_files_unchanged': n,
         'all_rankings_verified': len(metrics['models']), 'new_checkpoints_verified': 6, 'prior_checkpoints_verified': len(p['prior_models'])})
    with (ROOT / 'PROJECT.md').open('a', encoding='utf-8') as project:
        project.write(f'\n## Multi-event GPU result milestone\n\n- Rutgers job {job} completed all six runs and the one-time {test_event} test. '
                      f'Road-focused precision averaged {road["mean_precision_at_20"]:.1%}, versus {control["mean_precision_at_20"]:.1%} '
                      f'for the matched global control. {metrics["eligible"]} candidates, {metrics["flooded"]} flooded. '
                      f'All {n:,} prior result hashes are unchanged. See {report.name} and {SPEC.relative_to(ROOT)}/heldout/. '
                      f'Keep {test_event} frozen from this milestone onward.\n')
    print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    parser.add_argument('--verify-only', action='store_true', help='Read-only verification of an already published comparison')
    args = parser.parse_args()
    analyze(args.job, args.verify_only)
