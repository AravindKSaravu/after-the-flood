"""Go/no-go evidence for the prepared AI-v3 exploratory GPU study.

Read-only with respect to labels, protocols and frozen results. It verifies the
AI-v3 lock, recounts the validation targets from their PNG bytes, describes the
supervision structure and evaluates label-free reference predictors under the
registered selection metric (per-event flooded IoU at 0.5, macro over events).
No model is trained, no checkpoint is loaded and no test data are touched.

Usage:  .venv/Scripts/python.exe robust_go_no_go.py
Writes: results/robust_roads/go_no_go/evidence.json (refuses to change an
        existing file with different content).
"""
import hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / 'results/robust_roads'
OUT = SPEC / 'go_no_go/evidence.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(name):
    return [json.loads(x) for x in (ROOT / name).read_text().splitlines() if x.strip()]


def iou(tp, fp, fn):
    return tp / (tp + fp + fn) if tp + fp + fn else 0.0


def macro(per_event):
    return float(np.mean([iou(*v) for v in per_event.values()]))


def main():
    lock = json.loads((SPEC / 'ai_v3/labels_lock.json').read_text())
    for name, digest in lock['files'].items():
        assert sha(ROOT / name) == digest, f'AI-v3 lock mismatch: {name}'
    protocol = json.loads((SPEC / 'gpu_v2/protocol.json').read_text())
    assert protocol['label_lock_sha256'] == sha(SPEC / 'ai_v3/labels_lock.json')
    assert protocol['test_inference_enabled'] is False

    decisions = json.loads((SPEC / 'ai_v3/decisions.json').read_text())
    regions = defaultdict(Counter)
    for d in decisions:
        for p in d['polygons']:
            if p.get('label') in ('flooded', 'clear') and (d['positive_pixels'] or d['clear_pixels']):
                regions[d['role']][p['label']] += 1

    structure = {}
    for role, name in [('train', 'work/robust_roads/ai_v3/train.jsonl'),
                       ('validation', 'work/robust_roads/ai_v3/validation.jsonl')]:
        rs = rows(name)
        kinds = Counter('both' if r['positive_pixels'] and r['clear_pixels'] else
                        'flooded_only' if r['positive_pixels'] else 'clear_only' for r in rs)
        events = defaultdict(lambda: Counter())
        for r in rs:
            events[r['event']]['images'] += 1
            events[r['event']]['flooded_pixels'] += r['positive_pixels']
            events[r['event']]['clear_pixels'] += r['clear_pixels']
        pos = sum(r['positive_pixels'] for r in rs)
        structure[role] = {
            'images': len(rs), 'image_class_mix': dict(kinds),
            'labelled_regions': dict(regions[role]),
            'events': {k: dict(v) for k, v in events.items()},
            'largest_event_share_of_flooded_pixels': round(max(v['flooded_pixels'] for v in events.values()) / pos, 4),
        }

    # Recount validation targets from bytes (0 clear, 1 flooded, 255 unknown).
    val = rows('work/robust_roads/ai_v3/validation.jsonl')
    per_image = {}
    for r in val:
        assert sha(ROOT / r['target']) == r['target_sha256']
        t = np.asarray(Image.open(ROOT / r['target']))
        f, c = int((t == 1).sum()), int((t == 0).sum())
        assert (f, c) == (r['positive_pixels'], r['clear_pixels']), r['id']
        assert set(np.unique(t).tolist()) <= {0, 1, 255}
        per_image[r['id']] = {'event': r['event'], 'flooded': f, 'clear': c}

    def score(rule):
        ev = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
        for i, v in per_image.items():
            frac = rule(i, v)  # fraction of the image's known pixels predicted flooded
            ev[v['event']][0] += frac * v['flooded']
            ev[v['event']][1] += frac * v['clear']
            ev[v['event']][2] += (1 - frac) * v['flooded']
        return round(macro(ev), 4)

    flooded_imgs = sorted(i for i, v in per_image.items() if v['flooded'])
    references = {
        'predict_all_clear': score(lambda i, v: 0.0),
        'predict_all_flooded': score(lambda i, v: 1.0),
        'image_level_oracle_whole_image_one_label': score(lambda i, v: 1.0 if v['flooded'] else 0.0),
        **{f'image_oracle_but_miss_{i}': score(lambda j, v, i=i: 1.0 if v['flooded'] and j != i else 0.0)
           for i in flooded_imgs},
    }

    evidence = {
        'purpose': 'Go/no-go evidence for gpu_v2 exploratory study; no training, no test data',
        'label_lock_sha256': protocol['label_lock_sha256'],
        'protocol_selection': protocol['selection'],
        'protocol_threshold_rule': protocol['threshold'],
        'structure': structure,
        'validation_per_image_recount': per_image,
        'validation_known_pixels': sum(v['flooded'] + v['clear'] for v in per_image.values()),
        'label_free_reference_macro_iou': references,
        'findings': [
            'Every validation image contains a single class, so per-image (scene-level) decisions can reach macro IoU 1.0 without any road-level discrimination.',
            'Each validation event contains exactly one flooded region; missing that one region moves macro IoU by 0.5.',
            'Label-free all-flooded prediction scores macro IoU about 0.50, so a mid-range model score is not interpretable without these references.',
            'The registered per-event recall>=0.40 threshold condition is decided by one region per event.',
        ],
    }
    text = json.dumps(evidence, indent=2) + '\n'
    if OUT.exists():
        assert OUT.read_text() == text, 'Evidence file exists with different content; not overwriting'
        print('Evidence unchanged:', OUT.relative_to(ROOT))
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text)
        print('Wrote', OUT.relative_to(ROOT))
    print(json.dumps({'structure': structure, 'references': references}, indent=1))


if __name__ == '__main__':
    main()
