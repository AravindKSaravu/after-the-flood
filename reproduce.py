"""Re-run the frozen-encoder (Track B) analysis from the saved features and compare it with results/.

What it does, in order:
  1. Checks that the feature files shipped under work/ have the SHA-256 hashes recorded in
     results/foundation_ext/protocol.json, which was written before any test score existed.
  2. Runs the project's own, unmodified foundation_analysis.main() on those features: it refits every
     classifier (PCA + logistic regression, SVM, MLP, fusion, ensembles), scores CLIP zero-shot prompts,
     reruns the bootstrap and the label-efficiency curve, and writes to a temporary folder.
  3. Runs transfer_analysis.main() the same way for Hurricane Idalia: refits the Germany classifiers
     and applies them, unchanged, to the Idalia features.
  4. Compares every number and every per-road score with the frozen files in results/.

Only the output folder is redirected (and Valencia is skipped in step 3, because its 81 MB of features
are not included); the analysis code, inputs and random seeds are the ones that produced the report.
Nothing under results/ is written. CPU only; takes a few minutes.

Usage:  python reproduce.py
Exit code 0 when the rerun matches the frozen results, 1 otherwise.
"""
import csv
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLOAT_TOL = 1e-6
FLOAT32_TOL = 1e-5  # only for the one column computed in float32 (see compare_csv)
problems = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(a, b, path, stats):
    """Deep comparison: exact for text, integers and structure; floats within FLOAT_TOL."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            problems.append(f'{path}: keys differ {sorted(set(a) ^ set(b))[:5]}')
        for k in set(a) & set(b):
            compare(a[k], b[k], f'{path}/{k}', stats)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            problems.append(f'{path}: length {len(a)} vs {len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f'{path}[{i}]', stats)
    elif isinstance(a, float) or isinstance(b, float):
        d = abs(float(a) - float(b)) if not (math.isnan(float(a)) and math.isnan(float(b))) else 0.0
        stats['floats'] += 1
        stats['max_diff'] = max(stats['max_diff'], d)
        if d > FLOAT_TOL:
            problems.append(f'{path}: {a} vs {b}')
    else:
        stats['exact'] += 1
        if a != b:
            problems.append(f'{path}: {a!r} vs {b!r}')


def compare_csv(new, old, label):
    # Columns are matched by name: transfer_analysis builds part of its column list from a Python set,
    # so the column order can change between runs while the values do not.
    with open(new, encoding='utf-8') as f:
        a = list(csv.DictReader(f))
    with open(old, encoding='utf-8') as f:
        b = list(csv.DictReader(f))
    if not a or set(a[0]) != set(b[0]) or len(a) != len(b):
        problems.append(f'{label}: columns or row count differ')
        return 0, 0.0
    # One column, the original pipeline's saved CNN head (work/post.joblib), is evaluated in float32
    # (about 7 significant digits), so it is compared at float32 precision; everything else at 1e-6.
    float32_cols = {c for c in a[0] if 'post.joblib' in c}
    worst, worst32, cells = 0.0, 0.0, 0
    for ra, rb in zip(a, b):
        if (ra['segment_id'], ra['label']) != (rb['segment_id'], rb['label']):
            problems.append(f'{label}: segment/label differ at {ra["segment_id"]}')
            break
        for col in ra:
            if col in ('segment_id', 'label'):
                continue
            d = abs(float(ra[col]) - float(rb[col])); cells += 1
            if col in float32_cols:
                worst32 = max(worst32, d)
            else:
                worst = max(worst, d)
    if worst > FLOAT_TOL:
        problems.append(f'{label}: per-road scores differ by up to {worst:.2e}')
    if worst32 > FLOAT32_TOL:
        problems.append(f'{label}: float32 CNN-head scores differ by up to {worst32:.2e}')
    if float32_cols:
        print(f'    float32 column {sorted(float32_cols)}: max difference {worst32:.1e} (tolerance {FLOAT32_TOL:.0e})')
    return cells, worst


def main():
    sys.path.insert(0, str(ROOT))
    import foundation_analysis as fa
    import transfer_analysis as ta

    # 1. Shipped features must be the ones registered before testing.
    protocol = json.loads((ROOT / 'results/foundation_ext/protocol.json').read_text(encoding='utf-8'))
    registered = {v['file']: v['sha256'] for v in protocol['encoders_available'].values()}
    registered['work/manifest.jsonl'] = protocol['manifest_sha256']
    missing = [f for f in registered if not (ROOT / f).exists()]
    if missing:
        sys.exit(f'Missing feature files: {missing}')
    bad = [f for f, h in registered.items() if sha(ROOT / f) != h]
    print(f'[1] feature files matching the hashes registered before testing: {len(registered) - len(bad)}/{len(registered)}')
    if bad:
        sys.exit(f'Feature files differ from the registered hashes: {bad}')

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # 2. Germany: full Track B analysis.
        print('[2] re-running foundation_analysis on the Germany features (refits all classifiers) ...', flush=True)
        fa.OUT = tmp / 'foundation_ext'
        fa.main()
        new = json.loads((fa.OUT / 'metrics.json').read_text(encoding='utf-8'))
        old = json.loads((ROOT / 'results/foundation_ext/metrics.json').read_text(encoding='utf-8'))
        stats = {'floats': 0, 'exact': 0, 'max_diff': 0.0}
        compare(new, old, 'foundation_ext/metrics.json', stats)
        compare(json.loads((fa.OUT / 'protocol.json').read_text(encoding='utf-8')), protocol,
                'foundation_ext/protocol.json', stats)
        cells, worst = compare_csv(fa.OUT / 'predictions.csv', ROOT / 'results/foundation_ext/predictions.csv',
                                   'foundation_ext/predictions.csv')
        print(f'    compared {stats["exact"] + stats["floats"]} values (max float difference {stats["max_diff"]:.1e}) '
              f'and {cells} per-road scores (max difference {worst:.1e})')
        germany = new

        # 3. Idalia: Germany-trained classifiers applied unchanged.
        print('[3] re-running transfer_analysis for Hurricane Idalia ...', flush=True)
        ta.OUT = tmp / 'transfer_ext'
        ta.EVENTS = {'idalia': 'results/independent_idalia/metrics.json'}
        ta.main()
        new_t = json.loads((ta.OUT / 'metrics.json').read_text(encoding='utf-8'))
        old_t = json.loads((ROOT / 'results/transfer_ext/metrics.json').read_text(encoding='utf-8'))
        stats = {'floats': 0, 'exact': 0, 'max_diff': 0.0}
        compare(new_t['checks']['idalia'], old_t['checks']['idalia'], 'transfer_ext/checks/idalia', stats)
        compare(new_t['events']['idalia'], old_t['events']['idalia'], 'transfer_ext/events/idalia', stats)
        cells, worst = compare_csv(ta.OUT / 'idalia_predictions.csv', ROOT / 'results/transfer_ext/idalia_predictions.csv',
                                   'transfer_ext/idalia_predictions.csv')
        print(f'    compared {stats["exact"] + stats["floats"]} values (max float difference {stats["max_diff"]:.1e}) '
              f'and {cells} per-road scores (max difference {worst:.1e})')
        idalia = new_t['events']['idalia']['variants']

    # 4. Headline numbers from the rerun.
    v = germany['variants']
    print('\nHeadline numbers from this rerun (flooded roads in the first 20, average precision):')
    for label, k in [('Germany  CNN (MobileNetV3) + logistic', 'probe__mobilenet_v3_small__pca64_logistic'),
                     ('Germany  RemoteCLIP ViT + logistic (validation-selected)', 'probe__remoteclip_vitb32__logistic_full'),
                     ('Germany  rank ensemble of 8 encoders', 'ensemble__all_probes'),
                     ('Germany  CLIP zero-shot, no labels', 'zeroshot__clip_vitb32__ext')]:
        print(f'  {label:58} {v[k]["test"]["found"]:>2}/20  AP {v[k]["test"]["average_precision"]:.3f}')
    for label, k in [('Idalia   CNN + classifier', 'original_mobilenet (frozen post.joblib)'),
                     ('Idalia   RemoteCLIP ViT + classifier', 'probe__remoteclip_vitb32__logistic_full'),
                     ('Idalia   CLIP zero-shot, no labels', 'zeroshot__clip_vitb32__ext')]:
        print(f'  {label:58} {idalia[k]["found"]:>2}/20  AP {idalia[k]["average_precision"]:.3f}')

    if problems:
        print(f'\nMISMATCH: {len(problems)} differences from the frozen results, first ones:')
        for p in problems[:15]:
            print('  ' + p)
        sys.exit(1)
    print('\nThe rerun reproduces the frozen results exactly (floats within 1e-6; the float32 CNN-head column within 1e-5).')


if __name__ == '__main__':
    main()
