"""Check every headline number in the final report against the saved results in results/.

Read-only: it writes nothing and needs no raw imagery, model weights or GPU.

Two kinds of check:
  recomputed - hits@20 and average precision recomputed here from saved per-road scores (CSV).
  recorded   - value read from the metrics JSON written when the experiment ran
               (used where per-road scores were not saved, e.g. pixel-level segmentation counts).

Ranking rule used everywhere in the project: sort by score descending, ties broken by segment_id.

Usage:  python verify_results.py
Exit code 0 when every check matches the report, 1 otherwise.
"""
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import average_precision_score

R = Path(__file__).resolve().parent / 'results'
BUDGET = 20
rows_out, failures = [], 0


def load_scores(path, column):
    with open(path, encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r[column] not in ('', None)]
    y = [int(float(r['label'])) for r in rows]
    s = [float(r[column]) for r in rows]
    ids = [r['segment_id'] for r in rows]
    return y, s, ids


def hits_ap(path, column):
    y, s, ids = load_scores(path, column)
    order = sorted(range(len(y)), key=lambda i: (-s[i], ids[i]))
    return sum(y[i] for i in order[:BUDGET]), float(average_precision_score(y, s))


def check(section, claim, got, expected, kind, tol=0.0):
    global failures
    if isinstance(expected, (list, tuple)):
        ok = len(got) == len(expected) and all(abs(g - e) <= tol for g, e in zip(got, expected))
    else:
        ok = abs(got - expected) <= tol
    failures += not ok
    fmt = lambda v: '/'.join(fmt(x) for x in v) if isinstance(v, (list, tuple)) else (f'{v:.3f}'.rstrip('0').rstrip('.') if isinstance(v, float) else str(v))
    rows_out.append((section, claim, fmt(got), fmt(expected), kind, 'OK' if ok else 'MISMATCH'))


def mean(v):
    return sum(v) / len(v)


def load(path):
    return json.loads((R / path).read_text(encoding='utf-8'))


# ---------------- Germany held-out test region (Table 6, Figure 4) ----------------
S = 'Germany test'
y, _, _ = load_scores(R / 'predictions.csv', 'post_score')
check(S, 'test roads / flooded', [len(y), sum(y)], [233, 84], 'recomputed')
check(S, 'random checking, expected hits', 20 * 84 / 233, 7.2, 'recomputed', 0.05)
for claim, path, col, hits, ap in [
        ('pixel-change rule', 'predictions.csv', 'change_score', 4, 0.377),
        ('MobileNetV3 CNN + logistic', 'predictions.csv', 'post_score', 15, 0.674),
        ('RemoteCLIP B/32 + logistic (chosen on validation)', 'foundation_ext/predictions.csv',
         'probe__remoteclip_vitb32__logistic_full', 17, 0.759),
        ('rank ensemble of 8 encoders', 'foundation_ext/predictions.csv', 'ensemble__all_probes', 17, 0.786)]:
    h, a = hits_ap(R / path, col)
    check(S, f'{claim}: hits, AP', [h, a], [hits, ap], 'recomputed', 0.0005)

F = load('foundation_ext/metrics.json')
V = F['variants']
check(S, 'final variant selected on validation is RemoteCLIP B/32',
      int(F['final_variant_selected_on_validation'] == 'probe__remoteclip_vitb32__logistic_full'), 1, 'recorded')
zs = V['zeroshot__clip_vitb32__ext']['test']
check(S, 'CLIP B/32 zero-shot, no labels: hits, AP', [zs['found'], zs['average_precision']], [11, 0.41], 'recorded', 0.005)
for key, lo, hi in [('probe__remoteclip_vitb32__logistic_full', -0.005, 0.175), ('ensemble__all_probes', 0.040, 0.175)]:
    ci = F['bootstrap_vs_mobilenet'][key]['ap_diff_ci95']
    check(S, f'AP gain over CNN, 95% CI ({key.split("__")[1]})', ci, [lo, hi], 'recorded', 0.0005)
table6 = {  # encoder: (hits, AP, zero-shot hits or None, before+after hits, before+after AP)
    'mobilenet_v3_small': (15, 0.674, None, 10, 0.476), 'clip_vitb32_quickgelu': (18, 0.790, 12, 12, 0.564),
    'clip_vitl14': (19, 0.801, 16, 14, 0.603), 'siglip_vitb16': (16, 0.711, 11, 15, 0.635),
    'remoteclip_vitb32': (18, 0.718, 6, 14, 0.598), 'remoteclip_vitl14': (16, 0.727, 7, 17, 0.701),
    'dinov2_vitb14': (19, 0.743, None, 14, 0.618)}
for enc, (h, a, z, ph, pa) in table6.items():
    t = V[f'probe__{enc}__pca64_logistic']['test']
    got, exp = [t['found'], t['average_precision']], [h, a]
    if z is not None:
        got.append(V[f'zeroshot__{enc}__ext']['test']['found']); exp.append(z)
    p = V[f'paired__{enc}']['test']
    got += [p['found'], p['average_precision']]; exp += [ph, pa]
    check('Table 6', enc, got, exp, 'recorded', 0.0005)

# ---------------- Germany validation, trained CNNs (Track A, Table 4) ----------------
S = 'Germany validation'
DE = R / 'data_experiments'
tuned = [hits_ap(DE / r / 'validation_predictions.csv', 'score')[0]
         for r in ('1356620-post', '1356789-tuned-2027', '1356789-tuned-2028')]
frozen = [hits_ap(DE / f'1356789-frozen-{s}' / 'validation_predictions.csv', 'score')[0] for s in (2026, 2027, 2028)]
FN = R / 'floodnet_repeats'
floodnet = [hits_ap(FN / r / 'validation_predictions.csv', 'score')
            for r in ('1356821-floodnet', '1357051-floodnet-2027', '1357051-floodnet-2028')]
y, _, _ = load_scores(DE / '1356620-post' / 'validation_predictions.csv', 'score')
check(S, 'validation roads / flooded', [len(y), sum(y)], [207, 43], 'recomputed')
check(S, 'fine-tuned CNN, mean hits over 3 seeds', mean(tuned), 14.67, 'recomputed', 0.005)
check(S, 'frozen-encoder control, mean hits over 3 seeds', mean(frozen), 14.67, 'recomputed', 0.005)
check(S, 'FloodNet pre-training, mean hits', mean([h for h, _ in floodnet]), 16.33, 'recomputed', 0.005)
check(S, 'FloodNet pre-training, mean AP', mean([a for _, a in floodnet]), 0.635, 'recomputed', 0.0005)

# ---------------- Hurricane Idalia (Germany-trained, no retraining) ----------------
S = 'Idalia'
T = R / 'transfer_ext'
y, _, _ = load_scores(T / 'idalia_predictions.csv', 'probe__remoteclip_vitb32__logistic_full')
check(S, 'roads / flooded', [len(y), sum(y)], [321, 37], 'recomputed')
check(S, 'random checking, expected hits', 20 * 37 / 321, 2.3, 'recomputed', 0.05)
check(S, 'CNN + classifier hits', hits_ap(T / 'idalia_predictions.csv', 'original_mobilenet (frozen post.joblib)')[0], 3, 'recomputed')
check(S, 'ViT (RemoteCLIP) + classifier hits', hits_ap(T / 'idalia_predictions.csv', 'probe__remoteclip_vitb32__logistic_full')[0], 11, 'recomputed')
check(S, 'CLIP zero-shot hits (variant chosen on Germany validation)', hits_ap(T / 'idalia_predictions.csv', 'zeroshot__clip_vitb32__ext')[0], 15, 'recomputed')
with open(T / 'idalia_predictions.csv', encoding='utf-8') as f:
    zcols = [c for c in next(csv.reader(f)) if c.startswith('zeroshot__')]
zh = [hits_ap(T / 'idalia_predictions.csv', c)[0] for c in zcols]
check(S, f'all {len(zcols)} zero-shot variants: min, max hits', [min(zh), max(zh)], [12, 20], 'recomputed')
I = R / 'independent_idalia'
check(S, 'fine-tuned Germany CNN, 3 seeds', [hits_ap(I / f'Germany_only_{s}_predictions.csv', 'score')[0] for s in (2026, 2027, 2028)], [1, 0, 1], 'recomputed')
check(S, 'FloodNet-pre-trained CNN, 3 seeds', [hits_ap(I / f'FloodNet_{s}_predictions.csv', 'score')[0] for s in (2026, 2027, 2028)], [0, 3, 2], 'recomputed')

# ---------------- Hurricane Michael (road-focused network vs matched control) ----------------
M = load('multievent/heldout/metrics.json')['models']
check('Michael', 'road-focused network, 3 seeds', [M[f'road_{s}']['found'] for s in (2026, 2027, 2028)], [3, 3, 2], 'recorded')
check('Michael', 'global (all-ones mask) control, 3 seeds', [M[f'global_{s}']['found'] for s in (2026, 2027, 2028)], [1, 0, 1], 'recorded')

# ---------------- Valencia ----------------
S = 'Valencia'
y, _, _ = load_scores(T / 'valencia_predictions.csv', 'probe__remoteclip_vitb32__logistic_full')
check(S, 'locations / flooded', [len(y), sum(y)], [3966, 61], 'recomputed')
with open(T / 'valencia_predictions.csv', encoding='utf-8') as f:
    vcols = next(csv.reader(f))[2:]
vh = [hits_ap(T / 'valencia_predictions.csv', c)[0] for c in vcols]
check(S, f'Germany-only frozen-encoder models ({len(vcols)}): min, max hits', [min(vh), max(vh)], [0, 7], 'recomputed')
check(S, 'CNN / ViT + classifier / zero-shot hits',
      [hits_ap(T / 'valencia_predictions.csv', c)[0] for c in
       ('original_mobilenet (frozen post.joblib)', 'probe__remoteclip_vitb32__logistic_full', 'zeroshot__clip_vitb32__ext')],
      [2, 1, 0], 'recomputed')
VM = load('valencia/metrics.json')['models']
for fam, hits, distinct in [('expanded_road', [18, 18, 19], 0.683), ('expanded_global', [17, 18, 16], 0.550),
                            ('FloodNet', [10, 10, 9], 0.267)]:
    m = [VM[f'{fam}_{s}'] for s in (2026, 2027, 2028)]
    check(S, f'{fam}: hits, 3 seeds', [x['found'] for x in m], hits, 'recorded')
    check(S, f'{fam}: distinct-road precision@20, mean', mean([x['distinct_way_precision_at_20'] for x in m]), distinct, 'recorded', 0.0005)

# ---------------- Brazil (Rio Grande do Sul) ----------------
B = load('distinct_roads/heldout/metrics.json')
bh = [v['found_distinct'] for v in B['models'].values()]
check('Brazil', 'all models: min, max distinct roads found', [min(bh), max(bh)], [0, 2], 'recorded')
check('Brazil', 'random queue, expected hits', B['random_distinct_queue']['mean_found'], 2.16, 'recorded', 0.005)

# ---------------- Hurricane Francine road-pixel segmentation ----------------
FR = load('matched_roads/heldout/metrics.json')['models']
for fam, exp in [('frozen', [0.245, 0.107, 0.078]), ('tuned', [0.308, 0.093, 0.075])]:
    m = [FR[f'{fam}_{s}'] for s in (2026, 2027, 2028)]
    p = mean([x['tp'] / (x['tp'] + x['fp']) for x in m])
    r = mean([x['tp'] / (x['tp'] + x['fn']) for x in m])
    iou = mean([x['tp'] / (x['tp'] + x['fp'] + x['fn']) for x in m])
    check('Francine', f'{fam} decoder: precision, recall, IoU (mean of 3 seeds)', [p, r, iou], exp, 'recomputed from pixel counts', 0.0005)

# ---------------- report ----------------
w = [max(len(str(r[i])) for r in rows_out) for i in range(6)]
head = ('Section', 'Claim in report', 'Got', 'Report', 'Check', 'Result')
w = [max(a, len(b)) for a, b in zip(w, head)]
for r in [head, tuple('-' * n for n in w)] + rows_out:
    print('  '.join(str(c).ljust(n) for c, n in zip(r, w)))
print(f'\n{len(rows_out) - failures} of {len(rows_out)} checks match the report.')
sys.exit(1 if failures else 0)
