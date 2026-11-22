"""Transfer of Germany-trained foundation-model probes to the frozen Idalia and Valencia events.

No retraining, no event-based choices: every head is fitted on the Germany training roads
with hyper-parameters chosen on Germany validation (exactly as in foundation_analysis.py),
then applied unchanged to each new event. Protocol is written before any event score.

Checks that must pass before reporting:
1. Germany refits reproduce results/foundation_ext/metrics.json for the reused variants.
2. MobileNet features recomputed here for each event + the frozen work/post.joblib head
   reproduce the frozen original-model results (Idalia 3/20 AP 0.138; Valencia 2/20 AP 0.040).
3. The refit Germany MobileNet head gives the same event scores as post.joblib.

Primary variants (declared in advance): the Germany-validation-selected final probe
(RemoteCLIP B/32 + logistic) and the selection-free rank ensemble of all 8 encoder probes.

Usage:  .venv/Scripts/python.exe transfer_analysis.py
"""
import csv, json, zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score

import foundation_analysis as fa
from benchmark import BUDGET, SEED
from dataset import load_rows, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/transfer_ext'
TR = ROOT / 'work/transfer'
EVENTS = {'idalia': 'results/independent_idalia/metrics.json', 'valencia': 'results/valencia/metrics.json'}
FINAL = ('remoteclip_vitb32', 'logistic_full')


def event_rows(event):
    if event == 'idalia':
        rows = [r for r in json.loads((ROOT / 'results/independent_idalia/manifest.json').read_text(encoding='utf-8')) if r['status'] == 'eligible']
        return rows, [r['segment_id'] for r in rows]  # one unit per source road
    rows = json.loads((ROOT / 'work/valencia/test.json').read_text(encoding='utf-8'))
    return rows, [r['source_road_id'] for r in rows]


def mobilenet_features(event, rows):
    """Original pipeline features: MobileNetV3-Small features().mean over space, averaged per road."""
    cache = TR / f'{event}__mobilenet_v3_small.npz'
    if cache.exists():
        with np.load(cache) as z:
            return z['after'].astype(np.float64)
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    from transfer_embed import decode_rgb
    torch.set_num_threads(4)
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features.eval()
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]; std = torch.tensor([.229, .224, .225])[None, :, None, None]
    archive = zipfile.ZipFile(ROOT / 'work/valencia/inputs.zip') if event == 'valencia' else None
    load = (lambda c: np.asarray(Image.open(ROOT / 'work/idalia/crops' / c['image']).convert('RGB'))) if event == 'idalia' \
        else (lambda c: decode_rgb(archive.read(c['archive_member'])))
    items = [(i, c) for i, r in enumerate(rows) for c in r['crops']]
    sums = np.zeros((len(rows), 576)); counts = np.zeros(len(rows))
    with torch.inference_mode():
        for off in range(0, len(items), 64):
            chunk = items[off:off + 64]
            x = torch.from_numpy(np.stack([load(c) for _, c in chunk])).permute(0, 3, 1, 2).float() / 255
            v = model((x - mean) / std).mean((2, 3)).numpy()
            ri = np.array([i for i, _ in chunk]); np.add.at(sums, ri, v); np.add.at(counts, ri, 1)
    feats = sums / counts[:, None]
    TR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, after=feats.astype(np.float32))  # float32 matches the original scoring path
    return feats.astype(np.float32).astype(np.float64)


def metrics(y, s, ids, units):
    order = sorted(range(len(y)), key=lambda i: (-s[i], ids[i]))
    found = int(sum(y[i] for i in order[:BUDGET]))
    distinct, seen = [], set()
    for i in order:
        if units[i] not in seen:
            distinct.append(i); seen.add(units[i])
        if len(distinct) == BUDGET:
            break
    return {'found': found, 'precision_at_20': found / BUDGET, 'recall_at_20': found / int(y.sum()),
            'average_precision': float(average_precision_score(y, s)),
            'distinct_road_found': int(sum(y[i] for i in distinct))}


def rank01(s):
    return np.argsort(np.argsort(s, kind='stable'), kind='stable') / max(len(s) - 1, 1)


def main():
    import joblib
    # Germany data and features (identical loading to foundation_analysis).
    g = [r for r in load_rows(ROOT / 'work/manifest.jsonl') if r['status'] == 'eligible']
    y = np.array([r['label'] for r in g]); split = np.array([r['split'] for r in g]); gids = [r['segment_id'] for r in g]
    tr, va, te = (split == s for s in ('train', 'validation', 'test'))
    feats = {}
    for name, f in fa.ENCODERS.items():
        with np.load(ROOT / f) as z:
            feats[name] = z['after'].astype(np.float64)
    directions = {}
    for name, f in fa.TEXT.items():
        with np.load(ROOT / f) as z:
            for ps in ('base', 'ext'):
                directions[f'{name}__{ps}'] = (z[f'text_{ps}_flooded'] - z[f'text_{ps}_dry']).astype(np.float64)

    done = json.loads((TR / 'DONE.json').read_text())
    protocol = {'question': 'Germany-trained foundation probes applied unchanged to frozen Idalia and Valencia',
                'events': EVENTS, 'encoders': list(fa.ENCODERS), 'embedding_job': done.get('device'),
                'embedding_models_ok': {k: v['ok'] for k, v in done['models'].items()},
                'primary': [f'probe__{FINAL[0]}__{FINAL[1]} (Germany-validation-selected final)',
                            'ensemble__all_probes (rank mean of 8 Germany pca64_logistic probes, within event)'],
                'secondary': ['every encoder pca64_logistic probe', 'zero-shot base/ext prompts per text model'],
                'metrics': 'found@20, AP, recall@20, distinct source roads in first 20; bootstrap vs original (2000, seed 2026)',
                'no_event_based_selection': True}
    OUT.mkdir(parents=True, exist_ok=True)
    pfile = OUT / 'protocol.json'
    if pfile.exists():
        assert json.loads(pfile.read_text()) == json.loads(json.dumps(protocol)), 'protocol changed'
    else:
        write_json(pfile, protocol)
    assert not (OUT / 'metrics.json').exists(), 'metrics frozen; not overwriting'

    # Germany heads, refit exactly; check reproduction of the frozen Germany results.
    gref = json.loads((ROOT / 'results/foundation_ext/metrics.json').read_text())['variants']
    heads = {}
    for enc in feats:
        for h in {'pca64_logistic', FINAL[1] if enc == FINAL[0] else 'pca64_logistic'}:
            f, _ = fa.head(h, feats[enc], y, tr, va)
            key = f'probe__{enc}__{h}'
            got = fa.metrics(y[te], f(feats[enc])[te], [gids[i] for i in np.where(te)[0]])
            assert got['found'] == gref[key]['test']['found'] and abs(got['average_precision'] - gref[key]['test']['average_precision']) < 1e-9, key
            heads[key] = (enc, f)

    results, preds, checks = {}, {}, {}
    for event, ref_path in EVENTS.items():
        rows, units = event_rows(event)
        ey = np.array([r['label'] for r in rows]); eids = [r['segment_id'] for r in rows]
        ref = json.loads((ROOT / ref_path).read_text(encoding='utf-8'))['models']['original_post_logistic']
        ef = {'mobilenet_v3_small': mobilenet_features(event, rows)}
        for enc in feats:
            if enc != 'mobilenet_v3_small':
                with np.load(TR / f'{event}__{enc}.npz') as z:
                    assert list(z['segment_id']) == eids
                    ef[enc] = z['after'].astype(np.float64)
        saved = joblib.load(ROOT / 'work/post.joblib')
        original = saved['head'].decision_function(saved['reducer'].transform(ef['mobilenet_v3_small'].astype(np.float32)))
        om = metrics(ey, original, eids, units)
        assert om['found'] == ref['found'] and abs(om['average_precision'] - ref['average_precision']) < 1e-6, (event, om, ref)
        refit = heads['probe__mobilenet_v3_small__pca64_logistic'][1](ef['mobilenet_v3_small'])
        # The frozen head was fitted on float32 features; the refit uses float64, so raw scores differ by
        # rounding (~1e-4). What must match is the ranking outcome on the event.
        rm = metrics(ey, refit, eids, units)
        checks[event] = {'original_reproduced': om, 'refit_vs_joblib_max_abs_diff': float(np.max(np.abs(refit - original))),
                         'refit_vs_joblib_pearson': float(np.corrcoef(refit, original)[0, 1]), 'refit_metrics': rm}
        assert rm['found'] == om['found'] and abs(rm['average_precision'] - om['average_precision']) < 1e-4 \
            and checks[event]['refit_vs_joblib_pearson'] > 0.99999, checks[event]

        scores = {'original_mobilenet (frozen post.joblib)': original}
        for key, (enc, f) in heads.items():
            scores[key] = f(ef[enc])
        scores['ensemble__all_probes'] = np.mean([rank01(scores[f'probe__{e}__pca64_logistic']) for e in feats], 0)
        for key, d in directions.items():
            scores[f'zeroshot__{key}'] = ef[key.split('__')[0]] @ d
        rng = np.random.default_rng(SEED)
        boots = [b for b in (rng.integers(0, len(ey), len(ey)) for _ in range(2000)) if ey[b].sum() > 0]
        res = {}
        for k, s in scores.items():
            r = metrics(ey, s, eids, units)
            if k != 'original_mobilenet (frozen post.joblib)':
                d = np.array([average_precision_score(ey[b], s[b]) - average_precision_score(ey[b], original[b]) for b in boots])
                r['ap_diff_vs_original'] = r['average_precision'] - om['average_precision']
                r['ap_diff_ci95'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            res[k] = r
        results[event] = {'roads': len(ey), 'flooded': int(ey.sum()), 'prevalence': float(ey.mean()),
                          'random_expected_found': float(ey.mean() * BUDGET), 'variants': res}
        preds[event] = (eids, ey, scores)

    write_json(OUT / 'metrics.json', {'checks': checks, 'germany_reproduction_passed': True, 'events': results})
    for event, (eids, ey, scores) in preds.items():
        with (OUT / f'{event}_predictions.csv').open('w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh); keys = list(scores); w.writerow(['segment_id', 'label'] + keys)
            for j in range(len(ey)):
                w.writerow([eids[j], int(ey[j])] + [float(scores[k][j]) for k in keys])
    figure(results)
    for event, r in results.items():
        print(f'\n{event}: {r["roads"]} roads, {r["flooded"]} flooded, random {r["random_expected_found"]:.1f}/20')
        for k, v in sorted(r['variants'].items(), key=lambda kv: -kv[1]['average_precision']):
            ci = v.get('ap_diff_ci95'); cis = f" dAP {v['ap_diff_vs_original']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else ''
            print(f"  {k:52} {v['found']:>2}/20 distinct {v['distinct_road_found']:>2} AP {v['average_precision']:.3f}{cis}")


def figure(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    show = [('original_mobilenet (frozen post.joblib)', 'Original CNN (MobileNetV3)', '#8d99ae'),
            (f'probe__{FINAL[0]}__{FINAL[1]}', 'RemoteCLIP B/32 probe (val-selected)', '#2a6f97'),
            ('ensemble__all_probes', '8-encoder ensemble', '#014f86'),
            ('zeroshot__clip_vitb32__ext', 'CLIP B/32 zero-shot (no labels;\nchosen on Germany validation)', '#a9d6e5')]
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4))
    for ax, (event, r) in zip(np.atleast_1d(axes), results.items()):
        vals = [r['variants'][k]['average_precision'] for k, _, _ in show]
        hits = [r['variants'][k]['found'] for k, _, _ in show]
        bars = ax.bar(range(len(show)), vals, color=[c for _, _, c in show])
        for b, h in zip(bars, hits):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{h}/20', ha='center', va='bottom', fontsize=8)
        ax.axhline(r['prevalence'], color='grey', ls='--', lw=1)
        ax.text(len(show) - 0.5, r['prevalence'], 'random', color='grey', fontsize=7, ha='right', va='bottom')
        ax.set_xticks(range(len(show)), [lbl for _, lbl, _ in show], rotation=25, ha='right', fontsize=7)
        ax.set_title(f"{event.capitalize()}: {r['roads']} roads, {r['flooded']} flooded"); ax.set_ylabel('Average precision')
    fig.suptitle('Germany-trained models applied unchanged to new disasters (labels above bars: flooded in first 20)', fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'transfer_comparison.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    import sys
    if '--redraw' in sys.argv:  # figure only, from the frozen metrics.json
        figure(json.loads((OUT / 'metrics.json').read_text())['events'])
    else:
        main()
