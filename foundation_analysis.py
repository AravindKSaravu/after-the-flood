"""Extended foundation-model comparison on the frozen Germany road split (local, CPU).

Answers "why didn't you try X?" with measured results: more encoders (RemoteCLIP, CLIP
L/14, QuickGELU-correct CLIP B/32, DINOv2), prompt sets, classifier heads, feature
fusion, rank ensembles and a label-efficiency curve.

Integrity rules
- Inputs: the frozen manifest (hash-checked), label-free embeddings from
  foundation_embed.py (iLab job), the VLM job 1367532 embeddings and the original
  MobileNetV3 embeddings (work/embeddings.npz).
- protocol.json (variant list, encoder files + hashes, selection rule) is written before
  any test score is computed; metrics.json is never overwritten.
- Two reproduction checks must pass first: the original MobileNet head must reproduce
  15/20 and AP 0.674 on test, and CLIP B/32 base-prompt zero-shot must reproduce job
  1367532 (10/20).
- Every hyper-parameter and the final variant are chosen on validation AP only; every
  variant's test result is reported. Bootstrap CIs compare against the original model.

Usage:  .venv/Scripts/python.exe foundation_analysis.py
"""
import csv, hashlib, json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark import BUDGET, SEED, fit_head
from dataset import load_rows, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/foundation_ext'
ENCODERS = {  # name -> embedding file (image features); registered before scoring
    'mobilenet_v3_small': 'work/embeddings.npz',
    'clip_vitb32': 'work/vlm_probe/ilab/clip_vitb32.npz',
    'siglip_vitb16': 'work/vlm_probe/ilab/siglip_vitb16.npz',
    'clip_vitb32_quickgelu': 'work/foundation/clip_vitb32_quickgelu.npz',
    'clip_vitl14': 'work/foundation/clip_vitl14.npz',
    'remoteclip_vitb32': 'work/foundation/remoteclip_vitb32.npz',
    'remoteclip_vitl14': 'work/foundation/remoteclip_vitl14.npz',
    'dinov2_vitb14': 'work/foundation/dinov2_vitb14.npz',
}
TEXT = {  # name -> file holding text embeddings for the base / extended prompt sets
    'clip_vitb32': 'work/foundation/clip_vitb32.npz',
    'siglip_vitb16': 'work/foundation/siglip_vitb16.npz',
    'clip_vitb32_quickgelu': 'work/foundation/clip_vitb32_quickgelu.npz',
    'clip_vitl14': 'work/foundation/clip_vitl14.npz',
    'remoteclip_vitb32': 'work/foundation/remoteclip_vitb32.npz',
    'remoteclip_vitl14': 'work/foundation/remoteclip_vitl14.npz',
}
HEADS = ['pca64_logistic', 'logistic_full', 'pca64_logistic_balanced', 'pca64_mlp', 'pca64_svm_rbf']
LABEL_SIZES = [8, 16, 32, 64, 128, 256, 385]
LABEL_REPS = 20
SELECTION = ('Final variant = highest validation AP over every variant (zero-shot, encoder x head probes, '
             'fusion, rank ensembles). Head hyper-parameters chosen on validation AP. Test scored once and '
             'reported for every variant. Label-efficiency curve is descriptive (fixed head, no tuning).')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(y, s, ids):
    order = sorted(range(len(y)), key=lambda i: (-s[i], ids[i]))
    found = int(sum(y[i] for i in order[:BUDGET]))
    return {'found': found, 'precision_at_20': found / BUDGET, 'recall_at_20': found / int(y.sum()),
            'average_precision': float(average_precision_score(y, s))}


def grid_fit(make, grid, X, y, tr, va):
    """Fit make(param) on train, choose param by validation AP, return scoring function."""
    best = None
    for g in grid:
        model = make(g).fit(X[tr], y[tr])
        score = model.decision_function(X[va]) if hasattr(model, 'decision_function') else model.predict_proba(X[va])[:, 1]
        ap = average_precision_score(y[va], score)
        if best is None or ap > best[0]:
            best = (ap, g, model)
    ap, g, model = best
    f = (lambda Z: model.decision_function(Z)) if hasattr(model, 'decision_function') else (lambda Z: model.predict_proba(Z)[:, 1])
    return f, {'param': g, 'validation_ap': float(ap)}


def head(name, X, y, tr, va):
    pca = lambda: PCA(n_components=64, svd_solver='randomized', random_state=SEED)
    if name == 'pca64_logistic':
        allm = np.ones(len(y), bool)  # fit_head returns scores for a mask; the model itself is reused below
        _, d, reducer, model = fit_head(X, y, tr, va, allm)
        return (lambda Z: model.decision_function(reducer.transform(Z))), {'param': d['C'], 'validation_ap': d['validation_ap']}
    if name == 'logistic_full':
        return grid_fit(lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=SEED)),
                        [0.001, 0.01, 0.1, 1.0], X, y, tr, va)
    if name == 'pca64_logistic_balanced':
        return grid_fit(lambda C: make_pipeline(pca(), StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=5000, random_state=SEED)),
                        [0.01, 0.1, 1.0, 10.0], X, y, tr, va)
    if name == 'pca64_mlp':
        return grid_fit(lambda a: make_pipeline(pca(), StandardScaler(), MLPClassifier((64,), alpha=a, max_iter=3000, random_state=SEED)),
                        [1e-3, 1e-2, 1e-1, 1.0], X, y, tr, va)
    if name == 'pca64_svm_rbf':
        return grid_fit(lambda C: make_pipeline(pca(), StandardScaler(), SVC(C=C, gamma='scale')),
                        [0.1, 1.0, 10.0], X, y, tr, va)
    raise KeyError(name)


def rank01(s, masks):
    """Percentile rank of scores computed separately within each split (no cross-split leakage)."""
    r = np.zeros(len(s))
    for m in masks:
        idx = np.where(m)[0]
        r[idx] = np.argsort(np.argsort(s[idx], kind='stable'), kind='stable') / max(len(idx) - 1, 1)
    return r


def fused(feats, names, tr):
    blocks = []
    for n in names:
        sc = StandardScaler().fit(feats[n][tr])
        blocks.append(sc.transform(feats[n]) / np.sqrt(feats[n].shape[1]))
    return np.hstack(blocks)


def main(dry_run_dir=None):
    """dry_run_dir: software test only -- labels are shuffled within each split, reproduction
    checks are skipped and everything is written to dry_run_dir instead of results/."""
    global OUT
    if dry_run_dir:
        OUT = Path(dry_run_dir)
    assert sha(ROOT / 'work/manifest.jsonl') == sha(ROOT / 'results/manifest.jsonl')
    rows = [r for r in load_rows(ROOT / 'work/manifest.jsonl') if r['status'] == 'eligible']
    y = np.array([r['label'] for r in rows]); split = np.array([r['split'] for r in rows])
    if dry_run_dir:
        rng0 = np.random.default_rng(0)
        for s in ('train', 'validation', 'test'):
            m = np.where(split == s)[0]; y[m] = rng0.permutation(y[m])
    ids = np.array([r['segment_id'] for r in rows])
    tr, va, te = (split == s for s in ('train', 'validation', 'test'))
    assert (tr.sum(), va.sum(), te.sum()) == (385, 207, 233)

    feats, before, files, unavailable = {}, {}, {}, {}
    for name, f in ENCODERS.items():
        p = ROOT / f
        if not p.exists():
            unavailable[name] = 'embedding file missing'; continue
        with np.load(p) as z:
            feats[name] = z['after'].astype(np.float64); before[name] = z['before'].astype(np.float64)
        files[name] = {'file': f, 'sha256': sha(p)}
    directions = {}
    for name, f in TEXT.items():
        p = ROOT / f
        if not p.exists() or name not in feats:
            unavailable[f'{name}_text'] = 'text or image embeddings missing'; continue
        with np.load(p) as z:
            for ps in ('base', 'ext'):
                directions[f'{name}__{ps}'] = (z[f'text_{ps}_flooded'] - z[f'text_{ps}_dry']).astype(np.float64)
        files[f'{name}_text'] = {'file': f, 'sha256': sha(p)}

    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {'question': 'Extended foundation-model comparison, frozen Germany split',
                'manifest_sha256': sha(ROOT / 'work/manifest.jsonl'), 'encoders_available': files,
                'unavailable': unavailable, 'heads': HEADS,
                'fusion': {'fusion_cnn_clip_siglip': ['mobilenet_v3_small', 'clip_vitb32', 'siglip_vitb16'],
                           'fusion_all': 'every available image encoder'},
                'ensembles': ['rank mean of the 3 pca64_logistic probes with highest validation AP',
                              'rank mean of all pca64_logistic probes',
                              'rank mean of best probe and best zero-shot (validation AP)'],
                'paired_variant': 'pca64_logistic on [before, after, after-before] for every encoder',
                'label_curve': {'sizes': LABEL_SIZES, 'reps': LABEL_REPS,
                                'head': 'StandardScaler + LogisticRegression(C=0.1), stratified subsample, no tuning'},
                'selection': SELECTION, 'budget': BUDGET, 'seed': SEED}
    pfile = OUT / 'protocol.json'
    if pfile.exists():
        assert json.loads(pfile.read_text()) == json.loads(json.dumps(protocol)), 'protocol changed; new namespace needed'
    else:
        write_json(pfile, protocol)
    assert not (OUT / 'metrics.json').exists(), 'metrics frozen; not overwriting'

    scores, info = {}, {}
    for key, d in directions.items():
        enc = key.split('__')[0]
        scores[f'zeroshot__{key}'] = feats[enc] @ d; info[f'zeroshot__{key}'] = {'family': 'zero-shot', 'encoder': enc}
    for enc in feats:
        for h in HEADS:
            f, d = head(h, feats[enc], y, tr, va)
            scores[f'probe__{enc}__{h}'] = f(feats[enc]); info[f'probe__{enc}__{h}'] = {'family': 'probe', 'encoder': enc, 'head': h, **d}
        Xp = np.hstack([before[enc], feats[enc], feats[enc] - before[enc]])
        f, d = head('pca64_logistic', Xp, y, tr, va)
        scores[f'paired__{enc}'] = f(Xp); info[f'paired__{enc}'] = {'family': 'paired', 'encoder': enc, **d}
    fusion_sets = {'fusion_cnn_clip_siglip': [n for n in ('mobilenet_v3_small', 'clip_vitb32', 'siglip_vitb16') if n in feats],
                   'fusion_all': list(feats)}
    for fname, names in fusion_sets.items():
        X = fused(feats, names, tr)
        for h in ('pca64_logistic', 'logistic_full'):
            f, d = head(h, X, y, tr, va)
            scores[f'{fname}__{h}'] = f(X); info[f'{fname}__{h}'] = {'family': 'fusion', 'encoders': names, 'head': h, **d}

    def val_ap(k):
        return average_precision_score(y[va], scores[k][va])
    masks = (tr, va, te)
    base_probes = [k for k in scores if k.startswith('probe__') and k.endswith('__pca64_logistic')]
    top3 = sorted(base_probes, key=val_ap, reverse=True)[:3]
    scores['ensemble__top3_probes'] = np.mean([rank01(scores[k], masks) for k in top3], 0)
    info['ensemble__top3_probes'] = {'family': 'ensemble', 'members': top3}
    scores['ensemble__all_probes'] = np.mean([rank01(scores[k], masks) for k in base_probes], 0)
    info['ensemble__all_probes'] = {'family': 'ensemble', 'members': base_probes}
    zs_keys = [k for k in scores if k.startswith('zeroshot__')]
    probe_keys = [k for k in scores if k.startswith('probe__')]
    if zs_keys:
        bp, bz = max(probe_keys, key=val_ap), max(zs_keys, key=val_ap)
        scores['ensemble__best_probe_plus_zeroshot'] = (rank01(scores[bp], masks) + rank01(scores[bz], masks)) / 2
        info['ensemble__best_probe_plus_zeroshot'] = {'family': 'ensemble', 'members': [bp, bz]}

    # Reproduction checks against frozen results (must pass before anything is reported).
    ref = json.loads((ROOT / 'results/metrics.json').read_text())['areas']['germany-east']['methods']
    mob = metrics(y[te], scores['probe__mobilenet_v3_small__pca64_logistic'][te], list(ids[te]))
    assert dry_run_dir or mob['found'] == ref['post']['found'] and abs(mob['average_precision'] - ref['post']['average_precision']) < 1e-6, (mob, ref['post'])
    vlm = json.loads((ROOT / 'results/vlm_probe/metrics.json').read_text())['test']
    if 'zeroshot__clip_vitb32__base' in scores and not dry_run_dir:
        z = metrics(y[te], scores['zeroshot__clip_vitb32__base'][te], list(ids[te]))
        assert z['found'] == vlm['clip_vitb32_zeroshot']['found'] and abs(z['average_precision'] - vlm['clip_vitb32_zeroshot']['average_precision']) < 1e-3, z

    results = {}
    for k, s in scores.items():
        results[k] = {**info[k], 'validation': metrics(y[va], s[va], list(ids[va])), 'test': metrics(y[te], s[te], list(ids[te]))}
    final = max(results, key=lambda k: (results[k]['validation']['average_precision'], k))

    rng = np.random.default_rng(SEED)
    boot_idx = [b for b in (rng.integers(0, te.sum(), te.sum()) for _ in range(2000)) if y[te][b].sum() > 0]
    base = scores['probe__mobilenet_v3_small__pca64_logistic'][te]
    def top20(s, yy):
        return yy[np.argsort(-s, kind='stable')[:20]].sum()
    def boot(k):
        s, yt = scores[k][te], y[te]
        d = np.array([average_precision_score(yt[b], s[b]) - average_precision_score(yt[b], base[b]) for b in boot_idx])
        h = np.array([top20(s[b], yt[b]) - top20(base[b], yt[b]) for b in boot_idx])
        return {'ap_diff': float(average_precision_score(yt, s) - average_precision_score(yt, base)),
                'ap_diff_ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                'hits_diff_ci95': [float(np.percentile(h, 2.5)), float(np.percentile(h, 97.5))]}
    top_val = sorted(results, key=lambda k: results[k]['validation']['average_precision'], reverse=True)[:8]
    bootstrap = {k: boot(k) for k in dict.fromkeys([final] + top_val)}

    # Label-efficiency curve (descriptive; fixed head, no tuning).
    curve = {}
    rng = np.random.default_rng(SEED)
    pos, neg = np.where(tr & (y == 1))[0], np.where(tr & (y == 0))[0]
    for enc in feats:
        curve[enc] = {}
        for n in LABEL_SIZES:
            reps = 1 if n == 385 else LABEL_REPS
            aps, hits = [], []
            for _ in range(reps):
                if n == 385:
                    idx = np.where(tr)[0]
                else:
                    k1 = max(2, round(n * len(pos) / (len(pos) + len(neg))))
                    idx = np.concatenate([rng.choice(pos, k1, replace=False), rng.choice(neg, n - k1, replace=False)])
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(feats[enc][idx], y[idx])
                s = m.decision_function(feats[enc][te])
                aps.append(average_precision_score(y[te], s)); hits.append(top20(s, y[te]))
            curve[enc][n] = {'ap_mean': float(np.mean(aps)), 'ap_sd': float(np.std(aps)),
                             'hits_mean': float(np.mean(hits)), 'hits_sd': float(np.std(hits))}

    write_json(OUT / 'metrics.json', {
        'area': 'germany-east frozen test', 'eligible': int(te.sum()), 'flooded': int(y[te].sum()),
        'final_variant_selected_on_validation': final, 'final': results[final],
        'reference': {'mobilenet_original_test': mob, 'image_change_test_found': ref['change']['found'],
                      'random_expected_found': float(y[te].mean() * BUDGET), 'random_ap': float(y[te].mean())},
        'reproduction_checks_passed': not dry_run_dir, 'dry_run_shuffled_labels': bool(dry_run_dir), 'variants': results, 'bootstrap_vs_mobilenet': bootstrap,
        'label_curve_test': curve})
    with (OUT / 'predictions.csv').open('w', newline='', encoding='utf-8') as fh:
        keys = list(dict.fromkeys([final] + top_val))
        w = csv.writer(fh); w.writerow(['segment_id', 'label'] + keys)
        for j in np.where(te)[0]:
            w.writerow([ids[j], int(y[j])] + [float(scores[k][j]) for k in keys])
    figures(results, curve, final, y[te].mean() * BUDGET, ref['change']['found'], y[te].mean())
    print('final (validation-selected):', final, results[final]['test'])
    for k in sorted(results, key=lambda k: -results[k]['test']['average_precision'])[:15]:
        r = results[k]; print(f"{k:60} val {r['validation']['average_precision']:.3f}  test {r['test']['found']:>2}/20 AP {r['test']['average_precision']:.3f}")


def figures(results, curve, final, random_found, change_found, prevalence):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pretty = {'mobilenet_v3_small': 'MobileNetV3 (ImageNet CNN)', 'clip_vitb32': 'CLIP B/32', 'clip_vitb32_quickgelu': 'CLIP B/32 (QuickGELU)',
              'clip_vitl14': 'CLIP L/14', 'siglip_vitb16': 'SigLIP B/16', 'remoteclip_vitb32': 'RemoteCLIP B/32',
              'remoteclip_vitl14': 'RemoteCLIP L/14', 'dinov2_vitb14': 'DINOv2 B/14'}
    # Figure 1: zero-shot vs probe per encoder (test hits@20 and AP).
    encs = [e for e in pretty if f'probe__{e}__pca64_logistic' in results]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(encs) + 2))
    ypos = np.arange(len(encs))
    probe = [results[f'probe__{e}__pca64_logistic']['test']['found'] for e in encs]
    zs = [max([results[k]['test']['found'] for k in results if k.startswith(f'zeroshot__{e}__')] or [np.nan]) for e in encs]
    ax.barh(ypos + 0.2, probe, 0.4, color='#2a6f97', label='Linear probe (385 labelled roads)')
    ax.barh(ypos - 0.2, zs, 0.4, color='#a9d6e5', label='Zero-shot (no labels; best prompt set)')
    ax.axvline(random_found, color='grey', ls='--', lw=1, label=f'Random 20 roads ({random_found:.1f})')
    ax.axvline(change_found, color='#c1121f', ls=':', lw=1.5, label=f'Pixel-change detector ({change_found})')
    ax.set_yticks(ypos, [pretty[e] for e in encs]); ax.set_xlabel('Flooded roads found in the first 20 checks (held-out Germany test)')
    ax.set_xlim(0, 20); ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    ax.set_title('Encoders: zero-shot vs trained probe')
    fig.tight_layout(); fig.savefig(OUT / 'encoder_comparison.png', dpi=160); plt.close(fig)
    # Figure 2: label-efficiency curve.
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for e in encs:
        xs = sorted(int(n) for n in curve[e]); m = np.array([curve[e][n]['ap_mean'] for n in xs]); sd = np.array([curve[e][n]['ap_sd'] for n in xs])
        ax.plot(xs, m, marker='o', ms=3, label=pretty[e]); ax.fill_between(xs, m - sd, m + sd, alpha=0.12)
    ax.axhline(prevalence, color='grey', ls='--', lw=1, label='random')
    ax.set_xscale('log', base=2); ax.set_xlabel('Labelled training roads'); ax.set_ylabel('Test average precision')
    ax.set_title('How many labels does each encoder need?'); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / 'label_efficiency.png', dpi=160); plt.close(fig)


def redraw():
    """Regenerate figures from the frozen metrics.json (no fitting or scoring)."""
    m = json.loads((OUT / 'metrics.json').read_text())
    ref = m['reference']
    curve = {e: {int(n): v for n, v in c.items()} for e, c in m['label_curve_test'].items()}  # JSON keys are strings
    figures(m['variants'], curve, m['final_variant_selected_on_validation'],
            ref['random_expected_found'], ref['image_change_test_found'], ref['random_ap'])


if __name__ == '__main__':
    import sys
    redraw() if '--redraw' in sys.argv else main()
