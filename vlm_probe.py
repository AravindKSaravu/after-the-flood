"""Vision-language foundation-model comparison on the frozen Germany road split.

Question: do general-purpose vision-language encoders (CLIP, SigLIP) rank flooded
roads as well as the original ImageNet MobileNetV3 pipeline, either zero-shot
(text prompts, no training) or as a linear probe fitted exactly like the
original head (train-only PCA64 + standardization + logistic regression, C
chosen on validation AP)?

Integrity rules:
- Uses the frozen manifest (hash must equal results/manifest.jsonl) and its
  385/207/233 train/validation/test roads. Nothing under results/ outside
  results/vlm_probe/ is written.
- protocol.json (models, prompts, selection rule) is written before any test
  score is computed; an existing protocol must match exactly.
- Probe hyper-parameters are chosen on validation only. The primary variant is
  the probe with the best validation AP; every variant's test result is also
  reported descriptively. Zero-shot has no fitted parameters.
- Refuses to overwrite an existing metrics.json.

Usage:  python vlm_probe.py [--threads 12]   (local CPU, or on iLab via rutgers_vlm.py)
"""
import argparse, csv, hashlib, json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score

from benchmark import fit_head, BUDGET, SEED
from dataset import load_rows, write_json

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work'
CACHE = WORK / 'vlm_probe'
OUT = ROOT / 'results/vlm_probe'

MODELS = {
    'clip_vitb32': ('ViT-B-32', 'openai'),
    'siglip_vitb16': ('ViT-B-16-SigLIP', 'webli'),
}
PROMPTS = {
    'flooded': ['an aerial photo of a flooded road',
                'a satellite image of a road covered by flood water',
                'an overhead view of a street submerged under muddy water'],
    'dry': ['an aerial photo of a dry road',
            'a satellite image of a clear, dry road',
            'an overhead view of a street with no water on it'],
}
SELECTION = ('Primary = linear-probe variant (model x {post, paired}) with the highest validation AP; '
             'C grid {0.01,0.1,1,10} chosen on validation AP as in benchmark.fit_head. '
             'Zero-shot: mean over a road\'s after-event crops of cos(image, mean flooded prompt) - '
             'cos(image, mean dry prompt); no fitted parameters. All test results reported.')
REFERENCE = {'mobilenet_post_logistic': 15, 'image_change': 4, 'random_expected': 84 / 233 * 20}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def embed(name, rows, threads):
    """Per-road mean of L2-normalized crop embeddings for before/after, plus zero-shot score."""
    import torch, open_clip
    arch, tag = MODELS[name]
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f'{name}.npz'
    manifest = sha(WORK / 'manifest.jsonl')
    key = json.dumps([arch, tag, PROMPTS, manifest])
    if cache.exists():
        with np.load(cache) as s:
            if s['key'].item() == key:
                return s['before'], s['after'], s['zeroshot'], float(s['seconds'])
    torch.set_num_threads(threads)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    start = perf_counter()
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
    tokenizer = open_clip.get_tokenizer(arch)
    model = model.to(device).eval()
    with torch.inference_mode():
        text = {}
        for cls, prompts in PROMPTS.items():
            t = model.encode_text(tokenizer(prompts).to(device)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            t = t.mean(0)
            text[cls] = t / t.norm()
        direction = (text['flooded'] - text['dry']).cpu().numpy()
        items = [(i, d, n) for i, r in enumerate(rows) for c in r['crops'] for d, n in enumerate(c['images'])]
        dim = model.encode_text(tokenizer(['x']).to(device)).shape[-1]
        totals = np.zeros((len(rows), 2, dim)); counts = np.zeros((len(rows), 2))
        zs_total = np.zeros(len(rows)); zs_count = np.zeros(len(rows))
        bs = 64
        for off in range(0, len(items), bs):
            chunk = items[off:off + bs]
            batch = torch.stack([preprocess(Image.open(WORK / 'crops' / n).convert('RGB')) for _, _, n in chunk])
            e = model.encode_image(batch.to(device)).float()
            e = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
            ri = np.array([i for i, _, _ in chunk]); di = np.array([d for _, d, _ in chunk])
            np.add.at(totals, (ri, di), e); np.add.at(counts, (ri, di), 1)
            after = di == 1
            np.add.at(zs_total, ri[after], e[after] @ direction); np.add.at(zs_count, ri[after], 1)
            if off % (bs * 20) == 0:
                print(f'{name}: {min(off + bs, len(items))}/{len(items)} crops', flush=True)
    assert counts.min() > 0 and zs_count.min() > 0
    v = (totals / counts[..., None]).astype(np.float32)
    zs = (zs_total / zs_count).astype(np.float32)
    seconds = perf_counter() - start
    np.savez_compressed(cache, key=key, before=v[:, 0], after=v[:, 1], zeroshot=zs, seconds=seconds)
    return v[:, 0], v[:, 1], zs, seconds


def ranked_metrics(labels, scores, ids):
    order = sorted(range(len(labels)), key=lambda i: (-scores[i], ids[i]))
    found = int(sum(labels[i] for i in order[:BUDGET]))
    return {'found': found, 'precision_at_20': found / BUDGET,
            'recall_at_20': found / int(labels.sum()),
            'average_precision': float(average_precision_score(labels, scores))}, order


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--threads', type=int, default=12)
    args = ap.parse_args()
    assert sha(WORK / 'manifest.jsonl') == sha(ROOT / 'results/manifest.jsonl'), 'manifest differs from frozen copy'
    rows = [r for r in load_rows(WORK / 'manifest.jsonl') if r['status'] == 'eligible']
    labels = np.array([r['label'] for r in rows]); splits = np.array([r['split'] for r in rows])
    ids = [r['segment_id'] for r in rows]
    train, val, test = (splits == s for s in ('train', 'validation', 'test'))
    assert (train.sum(), val.sum(), test.sum()) == (385, 207, 233)
    assert {r['group'] for r in rows if r['split'] == 'test'} == {'germany-east'}

    import open_clip, torch
    protocol = {'question': 'VLM zero-shot and linear probe vs frozen MobileNetV3 pipeline, Germany split',
                'manifest_sha256': sha(WORK / 'manifest.jsonl'), 'models': MODELS, 'prompts': PROMPTS,
                'selection': SELECTION, 'budget': BUDGET, 'seed': SEED,
                'probe_head': 'benchmark.fit_head (PCA64 train-only, StandardScaler, LogisticRegression)',
                'frozen_reference_found_at_20': REFERENCE,
                'test_split_touched_only_after_this_file': True}
    OUT.mkdir(parents=True, exist_ok=True)
    pfile = OUT / 'protocol.json'
    if pfile.exists():
        # Compare in JSON form (tuples are stored as lists).
        assert json.loads(pfile.read_text()) == json.loads(json.dumps(protocol)), 'protocol changed; use a new namespace'
    else:
        write_json(pfile, protocol)
    assert not (OUT / 'metrics.json').exists(), 'metrics already frozen; not overwriting'

    validation, test_scores, details, seconds = {}, {}, {}, {}
    for name in MODELS:
        before, after, zs, seconds[name] = embed(name, rows, args.threads)
        validation[f'{name}_zeroshot'] = ranked_metrics(labels[val], zs[val], [i for i, m in zip(ids, val) if m])[0]
        test_scores[f'{name}_zeroshot'] = zs[test]
        for kind, feats in (('post', after), ('paired', np.column_stack([before, after, after - before]))):
            s, d, reducer, head = fit_head(feats, labels, train, val, test)
            v = head.decision_function(reducer.transform(feats[val]))
            validation[f'{name}_{kind}_probe'] = ranked_metrics(labels[val], v, [i for i, m in zip(ids, val) if m])[0]
            test_scores[f'{name}_{kind}_probe'] = s; details[f'{name}_{kind}_probe'] = d
    probes = [k for k in validation if k.endswith('_probe')]
    primary = max(probes, key=lambda k: validation[k]['average_precision'])

    test_ids = [i for i, m in zip(ids, test) if m]; test_rows = [r for r in rows if r['split'] == 'test']
    results, orders = {}, {}
    for k, s in test_scores.items():
        results[k], orders[k] = ranked_metrics(labels[test], s, test_ids)
    write_json(OUT / 'metrics.json', {
        'area': 'germany-east (frozen test)', 'eligible': int(test.sum()), 'flooded': int(labels[test].sum()),
        'primary_variant_selected_on_validation': primary,
        'test': results, 'validation': validation, 'probe_selection': details,
        'frozen_reference_found_at_20': REFERENCE, 'embedding_seconds': seconds,
        'runtime': {'torch': torch.__version__, 'open_clip': open_clip.__version__,
                    'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}})
    with (OUT / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['segment_id', 'label'] + [f'{k}_score' for k in test_scores])
        for j, r in enumerate(test_rows):
            w.writerow([r['segment_id'], r['label']] + [float(test_scores[k][j]) for k in test_scores])
    print(json.dumps({'primary': primary, 'test_found_at_20': {k: v['found'] for k, v in results.items()},
                      'test_ap': {k: round(v['average_precision'], 3) for k, v in results.items()},
                      'val_ap': {k: round(v['average_precision'], 3) for k, v in validation.items()}}, indent=1))


if __name__ == '__main__':
    main()
