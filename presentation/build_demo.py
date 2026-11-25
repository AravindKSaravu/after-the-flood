"""Build the live-demo data from frozen predictions (no model is run, nothing is re-scored).

For the held-out Germany test and Hurricane Idalia it collects, for four methods, every
road's rank, each method's first-20 list, and small JPEG crops for every road that
appears in any first-20 list. Writes:
  presentation/demo/data.json      (published beside the demo page)
  presentation/demo/demo.html      (offline copy with the data inlined; open by double-click)
The page template is presentation/demo/template.html.

Usage:  .venv/Scripts/python.exe presentation/build_demo.py
"""
import base64, csv, io, json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation/demo'
METHODS = [
    ('cnn', 'CNN + classifier', 'MobileNetV3 CNN features + classifier trained on 385 Germany roads'),
    ('probe', 'ViT + classifier', 'Vision Transformer (RemoteCLIP) features + classifier trained on 385 Germany roads'),
    ('ensemble', 'Ensemble', 'Average ranking of 8 encoders, each with a trained classifier'),
    ('zeroshot', 'ViT, no labels', 'CLIP compares each road with the text “a flooded road” vs “a dry road”; no labels used'),
]


def jpeg(img, size, quality=80):
    im = img.convert('RGB').resize((size, size), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, 'JPEG', quality=quality, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def ranks(ids, scores):
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    return order, {ids[i]: r + 1 for r, i in enumerate(order)}


def pick(crops, k=3):
    if len(crops) <= k:
        return crops
    idx = np.linspace(0, len(crops) - 1, k).round().astype(int)
    return [crops[i] for i in idx]


def text_sims(after_by_id):
    """Per-road similarity to the two extended text prompts (CLIP B/32): the zero-shot score is their difference."""
    with np.load(ROOT / 'work/foundation/clip_vitb32.npz') as z:
        tf, td = z['text_ext_flooded'].astype(np.float64), z['text_ext_dry'].astype(np.float64)
    return {s: [round(float(a @ tf), 4), round(float(a @ td), 4)] for s, a in after_by_id.items()}


def event(name, title, subtitle, ids, labels, scores, crops_for, before_for=None, size=176, crops=0, sims=None, image_kind=''):
    data = {'name': name, 'title': title, 'subtitle': subtitle, 'roads': len(ids), 'flooded': int(sum(labels)),
            'random': round(sum(labels) / len(ids) * 20, 1), 'crops': crops, 'image_kind': image_kind,
            'methods': {}, 'road': {}}
    pos = {s: i for i, s in enumerate(ids)}
    lab = dict(zip(ids, labels)); allranks = {}
    for key, _, _ in METHODS:
        order, rk = ranks(ids, scores[key]); allranks[key] = rk
        top = [ids[i] for i in order[:20]]
        data['methods'][key] = {'top20': top, 'found': int(sum(lab[t] for t in top))}
    union = sorted({t for m in data['methods'].values() for t in m['top20']})
    for sid in union:
        cs = pick(crops_for(sid))
        rec = {'label': int(lab[sid]), 'ranks': {k: allranks[k][sid] for k, _, _ in METHODS},
               'score': {k: round(float(scores[k][pos[sid]]), 4) for k, _, _ in METHODS},
               'after': [jpeg(c, size) for c in cs]}
        if sims:
            rec['sims'] = sims[sid]
        if before_for:
            rec['before'] = [jpeg(c, size) for c in pick(before_for(sid))]
        data['road'][sid] = rec
    return data


def germany():
    rows = {json.loads(x)['segment_id']: json.loads(x) for x in (ROOT / 'work/manifest.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()}
    cnn = {r['segment_id']: float(r['post_score']) for r in csv.DictReader(open(ROOT / 'results/predictions.csv', encoding='utf-8'))}
    fx = list(csv.DictReader(open(ROOT / 'results/foundation_ext/predictions.csv', encoding='utf-8')))
    ids = [r['segment_id'] for r in fx]; labels = [int(r['label']) for r in fx]
    # Zero-shot score = mean crop embedding . (flooded - dry) text direction (same as foundation_analysis.py).
    allrows = [rows[k] for k in rows if rows[k]['status'] == 'eligible']
    index = {r['segment_id']: i for i, r in enumerate(allrows)}
    with np.load(ROOT / 'work/vlm_probe/ilab/clip_vitb32.npz') as z:
        after = z['after'].astype(np.float64)
    with np.load(ROOT / 'work/foundation/clip_vitb32.npz') as z:
        d = (z['text_ext_flooded'] - z['text_ext_dry']).astype(np.float64)
    scores = {'cnn': [cnn[i] for i in ids],
              'probe': [float(r['probe__remoteclip_vitb32__logistic_full']) for r in fx],
              'ensemble': [float(r['ensemble__all_probes']) for r in fx],
              'zeroshot': [float(after[index[i]] @ d) for i in ids]}
    img = lambda n: Image.open(ROOT / 'work/crops' / n)
    sims = text_sims({i: after[index[i]] for i in ids})
    return event('germany', 'Germany 2021 floods', 'Held-out test region · satellite images · SpaceNet 8 labels', ids, labels, scores,
                 lambda s: [img(c['images'][1]) for c in rows[s]['crops']],
                 lambda s: [img(c['images'][0]) for c in rows[s]['crops']], size=160,
                 crops=sum(len(rows[i]['crops']) for i in ids), sims=sims, image_kind='satellite image')


def idalia():
    rows = {r['segment_id']: r for r in json.loads((ROOT / 'results/independent_idalia/manifest.json').read_text(encoding='utf-8')) if r['status'] == 'eligible'}
    p = list(csv.DictReader(open(ROOT / 'results/transfer_ext/idalia_predictions.csv', encoding='utf-8')))
    ids = [r['segment_id'] for r in p]; labels = [int(r['label']) for r in p]
    scores = {'cnn': [float(r['original_mobilenet (frozen post.joblib)']) for r in p],
              'probe': [float(r['probe__remoteclip_vitb32__logistic_full']) for r in p],
              'ensemble': [float(r['ensemble__all_probes']) for r in p],
              'zeroshot': [float(r['zeroshot__clip_vitb32__ext']) for r in p]}
    with np.load(ROOT / 'work/transfer/idalia__clip_vitb32.npz') as z:
        after = dict(zip([str(s) for s in z['segment_id']], z['after'].astype(np.float64)))
    sims = text_sims({i: after[i] for i in ids})
    # The saved zero-shot score must equal the difference of the two similarities.
    assert all(abs((sims[i][0] - sims[i][1]) - s) < 1e-3 for i, s in zip(ids, scores['zeroshot']))
    return event('idalia', 'Hurricane Idalia 2023', 'New disaster, never trained on · drone images · human labels', ids, labels, scores,
                 lambda s: [Image.open(ROOT / 'work/idalia/crops' / c['image']) for c in rows[s]['crops']],
                 crops=sum(len(rows[i]['crops']) for i in ids), sims=sims, image_kind='drone image')


def main():
    # Idalia first: drone photos where the water is visible, so the demo is easy to read.
    data = {'methods': [{'key': k, 'name': n, 'detail': d} for k, n, d in METHODS], 'events': [idalia(), germany()]}
    # Must agree with the frozen result files.
    i, g = data['events']
    assert [g['methods'][k]['found'] for k in ('cnn', 'probe', 'ensemble', 'zeroshot')] == [15, 17, 17, 11], g['methods']
    assert [i['methods'][k]['found'] for k in ('cnn', 'probe', 'ensemble', 'zeroshot')] == [3, 11, 0, 15], i['methods']
    text = json.dumps(data, separators=(',', ':'))
    (OUT / 'data.json').write_text(text, encoding='utf-8')
    tpl = (OUT / 'template.html').read_text(encoding='utf-8')
    # The published page gets its charset from the artifact skeleton; the offline copy needs its own.
    offline = '<!doctype html>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n' + tpl
    offline = offline.replace('<script id="inline-data"></script>',
                          '<script id="inline-data">window.__DEMO_DATA__=' + text.replace('</', '<\\/') + ';</script>')
    (OUT / 'demo.html').write_text(offline, encoding='utf-8')
    print({e['name']: {k: v['found'] for k, v in e['methods'].items()} for e in data['events']},
          f'data.json {len(text) / 1e6:.1f} MB', {e['name']: len(e['road']) for e in data['events']})


if __name__ == '__main__':
    main()
