"""Label-free foundation-model embeddings for the frozen Idalia and Valencia transfer events (iLab GPU).

Inputs are exactly the post-event crops the original MobileNet model scored:
- Idalia: results/independent_idalia/manifest.json eligible rows, PNG crops in work/idalia/crops.
- Valencia: work/valencia/test.json rows, RGB crops decoded from work/valencia/inputs.zip
  (128x128x3 RGB bytes followed by a packed validity mask; only RGB is used, as in the original).
Per road it stores the mean of L2-normalized crop embeddings ('after'). Labels are not read.

Usage:  python transfer_embed.py
"""
import io, json, traceback, zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from foundation_embed import MODELS, load_open_clip, load_timm, sha

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'work/transfer'


def decode_rgb(payload):
    assert len(payload) == 128 * 128 * 3 + 128 * 128 // 8
    return np.frombuffer(payload[:128 * 128 * 3], dtype=np.uint8).reshape(128, 128, 3)


def events():
    idalia = [r for r in json.loads((ROOT / 'results/independent_idalia/manifest.json').read_text(encoding='utf-8'))
              if r['status'] == 'eligible']
    assert len(idalia) == 321
    valencia = json.loads((ROOT / 'work/valencia/test.json').read_text(encoding='utf-8'))
    assert len(valencia) == 3966
    archive = zipfile.ZipFile(ROOT / 'work/valencia/inputs.zip')
    yield 'idalia', [r['segment_id'] for r in idalia], \
        [(i, lambda c=c: Image.open(ROOT / 'work/idalia/crops' / c['image']).convert('RGB')) for i, r in enumerate(idalia) for c in r['crops']]
    yield 'valencia', [r['segment_id'] for r in valencia], \
        [(i, lambda c=c: Image.fromarray(decode_rgb(archive.read(c['archive_member'])))) for i, r in enumerate(valencia) for c in r['crops']]


def main():
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'device': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu', 'torch': torch.__version__, 'models': {}}
    evs = list(events())
    for name, (kind, arch, tag, _) in MODELS.items():
        start = perf_counter()
        try:
            preprocess, image, _, source = load_open_clip(arch, tag, device) if kind == 'open_clip' else load_timm(arch, device)
            for event, ids, items in evs:
                totals, counts = None, np.zeros(len(ids))
                for off in range(0, len(items), 64):
                    chunk = items[off:off + 64]
                    e = image(torch.stack([preprocess(load()) for _, load in chunk]))
                    if totals is None:
                        totals = np.zeros((len(ids), e.shape[1]))
                    ri = np.array([i for i, _ in chunk])
                    np.add.at(totals, ri, e); np.add.at(counts, ri, 1)
                    if off % (64 * 50) == 0:
                        print(f'{name} {event}: {min(off + 64, len(items))}/{len(items)} crops', flush=True)
                assert counts.min() > 0
                np.savez_compressed(OUT / f'{event}__{name}.npz', after=(totals / counts[:, None]).astype(np.float32),
                                    segment_id=np.array(ids), model=name, source=json.dumps(source))
            report['models'][name] = {'ok': True, 'seconds': perf_counter() - start, 'source': source}
            print(f'{name}: done in {perf_counter() - start:.0f}s', flush=True)
        except Exception as error:
            traceback.print_exc()
            report['models'][name] = {'ok': False, 'error': repr(error)[:2000]}
        finally:
            if device == 'cuda':
                torch.cuda.empty_cache()
    report['inputs_sha256'] = {f: sha(ROOT / f) for f in ['results/independent_idalia/manifest.json',
                                                          'work/valencia/test.json', 'work/valencia/inputs.zip']}
    (OUT / 'DONE.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v['ok'] for k, v in report['models'].items()}), flush=True)


if __name__ == '__main__':
    main()
