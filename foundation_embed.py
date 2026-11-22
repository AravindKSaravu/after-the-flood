"""Label-free embedding extraction for the extended foundation-model comparison (runs on iLab GPU).

For every Germany road crop in the frozen manifest it stores, per model, the mean of
L2-normalized crop embeddings for the before and after image. For text-capable models
it also stores normalized mean text embeddings for two fixed prompt sets. No labels are
read and nothing is fitted or scored here; foundation_analysis.py does that locally under
a protocol written before any test scoring.

Zero-shot scores are recoverable exactly from these files: the mean over crops of
cos(e_i, d) equals (mean_i e_i) . d for normalized crop embeddings e_i and a fixed
direction d.

Each model is independent: a failure (e.g. an unavailable checkpoint) is recorded in
DONE.json and the remaining models still run.

Usage:  python foundation_embed.py [--only name ...]
"""
import argparse, hashlib, json, traceback
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work'
OUT = WORK / 'foundation'

PROMPTS_BASE = {
    'flooded': ['an aerial photo of a flooded road',
                'a satellite image of a road covered by flood water',
                'an overhead view of a street submerged under muddy water'],
    'dry': ['an aerial photo of a dry road',
            'a satellite image of a clear, dry road',
            'an overhead view of a street with no water on it'],
}
PROMPTS_EXT = {
    'flooded': PROMPTS_BASE['flooded'] + [
        'a high-resolution aerial image of a road under water',
        'a satellite photo of a flooded street after heavy rain',
        'an inundated road surrounded by brown floodwater',
        'a submerged road in a flooded town',
        'an aerial view of flood water covering the pavement'],
    'dry': PROMPTS_BASE['dry'] + [
        'a high-resolution aerial image of a dry paved road',
        'a satellite photo of a normal street on a sunny day',
        'an asphalt road with no flooding',
        'a road in a town with dry ground',
        'an aerial view of clear dry pavement'],
}
# name -> (kind, architecture, pretrained tag or HF checkpoint, embed images?)
MODELS = {
    'clip_vitb32': ('open_clip', 'ViT-B-32', 'openai', False),            # images already embedded (job 1367532)
    'siglip_vitb16': ('open_clip', 'ViT-B-16-SigLIP', 'webli', False),    # images already embedded (job 1367532)
    'clip_vitb32_quickgelu': ('open_clip', 'ViT-B-32-quickgelu', 'openai', True),
    'clip_vitl14': ('open_clip', 'ViT-L-14-quickgelu', 'openai', True),
    'remoteclip_vitb32': ('open_clip', 'ViT-B-32', 'hf:chendelong/RemoteCLIP/RemoteCLIP-ViT-B-32.pt', True),
    'remoteclip_vitl14': ('open_clip', 'ViT-L-14', 'hf:chendelong/RemoteCLIP/RemoteCLIP-ViT-L-14.pt', True),
    'dinov2_vitb14': ('timm', 'vit_base_patch14_dinov2.lvd142m', None, True),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_open_clip(arch, tag, device):
    import torch, open_clip
    if tag.startswith('hf:'):
        from huggingface_hub import hf_hub_download
        repo_a, repo_b, filename = tag[3:].split('/', 2)
        model, _, preprocess = open_clip.create_model_and_transforms(arch)
        ckpt = hf_hub_download(f'{repo_a}/{repo_b}', filename)
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        state = state.get('state_dict', state) if isinstance(state, dict) else state
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not missing, f'missing keys loading {filename}: {missing[:5]}'
        source = {'checkpoint': f'{repo_a}/{repo_b}/{filename}', 'sha256': sha(ckpt), 'unexpected_keys': len(unexpected)}
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
        source = {'pretrained': tag}
    tokenizer = open_clip.get_tokenizer(arch)
    model = model.to(device).eval()

    def text(prompts):
        with torch.inference_mode():
            t = model.encode_text(tokenizer(prompts).to(device)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            m = t.mean(0)
            return (m / m.norm()).cpu().numpy()

    def image(batch):
        with torch.inference_mode():
            e = model.encode_image(batch.to(device)).float()
            return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
    return preprocess, image, text, source


def load_timm(arch, device):
    import torch, timm
    model = timm.create_model(arch, pretrained=True, num_classes=0, img_size=224).to(device).eval()
    cfg = timm.data.resolve_data_config({'input_size': (3, 224, 224)}, model=model)
    preprocess = timm.data.create_transform(**cfg)

    def image(batch):
        with torch.inference_mode():
            e = model(batch.to(device)).float()
            return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
    return preprocess, image, None, {'timm': arch, 'data_config': {k: str(v) for k, v in cfg.items()}}


def main():
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument('--only', nargs='*')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = [json.loads(x) for x in (WORK / 'manifest.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    rows = [r for r in rows if r['status'] == 'eligible']
    assert len(rows) == 825
    items = [(i, d, n) for i, r in enumerate(rows) for c in r['crops'] for d, n in enumerate(c['images'])]
    manifest = sha(WORK / 'manifest.jsonl')
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'manifest_sha256': manifest, 'device': str(torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'),
              'torch': torch.__version__, 'models': {}}
    for name, (kind, arch, tag, do_images) in MODELS.items():
        if args.only and name not in args.only:
            continue
        start = perf_counter()
        try:
            if kind == 'open_clip':
                preprocess, image, text, source = load_open_clip(arch, tag, device)
            else:
                preprocess, image, text, source = load_timm(arch, device)
            out = {'manifest': manifest, 'model': name, 'source': json.dumps(source)}
            if text is not None:
                for label, prompts in (('base', PROMPTS_BASE), ('ext', PROMPTS_EXT)):
                    out[f'text_{label}_flooded'] = text(prompts['flooded'])
                    out[f'text_{label}_dry'] = text(prompts['dry'])
            if do_images:
                dim = None; totals = None
                counts = np.zeros((len(rows), 2))
                for off in range(0, len(items), 64):
                    chunk = items[off:off + 64]
                    batch = torch.stack([preprocess(Image.open(WORK / 'crops' / n).convert('RGB')) for _, _, n in chunk])
                    e = image(batch)
                    if totals is None:
                        dim = e.shape[1]; totals = np.zeros((len(rows), 2, dim))
                    ri = np.array([i for i, _, _ in chunk]); di = np.array([d for _, d, _ in chunk])
                    np.add.at(totals, (ri, di), e); np.add.at(counts, (ri, di), 1)
                    if off % (64 * 40) == 0:
                        print(f'{name}: {min(off + 64, len(items))}/{len(items)} crops', flush=True)
                assert counts.min() > 0
                v = (totals / counts[..., None]).astype(np.float32)
                out['before'], out['after'] = v[:, 0], v[:, 1]
            np.savez_compressed(OUT / f'{name}.npz', **out)
            report['models'][name] = {'ok': True, 'seconds': perf_counter() - start, 'source': source,
                                      'images': do_images, 'text': text is not None}
            print(f'{name}: done in {perf_counter() - start:.0f}s', flush=True)
        except Exception as error:
            traceback.print_exc()
            report['models'][name] = {'ok': False, 'error': repr(error)[:2000]}
        finally:
            if device == 'cuda':
                torch.cuda.empty_cache()
    report['prompts'] = {'base': PROMPTS_BASE, 'ext': PROMPTS_EXT}
    (OUT / 'DONE.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v['ok'] for k, v in report['models'].items()}), flush=True)


if __name__ == '__main__':
    main()
