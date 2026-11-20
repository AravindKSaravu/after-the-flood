"""Matched geometry-focused and global models; select using Ian only, never Michael."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from multievent_data import ROOT, SPEC, WORK, read_rows, save, sha, specs


class RoadFocused(nn.Module):
    def __init__(self, focused=True, pretrained=True):
        super().__init__()
        self.focused = focused
        self.encoder = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None).features
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        for block in self.encoder[-3:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        self.head = nn.Sequential(nn.Linear(576 * 2 + 48, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))

    def train(self, mode=True):
        super().train(mode)
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    @staticmethod
    def pool(features, mask):
        weight = F.interpolate(mask, size=features.shape[-2:], mode='area')
        return (features * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1e-6)

    def forward(self, image, mask):
        if not self.focused:
            mask = torch.ones_like(mask)
        local = self.encoder[:9](image)
        final = self.encoder[9:](local)
        vector = torch.cat([final.mean((2, 3)), self.pool(final, mask), self.pool(local, mask)], dim=1)
        return self.head(vector).squeeze(1)


class Roads(Dataset):
    def __init__(self, rows, training=False):
        self.rows, self.training = rows, training
        self.examples = rows if training else [(row, crop) for row in rows for crop in row['crops']]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        if self.training:
            row = self.examples[index]
            crop = random.choice(row['crops'])
        else:
            row, crop = self.examples[index]
        with Image.open(WORK / crop['image']) as f:
            rgb = f.convert('RGB')
        with Image.open(WORK / crop['mask']) as f:
            mask = f.convert('L')
        if self.training:
            turn = random.randrange(4)
            if turn:
                operation = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270][turn]
                rgb, mask = rgb.transpose(operation), mask.transpose(operation)
            if random.random() < .5:
                rgb, mask = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(.85, 1.15))
        x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
        x = (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
        m = torch.from_numpy(np.array(mask) > 0).float()[None]
        assert m.sum() >= 25
        label = crop.get('crop_label', row['label']) if self.training else row['label']
        return x, m, label, row['segment_id'], row['scene']


def ranked_metrics(rows):
    ordered = sorted(rows, key=lambda r: (-r['score'], r['segment_id']))
    positives = sum(r['label'] for r in ordered)
    assert len(ordered) >= 20 and positives > 0 and positives < len(ordered)
    return {'found': sum(r['label'] for r in ordered[:20]),
            'precision_at_20': sum(r['label'] for r in ordered[:20]) / 20,
            'recall_at_20': sum(r['label'] for r in ordered[:20]) / positives,
            'average_precision': float(average_precision_score([r['label'] for r in ordered], [r['score'] for r in ordered]))}


def predict(model, rows, device):
    model.eval()
    aggregated = {}
    with torch.inference_mode():
        for x, mask, labels, ids, scenes in DataLoader(Roads(rows), batch_size=32, num_workers=0):
            logits = model(x.to(device), mask.to(device)).cpu().numpy()
            for sid, scene, label, value in zip(ids, scenes, labels, logits):
                item = aggregated.setdefault(sid, {'label': int(label), 'scene': scene, 'scores': []})
                item['scores'].append(float(value))
    events = {r['segment_id']: r['event'] for r in rows}
    return sorted([{'segment_id': sid, 'scene': v['scene'], 'event': events[sid], 'label': v['label'], 'score': float(np.mean(v['scores']))}
                   for sid, v in aggregated.items()], key=lambda r: (-r['score'], r['segment_id']))


def validation_metrics(predictions, group='scene'):
    metrics = ranked_metrics(predictions)
    scene_ap = {}
    group_hits = []
    for scene in sorted({r[group] for r in predictions}):
        subset = [r for r in predictions if r[group] == scene]
        if any(r['label'] for r in subset):
            scene_ap[scene] = float(average_precision_score([r['label'] for r in subset], [r['score'] for r in subset]))
            group_hits.append(sum(r['label'] for r in sorted(subset, key=lambda r: (-r['score'], r['segment_id']))[:20]))
    assert scene_ap
    return {**metrics, 'mean_scene_ap': float(np.mean(list(scene_ap.values()))), 'scene_ap': scene_ap,
            'mean_group_found': float(np.mean(group_hits))}


def write_predictions(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['segment_id', 'scene', 'label', 'score', 'rank'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows({**r, 'rank': i} for i, r in enumerate(rows, 1))


def train(method, seed, output, device):
    p, _ = specs()
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_rows = read_rows(WORK / 'train.jsonl')
    val_rows = read_rows(WORK / 'validation.jsonl')
    assert not (WORK / 'test.jsonl').exists(), 'Test is unavailable throughout training and checkpoint selection'
    assert {r['event'] for r in train_rows} == set(p.get('train_event_names', ['Germany flood 2021', 'Hurricane Harvey 2017', 'Hurricane Laura 2020']))
    assert {r['event'] for r in val_rows} == set(p.get('validation_event_names', ['Hurricane Ian 2022']))
    assert not {r['segment_id'] for r in train_rows} & {r['segment_id'] for r in val_rows}
    counts = Counter((r['event'], r['label']) for r in train_rows)
    for event in {r['event'] for r in train_rows}:
        assert counts[event, 0] and counts[event, 1], f'Both labels required for {event}'
    weights = [1 / counts[r['event'], r['label']] for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=max(2048, len(train_rows)), replacement=True)
    loader = DataLoader(Roads(train_rows, True), batch_size=p['batch_size'], sampler=sampler, num_workers=0)
    model = RoadFocused(method == 'road').to(device)
    optimizer = torch.optim.AdamW([{'params': [x for x in model.encoder.parameters() if x.requires_grad], 'lr': 1e-5},
                                  {'params': model.head.parameters(), 'lr': 1e-3}], weight_decay=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    config = {'method': method, 'seed': seed, 'protocol_sha256': sha(SPEC / 'protocol.json'),
              'supplement_sha256': sha(SPEC / 'supplement.json'), 'train_manifest_sha256': sha(WORK / 'train.jsonl'),
              'validation_manifest_sha256': sha(WORK / 'validation.jsonl'), 'selection': p['selection'],
              'train_roads': len(train_rows), 'validation_roads': len(val_rows),
              'trainable_parameters': sum(x.numel() for x in model.parameters() if x.requires_grad),
              'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None}
    save(output / 'config.json', config)
    best, stale, history = (-1., -1), 0, []
    for epoch in range(1, p['epochs'] + 1):
        model.train()
        loss_total = 0.
        for x, mask, labels, _, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device), mask.to(device)), labels.to(device, dtype=torch.float32))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_total += loss.item() * len(x)
        predictions = predict(model, val_rows, device)
        metrics = validation_metrics(predictions, p.get('selection_group', 'scene'))
        history.append({'epoch': epoch, 'loss': loss_total / len(sampler), **metrics})
        print(json.dumps({'method': method, 'seed': seed, **history[-1]}), flush=True)
        save(output / 'history.json', history)
        key = metrics['mean_scene_ap'], metrics['mean_group_found'] if p.get('selection_group') == 'event' else metrics['found']
        if key > best:
            best, stale = key, 0
            torch.save({'model': model.state_dict(), 'config': config, 'epoch': epoch, 'validation': metrics}, output / 'best.pt')
            write_predictions(output / 'validation_predictions.csv', predictions)
        else:
            stale += 1
        if stale >= p['patience']:
            break


def freeze_checkpoints(run_root):
    run_root = run_root.resolve()
    p, _ = specs()
    assert not (WORK / 'selected_checkpoints.json').exists()
    assert not (WORK / 'test.jsonl').exists()
    selected = {}
    for method in ('road', 'global'):
        for seed in p['seeds']:
            path = run_root / f'{method}-{seed}' / 'best.pt'
            assert path.exists()
            selected[f'{method}_{seed}'] = {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path)}
    save(WORK / 'selected_checkpoints.json', selected)


def smoke():
    """Exercise real geometry inputs, gradients, matched capacity, and checkpoint reload on CPU."""
    torch.set_num_threads(4)
    rows = read_rows(WORK / 'scenes/0827-B-02/manifest.jsonl')
    batch = next(iter(DataLoader(Roads(rows[:4]), batch_size=4)))
    x, mask, y, _, _ = batch
    checks = {}
    for focused in (False, True):
        torch.manual_seed(2026)
        model = RoadFocused(focused)
        model.train()
        logits = model(x, mask)
        loss = F.binary_cross_entropy_with_logits(logits, y.float())
        loss.backward()
        assert torch.isfinite(loss) and model.head[0].weight.grad.abs().sum() > 0
        assert next(model.encoder[-1].parameters()).grad.abs().sum() > 0
        assert next(model.encoder[0].parameters()).grad is None
        model.eval()
        with torch.inference_mode():
            a, b = model(x, mask), model(x, torch.ones_like(mask))
        if focused:
            assert not torch.allclose(a, b), 'Road mask must affect predictions'
        else:
            assert torch.equal(a, b), 'Global control must ignore mask'
        path = WORK / f'smoke-{focused}.pt'
        torch.save(model.state_dict(), path)
        reloaded = RoadFocused(focused, pretrained=False).eval()
        reloaded.load_state_dict(torch.load(path, weights_only=True))
        with torch.inference_mode():
            assert torch.equal(reloaded(x, mask), a)
        checks[str(focused)] = {'loss': float(loss.detach()), 'mask_changes_logits': not torch.equal(a, b),
                               'trainable_parameters': sum(v.numel() for v in model.parameters() if v.requires_grad)}
    assert checks['True']['trainable_parameters'] == checks['False']['trainable_parameters']
    save(SPEC / 'smoke_verification.json', {'real_training_scene': '0827-B-02', 'results': checks,
         'checkpoint_roundtrip_exact': True, 'encoder_gradient_and_freezing_verified': True})
    print(json.dumps(checks), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train', 'freeze', 'smoke'])
    parser.add_argument('--method', choices=['road', 'global'])
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.stage == 'smoke':
        smoke()
    elif args.stage == 'freeze':
        freeze_checkpoints(args.output)
    else:
        assert device.type == 'cpu' or torch.cuda.is_available()
        train(args.method, args.seed, args.output, device)
