"""One-time Michael evaluation after all checkpoints are frozen, with prior baselines."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from multievent_data import ROOT, SPEC, WORK, read_rows, save, sha, specs, qa_panel
from multievent_train import Roads, RoadFocused, predict, ranked_metrics, write_predictions
sys.path.insert(0, str(WORK / 'legacy'))
from finetune import RoadModel


def previous_predictions(name, path, rows, device):
    original = name == 'original_post_logistic'
    if name.startswith('multievent_'):
        model = RoadFocused(name.startswith('multievent_road_'), pretrained=False).to(device)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        return predict(model, rows, device)
    if original:
        model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features.to(device).eval()
    else:
        model = RoadModel(False, pretrained=False).to(device)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        model.eval()
    aggregated = {}
    with torch.inference_mode():
        for x, _, labels, ids, scenes in DataLoader(Roads(rows), batch_size=32, num_workers=0):
            x = x.to(device)
            values = model(x).mean((2, 3)).cpu().numpy() if original else model(torch.stack([x, x], dim=1)).cpu().numpy()
            for sid, scene, label, value in zip(ids, scenes, labels, values):
                item = aggregated.setdefault(sid, {'label': int(label), 'scene': scene, 'values': []})
                item['values'].append(value)
    keys = list(aggregated)
    values = np.array([np.mean(aggregated[k]['values'], axis=0, dtype=np.float64) for k in keys])
    if original:
        fitted = joblib.load(path)
        values = fitted['head'].decision_function(fitted['reducer'].transform(values.astype(np.float32)))
    return sorted([{'segment_id': k, 'scene': aggregated[k]['scene'], 'label': aggregated[k]['label'], 'score': float(v)}
                   for k, v in zip(keys, values)], key=lambda r: (-r['score'], r['segment_id']))


def main():
    torch.set_num_threads(4)
    p, _ = specs()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    destination = WORK / 'evaluation'
    destination.mkdir(exist_ok=False)
    rows = read_rows(WORK / 'test.jsonl')
    test_event = 'Hurricane Florence 2018' if p.get('version') == 2 else 'Hurricane Michael 2018'
    assert {r['event'] for r in rows} == {test_event}
    selected = json.loads((WORK / 'selected_checkpoints.json').read_text())
    metrics, verified = {}, {}
    labels = {r['segment_id']: r['label'] for r in rows}
    for name, record in selected.items():
        path = ROOT / record['path']
        assert sha(path) == record['sha256']
        model = RoadFocused(name.startswith('road_'), pretrained=False).to(device)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert checkpoint['config']['protocol_sha256'] == sha(SPEC / 'protocol.json')
        assert checkpoint['config']['train_manifest_sha256'] == sha(WORK / 'train.jsonl')
        assert checkpoint['config']['validation_manifest_sha256'] == sha(WORK / 'validation.jsonl')
        model.load_state_dict(checkpoint['model'])
        predictions = predict(model, rows, device)
        metrics[name] = ranked_metrics(predictions)
        write_predictions(destination / f'{name}_predictions.csv', predictions)
        write_predictions(destination / f'{name}_top20.csv', predictions[:20])
        verified[name] = sha(path)
        print(json.dumps({'test': name, **metrics[name]}), flush=True)
    for name, original_path in p['prior_models'].items():
        path = WORK / 'baselines' / (name + ('.joblib' if original_path.endswith('.joblib') else '.pt'))
        assert sha(path) == p['prior_sha256'][name]
        predictions = previous_predictions(name, path, rows, device)
        assert {r['segment_id']: r['label'] for r in predictions} == labels
        metrics[name] = ranked_metrics(predictions)
        write_predictions(destination / f'{name}_predictions.csv', predictions)
        write_predictions(destination / f'{name}_top20.csv', predictions[:20])
        verified[name] = sha(path)
        print(json.dumps({'test': name, **metrics[name]}), flush=True)
    flooded = sum(labels.values())
    groups = {}
    group_names = ['road', 'global', 'Germany_only', 'frozen_head', 'FloodNet']
    if p.get('version') == 2:
        group_names += ['multievent_road', 'multievent_global']
    for group in group_names:
        members = [metrics[f'{group}_{seed}'] for seed in p['seeds']]
        groups[group] = {'found_by_seed': [m['found'] for m in members],
                         'mean_precision_at_20': float(np.mean([m['precision_at_20'] for m in members])),
                         'mean_average_precision': float(np.mean([m['average_precision'] for m in members]))}
    save(destination / 'metrics.json', {'area': p['held_out_event'], 'eligible': len(rows), 'flooded': flooded,
         'prevalence': flooded / len(rows), 'maximum_possible_precision_at_20': min(20, flooded) / 20,
         'random_expected_hits_at_20': 20 * flooded / len(rows), 'budget': 20, 'models': metrics, 'groups': groups})
    save(destination / 'test_manifest.json', rows)
    qa_panel(rows, destination / 'test_input_qa.jpg')
    source_provenance = json.loads((WORK / 'scenes/10132018-MexicoBeach/provenance.json').read_text()) if p.get('version') != 2 else {
        'label_standard': p['new_source']['test_label_standard'],
        'sites': [json.loads(f.read_text()) for f in (WORK / 'extent_sites').glob('*/provenance.json')
                  if json.loads(f.read_text())['event'] == test_event]}
    save(destination / 'verification.json', {'checkpoint_sha256': verified, 'selected_checkpoints': selected,
         'protocol_sha256': sha(SPEC / 'protocol.json'), 'supplement_sha256': sha(SPEC / 'supplement.json'),
         'test_manifest_sha256': sha(WORK / 'test.jsonl'), 'same_candidates': True,
         'source_test_provenance': source_provenance,
         'device': str(device)})
    save(destination / 'frozen_outputs.json', {f.name: sha(f) for f in sorted(destination.iterdir()) if f.is_file()})


if __name__ == '__main__':
    main()
