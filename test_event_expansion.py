"""Verify georeferencing, conservative exposure targets, mask independence, and validation grouping."""
import os
os.environ['FLOOD_EXPERIMENT'] = 'event_expansion'
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString
import torch

import multievent_data as data
from multievent_data import SPEC, save
from multievent_train import RoadFocused, validation_metrics
import extent_roads as extent
from expanded_events import deduplicate_validation, historical


def main():
    rules = data.specs()[0]['derived_road_labels']
    assert extent.road_target(100, 0, 1, rules) == 0
    assert extent.road_target(100, 20, 1, rules) == 1
    assert extent.road_target(100, 2, 1, rules) is None
    assert extent.road_target(100, 20, .8, rules) is None
    with tempfile.TemporaryDirectory(prefix='flood-extent-verification-') as directory:
        root = Path(directory)
        affine = from_origin(500000, 3800256, 1, 1)
        profile = {'driver': 'GTiff', 'width': 256, 'height': 256, 'crs': 'EPSG:32617', 'transform': affine, 'dtype': 'uint8'}
        rgb = np.full((3, 256, 256), 140, dtype=np.uint8)
        image = root / 'rgb.tif'
        with rasterio.open(image, 'w', count=3, **profile) as f:
            f.write(rgb)
        water = np.zeros((256, 256), dtype=np.uint8)
        water[40:65, 40:80] = 1
        labels = root / 'extent.tif'
        with rasterio.open(labels, 'w', count=1, **profile) as f:
            f.write(water, 1)
        roads = [{'id': 'synthetic-positive', 'geometry': LineString([(500020, 3800206), (500100, 3800206)])},
                 {'id': 'synthetic-negative', 'geometry': LineString([(500020, 3800120), (500100, 3800120)])}]
        target = root / 'outputs'
        with patch.object(extent, 'WORK', target), patch.object(data, 'WORK', target):
            rows = extent.prepare_site('Synthetic', image, labels, roads, 'train')
        assert {r['source_road_id']: r['label'] for r in rows} == {'synthetic-positive': 1, 'synthetic-negative': 0}
        positive = next(r for r in rows if r['label'])
        assert abs(positive['flood_length_m'] - 40) < .6
        with rasterio.open(labels, 'w', count=1, **profile) as f:
            f.write(np.zeros_like(water), 1)
        alternate = root / 'alternate'
        with patch.object(extent, 'WORK', alternate), patch.object(data, 'WORK', alternate):
            clear_rows = extent.prepare_site('Synthetic', image, labels, roads, 'train')
        assert all(r['label'] == 0 for r in clear_rows)
        common = set(c['mask'] for r in rows for c in r['crops']) & set(c['mask'] for r in clear_rows for c in r['crops'])
        assert common
        assert all((target / name).read_bytes() == (alternate / name).read_bytes() for name in common), 'Flood labels must never alter geometry masks'
    mock_rows = [{'segment_id': str(i), 'event': event, 'label': label, 'metric_epsg': 32617,
                  'geometry_metric': [(0, y), (100, y)], 'length_m': 100}
                 for i, (event, y, label) in enumerate([('Ian', 0, 1), ('Ian', 1, 1), ('Ian', 10, 0), ('Laura', 0, 1)])]
    kept, _ = deduplicate_validation(mock_rows)
    assert len(kept) == 3 and sum(r['event'] == 'Laura' for r in kept) == 1
    mock_rows[1]['label'] = 0
    kept, groups = deduplicate_validation(mock_rows)
    assert len(kept) == 2 and any(g['conflicting_targets'] for g in groups)
    predictions = [{'segment_id': str(i), 'event': 'Ian' if i < 25 else 'Laura',
                    'scene': str(i % 3), 'score': float(-i), 'label': int(i in [0, 25])} for i in range(50)]
    metrics = validation_metrics(predictions, 'event')
    assert set(metrics['scene_ap']) == {'Ian', 'Laura'} and metrics['mean_group_found'] == 1
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    model = RoadFocused(pretrained=True)
    x, mask = torch.randn(2, 3, 128, 128), torch.zeros(2, 1, 128, 128)
    mask[:, :, 50:75] = 1
    model.train()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, mask), torch.tensor([0., 1.]))
    loss.backward()
    assert torch.isfinite(loss) and model.head[0].weight.grad is not None
    model.eval()
    with torch.inference_mode():
        assert not torch.equal(model(x, mask), model(x, torch.ones_like(mask)))
    save(SPEC / 'implementation_verification.json', {'synthetic_extent_labels_georeferenced': True,
         'ambiguous_and_unobserved_roads_excluded': True, 'road_masks_independent_of_extent_labels': True,
         'event_balanced_validation_selection_verified': True, 'spatial_deduplication_and_conflicts_verified': True,
         'unchanged_model_gradient_and_geometry_path_verified': True, 'historical': historical(),
         'limitation': 'Source full scenes and expanded manifests must pass CPU data-job checks before GPU training; no new test scores exist.'})
    print('Expanded-event verification passed; all historical hashes unchanged.')


if __name__ == '__main__':
    main()
