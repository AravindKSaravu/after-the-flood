"""Build label-independent road-focused features for development roads."""
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import gaussian_filter
from shapely.geometry import shape
from shapely.ops import transform

from benchmark import WEIGHTS
from dataset import SIZE, TO_METERS, TO_WGS84, metric_transforms


def prepare_windows(data, rows, harmonize, metric):
    to_meters, to_wgs84 = metric
    transforms = {}
    ratios = {}
    windows = []
    for index, row in enumerate(rows):
        source = row["pre"]
        if source not in transforms:
            with rasterio.open(data / source) as raster:
                if raster.crs.to_epsg() != 4326:
                    raise ValueError(f"Expected a WGS84 pre grid: {source}")
                transforms[source] = raster.transform
                resolution = raster.res[0]
            if harmonize:
                with rasterio.open(data / row["post"]) as post:
                    ratios[source] = post.res[0] / resolution
        road = transform(to_meters, shape(row["geometry"]))
        corridors = [transform(to_wgs84, road.buffer(distance)) for distance in (4, 12)]
        for crop in row["crops"]:
            windows.append((index, transforms[source], corridors, crop, ratios.get(source)))
    return windows


def masks(transform_grid, corridors, crop):
    grid = rasterio.windows.transform(Window(*crop["window"]), transform_grid)
    return [rasterize([(geometry, 1)], out_shape=(SIZE, SIZE), transform=grid).astype(bool)
            for geometry in corridors]


def pixel_features(pair, near, wide, valid):
    inside = near & valid
    outside = wide & ~near & valid
    if not outside.any():
        outside = valid & ~near
    if not outside.any():
        outside = inside
    rgb = pair.astype(np.float32) / 255
    values = []
    for date in rgb:
        local, context = date[inside], date[outside]
        values.append(np.concatenate([
            np.quantile(local, [.1, .5, .9], axis=0).ravel(),
            np.median(local, axis=0) - np.median(context, axis=0),
        ]))
    delta = rgb[1] - rgb[0]
    offset = np.median(delta[valid], axis=0)
    change = np.concatenate([
        np.median(delta[inside], axis=0) - offset,
        np.quantile(np.abs(delta[inside] - offset), .9, axis=0),
        np.mean(np.abs(delta[inside] - offset), axis=0) -
        np.mean(np.abs(delta[outside] - offset), axis=0),
    ])
    return np.concatenate([values[1], values[1] - values[0], change])


def common_resolution(pair, valid, ratio):
    """Approximate matching to the coarser date with a mask-aware low-pass filter."""
    valid = valid & ~(pair == 0).all(axis=3).any(axis=0)
    images = pair.copy()
    images[:, ~valid] = 128
    if not valid.any():
        return images, valid
    date = int(ratio < 1)
    target = max(1., ratio)
    native = min(1., ratio)
    sigma = .5 * np.sqrt(target ** 2 - native ** 2)
    if sigma > .05:
        coverage = gaussian_filter(valid.astype(np.float32), sigma)
        numerator = gaussian_filter(images[date].astype(np.float32) * valid[:, :, None],
                                    (sigma, sigma, 0))
        values = numerator[valid] / coverage[valid, None]
        images[date, valid] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    return images, valid


def extract(data, work, output, rows, threads, harmonize=False, *,
            external_metric_epsg=None, include_global=False):
    import torch
    from torch.nn import functional as F
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    allowed = {"external"} if external_metric_epsg is not None else {"train", "validation"}
    if any(row["split"] not in allowed for row in rows):
        raise ValueError(f"Road features require rows from {sorted(allowed)}")
    if include_global and harmonize:
        raise ValueError("Global post-event features require the original input grid")
    metric = (TO_METERS, TO_WGS84) if external_metric_epsg is None else metric_transforms(external_metric_epsg)
    spec = Path(__file__).read_bytes()
    key = hashlib.sha256(spec + repr([(row["segment_id"], row["crops"]) for row in rows]).encode()
                         + repr((WEIGHTS, external_metric_epsg, include_global)).encode()).hexdigest()
    variant = "road_features_matched" if harmonize else "road_features"
    target = output / f"{variant}.npz"
    if target.exists():
        with np.load(target) as saved:
            if saved["key"].item() == key:
                features = saved["near"], saved["pixel"], float(saved["seconds"]), int(saved["no_coverage"])
                return (*features, saved["global_after"]) if include_global else features

    start = perf_counter()
    torch.set_num_threads(threads)
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).eval()
    means = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]
    windows = prepare_windows(data, rows, harmonize, metric)
    near_totals = np.zeros((len(rows), 2, 576), dtype=np.float64)
    pixel_totals = np.zeros((len(rows), 33), dtype=np.float64)
    counts = np.zeros(len(rows), dtype=np.int32)
    global_totals = np.zeros((len(rows), 576), dtype=np.float64) if include_global else None
    global_counts = np.zeros(len(rows), dtype=np.int32) if include_global else None
    batch_size = 16
    with torch.inference_mode():
        for offset in range(0, len(windows), batch_size):
            images, weights, ids, focus = [], [], [], []
            for index, grid, corridors, crop, ratio in windows[offset:offset + batch_size]:
                near, wide = masks(grid, corridors, crop)
                pair = []
                for filename in crop["images"]:
                    with Image.open(work / "crops" / filename) as image:
                        pair.append(np.array(image))
                pair = np.stack(pair)
                valid = ~np.all(pair == 128, axis=(0, 3))
                if ratio is not None:
                    pair, valid = common_resolution(pair, valid, ratio)
                has_focus = bool((near & valid).any())
                if not has_focus and not include_global:
                    continue
                if has_focus:
                    pixel_totals[index] += pixel_features(pair, near, wide, valid)
                focus.append(has_focus)
                ids.append(index)
                images.extend(pair)
                weights.append(wide & valid if harmonize else wide)
            if not ids:
                continue
            batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
            spatial = model.features((batch - means) / std)
            attention = F.adaptive_avg_pool2d(torch.from_numpy(np.stack(weights)).float()[:, None],
                                              spatial.shape[-2:])
            attention = attention.repeat_interleave(2, dim=0)
            pooled = (spatial * attention).sum(dim=(2, 3)) / attention.sum(dim=(2, 3)).clamp_min(1e-6)
            focus_ids = np.asarray(ids)[focus]
            np.add.at(near_totals, focus_ids, pooled.numpy().reshape(len(ids), 2, 576)[focus])
            np.add.at(counts, focus_ids, 1)
            if include_global:
                global_embedding = model.avgpool(spatial[1::2]).flatten(1).numpy()
                np.add.at(global_totals, ids, global_embedding)
                np.add.at(global_counts, ids, 1)
            if offset % 800 == 0:
                print(f"{variant} windows {min(offset + batch_size, len(windows))}/{len(windows)}",
                      flush=True)
    no_coverage = int((counts == 0).sum())
    if no_coverage and not harmonize:
        raise ValueError("Development road with no valid focus windows on the original grid")
    # The harmonized variant uses only temporal differences from this cache.
    # If masking removed every road pixel, retain the post branch and use zero change.
    counts = counts.clip(min=1)
    near = (near_totals / counts[:, None, None]).astype(np.float32)
    pixel = (pixel_totals / counts[:, None]).astype(np.float32)
    seconds = perf_counter() - start
    temporary = output / f"{variant}.tmp.npz"
    cached = dict(key=key, near=near, pixel=pixel, seconds=seconds, no_coverage=no_coverage)
    if include_global:
        if not global_counts.all():
            raise ValueError("Missing a post-event embedding")
        cached["global_after"] = (global_totals / global_counts[:, None]).astype(np.float32)
    np.savez_compressed(temporary, **cached)
    temporary.replace(target)
    features = near, pixel, seconds, no_coverage
    return (*features, cached["global_after"]) if include_global else features
