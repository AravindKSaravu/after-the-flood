"""Fit baselines on development geography and score the frozen test geography."""
import csv
import hashlib
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dataset import load_rows, write_json

METHODS = {"change": "Image change", "post": "Post-event model", "paired": "Paired-image model"}
BUDGET = 20
SEED = 2026
WEIGHTS = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"


def feature_cache(work, rows, threads):
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    torch.set_num_threads(threads)
    manifest_hash = hashlib.sha256((work / "manifest.jsonl").read_bytes()).hexdigest()
    cache = work / "embeddings.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if saved["manifest"].item() == manifest_hash and saved["weights"].item() == WEIGHTS:
                return saved["before"], saved["after"], float(saved["seconds"])
    start = perf_counter()
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).eval()
    mean = torch.tensor([.485, .456, .406])[None, :, None, None]
    std = torch.tensor([.229, .224, .225])[None, :, None, None]
    road_indices, date_indices, filenames = [], [], []
    for road_index, row in enumerate(rows):
        for crop in row["crops"]:
            for date, name in enumerate(crop["images"]):
                road_indices.append(road_index)
                date_indices.append(date)
                filenames.append(name)
    totals = np.zeros((len(rows), 2, 576), dtype=np.float64)
    counts = np.zeros((len(rows), 2), dtype=np.int32)
    batch_size = 32
    with torch.inference_mode():
        for offset in range(0, len(filenames), batch_size):
            end = offset + batch_size
            arrays = []
            for name in filenames[offset:end]:
                with Image.open(work / "crops" / name) as image:
                    arrays.append(np.asarray(image))
            batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().div_(255)
            embedding = model.avgpool(model.features((batch - mean) / std)).flatten(1).numpy()
            ix = (road_indices[offset:end], date_indices[offset:end])
            np.add.at(totals, ix, embedding)
            np.add.at(counts, ix, 1)
            if offset % (batch_size * 25) == 0:
                print(f"Embedded {min(end, len(filenames))}/{len(filenames)} images", flush=True)
    vectors = (totals / counts[..., None]).astype(np.float32)
    seconds = perf_counter() - start
    temporary = work / "embeddings.tmp.npz"
    np.savez_compressed(temporary, manifest=manifest_hash, weights=WEIGHTS,
                        before=vectors[:, 0], after=vectors[:, 1], seconds=seconds)
    temporary.replace(cache)
    return vectors[:, 0], vectors[:, 1], seconds


def fit_head(features, labels, train, validation, test):
    # Both heads have the same number of fitted classifier coefficients.
    reducer = make_pipeline(PCA(n_components=64, svd_solver="randomized", random_state=SEED),
                            StandardScaler())
    train_features = reducer.fit_transform(features[train])
    val_features = reducer.transform(features[validation])
    trials = []
    for strength in (.01, .1, 1., 10.):
        head = LogisticRegression(C=strength, max_iter=2000, random_state=SEED)
        head.fit(train_features, labels[train])
        score = average_precision_score(labels[validation], head.decision_function(val_features))
        trials.append((float(score), strength, head))
    validation_ap, strength, best = max(trials, key=lambda item: item[0])
    test_scores = best.decision_function(reducer.transform(features[test]))
    details = {"C": strength, "validation_ap": validation_ap,
               "trials": [{"C": c, "ap": ap} for ap, c, _ in trials]}
    return test_scores, details, reducer, best


def ranking(rows, method):
    return sorted(rows, key=lambda row: (-row["scores"][method], row["segment_id"]))


def evaluate(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    area_results = {}
    for area, candidates in sorted(groups.items()):
        positives = sum(row["label"] for row in candidates)
        if len(candidates) < BUDGET:
            continue
        area_results[area] = {"eligible": len(candidates), "flooded": positives, "methods": {}}
        for method in METHODS:
            ordered = ranking(candidates, method)
            for rank, row in enumerate(ordered, 1):
                row.setdefault("ranks", {})[method] = rank
            found = sum(row["label"] for row in ordered[:BUDGET])
            area_results[area]["methods"][method] = {
                "found": found, "precision_at_20": found / BUDGET,
                "recall_at_20": found / positives if positives else None,
                "average_precision": float(average_precision_score(
                    [row["label"] for row in ordered], [row["scores"][method] for row in ordered]))
                if positives else None,
            }
    overall = {method: float(average_precision_score(
        [row["label"] for row in rows], [row["scores"][method] for row in rows]))
        for method in METHODS}
    return area_results, overall


def benchmark(work, output, threads):
    from joblib import dump

    rows = [row for row in load_rows(work / "manifest.jsonl") if row["status"] == "eligible"]
    labels = np.array([row["label"] for row in rows])
    splits = np.array([row["split"] for row in rows])
    train, val, test = (splits == split for split in ("train", "validation", "test"))
    if any(np.unique(labels[mask]).size != 2 for mask in (train, val, test)):
        raise ValueError("Each split must have examples of both classes")
    if train.sum() < 64:
        raise ValueError("At least 64 training segments are needed for the matched PCA heads")
    before, after, feature_seconds = feature_cache(work, rows, threads)
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    variants = {key: np.array([np.mean([crop[key] for crop in row["crops"]]) for row in rows])
                for key in ("raw", "adjusted")}
    baseline_trials = {key: float(average_precision_score(labels[val], values[val]))
                       for key, values in variants.items()}
    baseline = max(baseline_trials, key=baseline_trials.get)
    scores = {"change": variants[baseline][test]}
    choices = {"change": {"selected": baseline, "validation_ap": baseline_trials}}
    with threadpool_limits(limits=threads):
        for name, features in (("post", after), ("paired", np.column_stack([before, after, after - before]))):
            scores[name], choices[name], reducer, head = fit_head(features, labels, train, val, test)
            dump({"reducer": reducer, "head": head, "encoder": WEIGHTS}, work / f"{name}.joblib")
    train_seconds = perf_counter() - start
    test_rows = [row for row in rows if row["split"] == "test"]
    for index, row in enumerate(test_rows):
        row["scores"] = {method: float(scores[method][index]) for method in METHODS}
    areas, overall = evaluate(test_rows)
    if not areas:
        raise ValueError("No held-out area had at least 20 eligible candidates")
    write_json(output / "metrics.json", {
        "budget": BUDGET, "areas": areas, "overall_average_precision": overall,
        "selection": choices, "encoder": WEIGHTS, "seed": SEED,
        "timings_seconds": {"feature_extraction": feature_seconds, "model_fitting": train_seconds},
    })
    shutil.copyfile(work / "split.json", output / "split.json")
    shutil.copyfile(work / "preprocessing.json", output / "preprocessing.json")
    shutil.copyfile(work / "manifest.jsonl", output / "manifest.jsonl")
    write_json(output / "predictions.json", test_rows)
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ["segment_id", "source_road_id", "tile_id", "group", "label"]
        fields = columns + [f"{method}_{key}" for method in METHODS for key in ("score", "rank")]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in test_rows:
            record = {key: row[key] for key in columns}
            for method in METHODS:
                record[f"{method}_score"] = row["scores"][method]
                record[f"{method}_rank"] = row.get("ranks", {}).get(method)
            writer.writerow(record)
    print(areas, flush=True)
