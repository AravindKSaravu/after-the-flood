"""Audit original holdout predictions and develop a road-focused ranking model."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from benchmark import BUDGET, SEED, WEIGHTS, fit_head
from dataset import load_rows, write_json
from road_features import extract

REFERENCE_FILES = ("split.json", "predictions.csv", "predictions.json", "metrics.json")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_reference(results):
    return {name: sha256(results / name) for name in REFERENCE_FILES}


def groups(rows):
    return {
        "both": [row for row in rows if max(row["ranks"]["post"], row["ranks"]["paired"]) <= BUDGET],
        "post_only": [row for row in rows if row["ranks"]["post"] <= BUDGET < row["ranks"]["paired"]],
        "paired_only": [row for row in rows if row["ranks"]["paired"] <= BUDGET < row["ranks"]["post"]],
        "neither": [row for row in rows if min(row["ranks"]["post"], row["ranks"]["paired"]) > BUDGET],
    }


def crop_stats(row):
    raw = np.mean([crop["raw"] for crop in row["crops"]])
    adjusted = np.mean([crop["adjusted"] for crop in row["crops"]])
    return {"crops": len(row["crops"]), "raw_change": float(raw),
            "offset_adjusted_change": float(adjusted), "raw_minus_adjusted": float(raw - adjusted)}


def contact_sheet(rows, name, output, evidence):
    width, height = 990, 65 + 258 * len(rows)
    canvas = Image.new("RGB", (width, height), "#172323")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=20)
    body = ImageFont.load_default(size=15)
    draw.text((18, 14), name, font=heading, fill="#f7e6a4")
    for index, row in enumerate(rows):
        y = 60 + index * 258
        label = "Flooded" if row["label"] else "Unflooded"
        draw.text((18, y), f"{row['source_road_id']}  |  tile {row['tile_id']}  |  {label}  |  "
                  f"Post #{row['ranks']['post']}  ·  Paired #{row['ranks']['paired']}",
                  font=body, fill="white")
        crops = row["crops"]
        central = crops[len(crops) // 2]
        peak = max(crops, key=lambda crop: crop["adjusted"])
        choices = [("Middle crop", central)]
        if peak is not central:
            choices.append(("Largest corridor change", peak))
        for choice, (caption, crop) in enumerate(choices):
            left = 18 + choice * 485
            draw.text((left, y + 23), f"{caption}  ·  {len(crops)} crop(s) in road score",
                      font=body, fill="#b9cbc6")
            for time_index, filename in enumerate(crop["evidence"]):
                x = left + time_index * 229
                draw.text((x, y + 45), ("Before", "After")[time_index], font=body, fill="white")
                with Image.open(evidence / filename) as image:
                    canvas.paste(image.resize((186, 186), Image.Resampling.NEAREST), (x, y + 65))
    canvas.save(output)


def black_fill_fraction(row, crops_dir):
    fractions = []
    for crop in row["crops"]:
        with Image.open(crops_dir / crop["images"][0]) as before:
            before_black = np.all(np.asarray(before) == 0, axis=2)
        with Image.open(crops_dir / crop["images"][1]) as after:
            after_black = np.all(np.asarray(after) == 0, axis=2)
        fractions.append(float((after_black & ~before_black).mean()))
    return max(fractions)


def resolution_ratios(data, rows):
    ratios = {}
    for row in rows:
        tile = row["tile_id"]
        if tile not in ratios:
            with rasterio.open(data / row["pre"]) as before, rasterio.open(data / row["post"]) as after:
                ratios[tile] = round(after.res[0] / before.res[0], 2)
    return ratios


def diagnose(data, results, work, output):
    rows = json.loads((results / "predictions.json").read_text(encoding="utf-8"))
    partitions = groups(rows)
    ratios = resolution_ratios(data, rows)
    summary = {}
    for group, candidates in partitions.items():
        summary[group] = {
            "segments": len(candidates), "flooded": sum(row["label"] for row in candidates),
            "unflooded": sum(not row["label"] for row in candidates),
            "tiles": dict(sorted(Counter(row["tile_id"] for row in candidates).items())),
        }
    keys = ["segment_id", "source_road_id", "tile_id", "label"]
    records = []
    crops_dir = work / "crops"
    for group, candidates in partitions.items():
        for row in sorted(candidates, key=lambda item: min(item["ranks"]["post"], item["ranks"]["paired"])):
            records.append({
                **{key: row[key] for key in keys}, "shortlist": group,
                "post_rank": row["ranks"]["post"], "paired_rank": row["ranks"]["paired"],
                "paired_rank_improvement": row["ranks"]["post"] - row["ranks"]["paired"],
                "native_post_to_pre_pixel_ratio": ratios[row["tile_id"]],
                "max_post_only_black_fraction": black_fill_fraction(row, crops_dir),
                **crop_stats(row),
            })
    for name, counts in summary.items():
        subset = [row for row in records if row["shortlist"] == name]
        counts["segments_with_at_least_5_percent_post_only_black_in_any_crop"] = sum(
            row["max_post_only_black_fraction"] >= .05 for row in subset)
        counts["native_resolution_ratio_counts"] = dict(Counter(
            str(row["native_post_to_pre_pixel_ratio"]) for row in subset))
    with (output / "rank_diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    cohorts = {
        "paired_misses": sorted([row for row in partitions["post_only"] if row["label"]],
                                key=lambda row: row["ranks"]["post"])[:4],
        "paired_false_positives": sorted([row for row in partitions["paired_only"] if not row["label"]],
                                         key=lambda row: row["ranks"]["paired"])[:4],
        "paired_gains": sorted([row for row in partitions["paired_only"] if row["label"]],
                               key=lambda row: row["ranks"]["paired"])[:4],
    }
    titles = {"paired_misses": "Flooded roads displaced from the paired shortlist",
              "paired_false_positives": "Unflooded roads added by the paired shortlist",
              "paired_gains": "Flooded roads added by the paired shortlist"}
    for name, selected in cohorts.items():
        if selected:
            contact_sheet(selected, titles[name], output / f"{name}.png", work / "evidence")
    by_class = {}
    for label in (0, 1):
        members = [row for row in records if row["label"] == label]
        gain = [row["paired_rank_improvement"] for row in members]
        by_class[str(label)] = {
            "median_rank_gain": float(np.median(gain)),
            "improved_count": sum(value > 0 for value in gain),
            "worsened_count": sum(value < 0 for value in gain),
            "spearman_rank_gain": {
                key: float(spearmanr(gain, [row[key] for row in members]).statistic)
                for key in ("crops", "offset_adjusted_change", "raw_minus_adjusted")
            },
        }
    write_json(output / "holdout_audit.json", {
        "reference_sha256": frozen_reference(results), "groups": summary,
        "by_label": by_class,
        "examples": {name: [{**{key: row[key] for key in keys}, "ranks": row["ranks"]}
                            for row in selected] for name, selected in cohorts.items()},
    })
    print("Frozen shortlist audit:", {key: (item["flooded"], item["unflooded"])
                                     for key, item in summary.items()}, flush=True)


def train_transform(values, train, components=None):
    steps = [StandardScaler()] if components is None else [
        PCA(n_components=components, svd_solver="randomized", random_state=SEED), StandardScaler()
    ]
    transformer = make_pipeline(*steps).fit(values[train])
    return transformer.transform(values), transformer


def score(labels, values, ids, budget=BUDGET):
    order = np.lexsort((ids, -values))
    hits = int(labels[order[:budget]].sum())
    return {"flooded_found": hits, "precision": hits / budget, "recall": hits / int(labels.sum()),
            "average_precision": float(average_precision_score(labels, values))}


def geographic_breakdown(rows, labels, scores, ids):
    # Two longitudinal strips within the original validation group. Diagnostic only.
    x = np.array([int(row["tile_id"].split("_")[1]) for row in rows])
    cut = np.median(np.unique(x))
    results = {}
    for name, keep in (("central-west", x <= cut), ("central-east", x > cut)):
        if keep.sum() >= BUDGET and labels[keep].sum() > 0:
            results[name] = {"eligible": int(keep.sum()), "flooded": int(labels[keep].sum()),
                             **score(labels[keep], scores[keep], ids[keep])}
    return results


def development_rows(work):
    manifest = work / "manifest.jsonl"
    eligible = [row for row in load_rows(manifest) if row["status"] == "eligible"]
    keep = [index for index, row in enumerate(eligible) if row["split"] in {"train", "validation"}]
    with np.load(work / "embeddings.npz") as cache:
        if cache["manifest"].item() != sha256(manifest) or cache["weights"].item() != WEIGHTS:
            raise ValueError("Original embedding cache does not match the manifest and encoder")
        return [eligible[index] for index in keep], cache["before"][keep], cache["after"][keep]


def score_features(model, features):
    """Apply a saved head to aligned segment feature blocks with the saved train transforms."""
    blocks = [transformer.transform(features[name]) * weight
              for name, transformer, weight in model["blocks"]]
    return model["head"].decision_function(np.column_stack(blocks))


def develop(data, work, output, threads):
    from joblib import dump

    rows, before, after = development_rows(work)
    train = np.array([row["split"] == "train" for row in rows])
    validation = ~train
    ids = np.array([row["segment_id"] for row in rows])
    labels = np.array([row["label"] for row in rows])
    validation_rows = [row for row in rows if row["split"] == "validation"]
    ratio_by_tile = resolution_ratios(data, rows)
    ratio = np.array([ratio_by_tile[row["tile_id"]] for row in rows])
    matching = train & np.isin(ratio, np.unique(ratio[validation]))
    cache_dir = work / "followup"
    cache_dir.mkdir(exist_ok=True)
    near, pixels, extraction_seconds, _ = extract(data, work, cache_dir, rows, threads)
    matched_near, matched_pixels, matched_seconds, no_coverage = extract(
        data, work, cache_dir, rows, threads, harmonize=True)

    models = {}
    scores = {}
    settings = {}
    with threadpool_limits(limits=threads):
        for name, features in (("original_post", after),
                               ("original_paired", np.column_stack((before, after, after - before)))):
            values, config, reducer, head = fit_head(features, labels, train, validation, validation)
            scores[name] = values
            settings[name] = config
            models[name] = {"head": head, "blocks": [(name, reducer, 1.)]}

        feature_blocks = {
            "after": (after, 64),
            "road_after": (near[:, 1], 32),
            "road_rgb_after": (pixels[:, :12], None),
            "global_delta": (after - before, 24),
            "road_delta": (near[:, 1] - near[:, 0], 24),
            "road_rgb_change": (pixels[:, 12:], None),
            "matched_road_delta": (matched_near[:, 1] - matched_near[:, 0], 24),
            "matched_road_rgb_change": (matched_pixels[:, 12:], None),
        }
        fitted = {name: train_transform(block, train, components)
                  for name, (block, components) in feature_blocks.items()}
        global_after = [("after", 1.)]
        focused_after = global_after + [("road_after", .5), ("road_rgb_after", .5)]
        designs = {
            "post_road_focused": focused_after,
            "paired_global_residual": global_after + [("global_delta", .25)],
            "paired_road_residual": focused_after + [("road_delta", .25), ("road_rgb_change", .25)],
            "paired_matched_resolution": focused_after + [("matched_road_delta", .25),
                                                           ("matched_road_rgb_change", .25)],
            "paired_road_residual_stronger": focused_after + [("road_delta", .5), ("road_rgb_change", .5)],
        }
        if matching.sum() >= 64 and np.unique(labels[matching]).size == 2 and matching.sum() < train.sum():
            designs["post_same_resolution_regime"] = global_after
            designs["paired_same_resolution_regime"] = designs["paired_matched_resolution"]
        for name, blocks in designs.items():
            fit = matching if name.endswith("_same_resolution_regime") else train
            transforms = fitted
            if fit is matching:
                transforms = {block: train_transform(feature_blocks[block][0], fit, feature_blocks[block][1]) for block, _ in blocks}
            values = np.column_stack([transforms[block][0] * weight for block, weight in blocks])
            head = LogisticRegression(C=.1, max_iter=2000, random_state=SEED).fit(values[fit], labels[fit])
            settings[name] = {"C": .1, "branch_weights": dict(blocks),
                              "fitting_roads": int(fit.sum())}
            models[name] = {"head": head, "blocks": [(block, transforms[block][1], weight)
                                                      for block, weight in blocks]}
            scores[name] = score_features(models[name],
                                          {block: feature_blocks[block][0][validation] for block, _ in blocks})
    report = {}
    for name, values in scores.items():
        report[name] = {**score(labels[validation], values, ids[validation]),
                        "geographic_breakdown": geographic_breakdown(
                            validation_rows, labels[validation], values, ids[validation]),
                        "settings": settings[name]}
    best = max(report, key=lambda name: (report[name]["flooded_found"], report[name]["average_precision"]))
    best_paired = max((name for name in report if "paired" in name),
                      key=lambda name: (report[name]["flooded_found"], report[name]["average_precision"]))
    dump({"encoder": WEIGHTS, "selected": best, "selected_paired": best_paired,
          "models": {name: models[name] for name in {best, best_paired}}}, cache_dir / "development_heads.joblib")
    write_json(output / "development_metrics.json", {
        "selection": "Validation flooded found at 20, then validation average precision",
        "train": {"eligible": int(train.sum()), "flooded": int(labels[train].sum())},
        "native_resolution_regimes": {split: dict(Counter(str(value) for value in ratio[mask]))
                                      for split, mask in (("train", train), ("validation", validation))},
        "validation": {"eligible": int(validation.sum()), "flooded": int(labels[validation].sum())},
        "selected": best, "selected_paired": best_paired, "methods": report,
        "roads_with_no_matched_temporal_coverage": no_coverage,
        "road_feature_extraction_seconds": {"original_grid": extraction_seconds,
                                            "matched_resolution": matched_seconds},
    })
    with (output / "development_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["segment_id", "source_road_id", "tile_id", "label"]
        writer = csv.writer(stream)
        writer.writerow(fields + list(scores))
        for index, row in enumerate(validation_rows):
            writer.writerow([row[key] for key in fields] + [values[index] for values in scores.values()])
    print("Validation comparison:", {name: (m["flooded_found"], round(m["average_precision"], 3))
                                     for name, m in report.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("diagnose", "develop", "all"))
    parser.add_argument("--data", type=Path, default=Path("data/Germany"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/followup"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.resolve() == args.results.resolve():
        parser.error("Choose a separate output directory for the follow-up")
    args.output.mkdir(parents=True, exist_ok=True)
    original = frozen_reference(args.results)
    try:
        if args.stage in {"all", "diagnose"}:
            diagnose(args.data, args.results, args.work, args.output)
        if args.stage in {"all", "develop"}:
            develop(args.data, args.work, args.output, args.threads)
    finally:
        if frozen_reference(args.results) != original:
            raise RuntimeError("Frozen reference files changed")


if __name__ == "__main__":
    main()
