"""Compare Rutgers GPU checkpoints with frozen development baselines."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from sklearn.metrics import average_precision_score

from dataset import load_rows, write_json
from followup import sha256
from louisiana_review import evaluation_hashes

LABELS = {
    "original_post": "Original frozen post-event",
    "original_paired": "Original frozen paired",
    "paired_matched_resolution": "Revised frozen paired",
    "gpu_post": "Fine-tuned post-event",
    "gpu_paired": "Fine-tuned paired",
}


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(rows, key):
    ordered = sorted(rows, key=lambda row: (-float(row[key]), row["segment_id"]))
    positives = sum(int(row["label"]) for row in rows)
    found = sum(int(row["label"]) for row in ordered[:20])
    return {
        "eligible": len(rows), "flooded": positives, "found": found,
        "precision_at_20": found / 20, "recall_at_20": found / positives,
        "average_precision": float(average_precision_score(
            [int(row["label"]) for row in rows], [float(row[key]) for row in rows])),
        "top20": [row["segment_id"] for row in ordered[:20]],
    }


def compare(rows, old, new):
    old_top = set(metrics(rows, old)["top20"])
    new_top = set(metrics(rows, new)["top20"])
    return {
        "shared": len(old_top & new_top),
        "added": [{key: row[key] for key in ("segment_id", "source_road_id", "tile_id", "label")}
                  for row in rows if row["segment_id"] in new_top - old_top],
        "dropped": [{key: row[key] for key in ("segment_id", "source_road_id", "tile_id", "label")}
                    for row in rows if row["segment_id"] in old_top - new_top],
    }


def analyze(source, output, verify):
    expected = json.loads(Path("results/louisiana/review/audit.json").read_text())["evaluation_sha256"]
    frozen = evaluation_hashes()
    if frozen != expected:
        raise ValueError("Published evaluations disagree with original frozen audit")
    output.mkdir(parents=True, exist_ok=True)
    baseline_path = Path("results/followup/development_predictions.csv")
    rows = csv_rows(baseline_path)
    reference = {row["segment_id"]: row for row in rows}
    development = [row for row in load_rows(Path("work/manifest.jsonl"))
                   if row["status"] == "eligible" and row["split"] in {"train", "validation"}]
    val = [row for row in development if row["split"] == "validation"]
    if set(reference) != {row["segment_id"] for row in val}:
        raise ValueError("Different validation candidates")
    expected_manifest_hash = sha256(Path("work/ilab-transfer/manifest.jsonl"))
    summaries = {}
    fingerprints = {"baseline_predictions": sha256(baseline_path)}
    for method in ("post", "paired"):
        run = source / f"1356620-{method}"
        config = json.loads((run / "config.json").read_text())
        history = json.loads((run / "history.json").read_text())
        predictions = csv_rows(run / "validation_predictions.csv")
        if (config["manifest_sha256"] != expected_manifest_hash or config["method"] != method or
                config["train_roads"] != 385 or config["validation_roads"] != 207):
            raise ValueError(f"Unexpected GPU run configuration for {method}")
        if len(predictions) != len(reference) or {row["segment_id"] for row in predictions} != set(reference):
            raise ValueError("GPU prediction IDs differ or repeat")
        best = max(history, key=lambda row: (row["found"], row["average_precision"]))
        measured = metrics(predictions, "score")
        if measured["found"] != best["found"] or abs(measured["average_precision"] - best["average_precision"]) > 1e-12:
            raise ValueError("Saved predictions disagree with best epoch")
        for row in predictions:
            destination = reference[row["segment_id"]]
            if int(destination["label"]) != int(row["label"]):
                raise ValueError("Validation label mismatch")
            destination[f"gpu_{method}"] = row["score"]
        for name in ("config.json", "history.json", "validation_predictions.csv", "best.pt"):
            fingerprints[f"{method}/{name}"] = sha256(run / name)
            if name != "best.pt":
                target = output / f"gpu_{method}"
                target.mkdir(exist_ok=True)
                shutil.copyfile(run / name, target / name)
        summaries[method] = {"best_epoch": best["epoch"], "epochs_run": len(history),
                             "history": history, "config": config}
        if verify:
            summaries[method]["checkpoint_verification"] = verify_checkpoint(
                run, method, config, best, val, measured)
    comparison = {name: metrics(rows, name) for name in LABELS}
    areas = {}
    x = np.array([int(row["tile_id"].split("_")[1]) for row in rows])
    cut = float(np.median(np.unique(x)))
    for area, subset in (("central-west", [row for row, value in zip(rows, x) if value <= cut]),
                         ("central-east", [row for row, value in zip(rows, x) if value > cut])):
        areas[area] = {name: metrics(subset, name) for name in LABELS}
    combined = output / "validation_comparison.csv"
    with combined.open("w", newline="", encoding="utf-8") as stream:
        columns = ["segment_id", "source_road_id", "tile_id", "label", *LABELS]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "scope": "Germany validation only; selected checkpoints; one seed",
        "methods": comparison, "gpu_runs": summaries, "geographic_breakdown": areas,
        "post_shortlist_changes": compare(rows, "original_post", "gpu_post"),
        "paired_shortlist_changes": compare(rows, "paired_matched_resolution", "gpu_paired"),
        "input_sha256": fingerprints, "frozen_evaluations_sha256": frozen,
    }
    write_json(output / "analysis.json", report)
    if evaluation_hashes() != frozen:
        raise ValueError("A published evaluation changed during analysis")
    for name, values in comparison.items():
        print(name, {key: value for key, value in values.items() if key != "top20"}, flush=True)
    print("GPU epochs:", {key: run["best_epoch"] for key, run in summaries.items()}, flush=True)
    print("Frozen evaluation hashes verified.", flush=True)


def verify_checkpoint(run, method, config, best, val, saved):
    import torch
    from torch.utils.data import DataLoader
    from finetune import RoadModel, Roads, validate

    torch.set_num_threads(4)
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != best["epoch"] or checkpoint["config"] != config:
        raise ValueError("Checkpoint configuration mismatch")
    model = RoadModel(method == "paired", pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    expanded = [{**row, "crop": crop} for row in val for crop in row["crops"]]
    loader = DataLoader(Roads(Path("work"), expanded, False), batch_size=32, num_workers=0)
    measured, predictions = validate(model, loader, torch.device("cpu"))
    if measured["found"] != saved["found"]:
        raise ValueError(f"Reloaded checkpoint metrics disagree: {measured} vs {saved}")
    original = {row["segment_id"]: float(row["score"]) for row in csv_rows(run / "validation_predictions.csv")}
    difference = max(abs(row["score"] - original[row["segment_id"]]) for row in predictions)
    correlation = float(np.corrcoef([row["score"] for row in predictions],
                                     [original[row["segment_id"]] for row in predictions])[0, 1])
    if correlation < .999:
        raise ValueError(f"Reloaded score correlation is too low: {correlation}")
    top_overlap = len(set(row["segment_id"] for row in predictions[:20]) & set(saved["top20"]))
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"found": measured["found"], "average_precision": measured["average_precision"],
            "max_absolute_score_difference_gpu_to_cpu": difference,
            "score_correlation_gpu_to_cpu": correlation,
            "ap_difference_cpu_minus_saved_gpu": measured["average_precision"] - saved["average_precision"],
            "top20_segment_overlap": top_overlap,
            "parameters": total, "trainable_parameters": trainable}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("work/finetune/rutgers"))
    parser.add_argument("--output", type=Path, default=Path("results/gpu_analysis"))
    parser.add_argument("--verify-checkpoints", action="store_true")
    args = parser.parse_args()
    analyze(args.source, args.output, args.verify_checkpoints)
