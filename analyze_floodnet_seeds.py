"""Compare the three fixed FloodNet-assisted seeds on frozen Germany validation roads."""
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from followup import sha256


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(rows):
    ranked = sorted(rows, key=lambda row: (-float(row["score"]), row["segment_id"]))
    flooded = sum(int(row["label"]) for row in ranked[:20])
    return {
        "found": flooded, "precision_at_20": flooded / 20,
        "average_precision": float(average_precision_score(
            [int(row["label"]) for row in rows], [float(row["score"]) for row in rows])),
        "top20": [row["segment_id"] for row in ranked[:20]],
    }


def analyze():
    frozen = json.loads(Path("work/floodnet-repeat-reference.json").read_text())
    for name, digest in frozen.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Existing result changed: {name}")
    seeds = [Path("work/expanded/1356821-floodnet")]
    seeds.extend(sorted(Path("work/expanded_repeats").glob("*-floodnet-*")))
    if len(seeds) != 3:
        raise ValueError(f"Expected three FloodNet runs, found {len(seeds)}")
    output = Path("results/floodnet_repeats")
    output.mkdir(exist_ok=True)
    baseline = read_csv(Path("results/followup/development_predictions.csv"))
    original = {row["segment_id"]: row for row in baseline}
    original_comparison = json.loads(Path("results/data_experiments/comparison.json").read_text())
    old = {row["seed"]: row for row in original_comparison["runs"] if row["group"] == "finetuned"}
    expected_aux = json.loads(Path("work/expanded/1356821-floodnet/auxiliary.json").read_text())
    rows = []
    reference = json.loads((seeds[0] / "config.json").read_text())
    for path in seeds:
        config = json.loads((path / "config.json").read_text())
        history = json.loads((path / "history.json").read_text())
        auxiliary = json.loads((path / "auxiliary.json").read_text())
        prediction = read_csv(path / "validation_predictions.csv")
        seed = config["seed"]
        if seed not in old or config["method"] != "post" or config.get("freeze_encoder"):
            raise ValueError("Unexpected experiment configuration")
        for key in ("epochs", "patience", "batch_size", "workers", "aux_epochs",
                    "manifest_sha256", "train_roads", "validation_roads", "aux_work", "torch"):
            if config.get(key) != reference.get(key):
                raise ValueError(f"Training setting differs: {key}")
        for key in ("manifest_sha256", "patches", "source_images"):
            if auxiliary[key] != expected_aux[key]:
                raise ValueError(f"Different auxiliary data: {key}")
        if len(prediction) != len(original) or {row["segment_id"] for row in prediction} != set(original):
            raise ValueError("Different validation candidate set")
        for row in prediction:
            if int(row["label"]) != int(original[row["segment_id"]]["label"]):
                raise ValueError("Different validation labels")
        measured = evaluate(prediction)
        best = max(history, key=lambda row: (row["found"], row["average_precision"]))
        if measured["found"] != best["found"] or abs(measured["average_precision"] - best["average_precision"]) > 1e-12:
            raise ValueError("Saved scores disagree with checkpoint-selection history")
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["epoch"] != best["epoch"] or checkpoint["config"] != config:
            raise ValueError("Checkpoint metadata mismatch")
        result = {"seed": seed, "run": path.name, "best_epoch": best["epoch"],
                  "epochs_run": len(history), **measured,
                  "Germany_only_same_seed": {
                      "found": old[seed]["found"], "precision_at_20": old[seed]["precision_at_20"],
                      "average_precision": old[seed]["average_precision"]},
                  "additional_flooded_found": measured["found"] - old[seed]["found"],
                  "source_sha256": {name: sha256(path / name) for name in
                       ("config.json", "history.json", "auxiliary.json", "validation_predictions.csv", "best.pt")}}
        metadata = {row["segment_id"]: row for row in baseline}
        geography = {}
        cut = float(np.median(np.unique([int(row["tile_id"].split("_")[1]) for row in baseline])))
        for area, west in (("central-west", True), ("central-east", False)):
            subset = [row for row in prediction
                      if (int(metadata[row["segment_id"]]["tile_id"].split("_")[1]) <= cut) == west]
            area_result = evaluate(subset)
            geography[area] = {key: value for key, value in area_result.items() if key != "top20"}
            geography[area]["eligible"] = len(subset)
            geography[area]["flooded"] = sum(int(row["label"]) for row in subset)
        result["geographic_breakdown"] = geography
        rows.append(result)
        target = output / path.name
        target.mkdir(exist_ok=True)
        for name in ("config.json", "history.json", "auxiliary.json", "validation_predictions.csv"):
            shutil.copyfile(path / name, target / name)
    rows.sort(key=lambda row: row["seed"])
    if [row["seed"] for row in rows] != [2026, 2027, 2028]:
        raise ValueError("Missing or repeated seeds")
    summary = {
        "scope": "Selected Germany validation checkpoints, same 207 roads and 43 flood labels",
        "seeds": rows,
        "mean_precision_at_20": float(np.mean([row["precision_at_20"] for row in rows])),
        "std_precision_at_20": float(np.std([row["precision_at_20"] for row in rows], ddof=1)),
        "min_precision_at_20": min(row["precision_at_20"] for row in rows),
        "max_precision_at_20": max(row["precision_at_20"] for row in rows),
        "mean_average_precision": float(np.mean([row["average_precision"] for row in rows])),
        "mean_additional_flooded_found": float(np.mean([row["additional_flooded_found"] for row in rows])),
        "existing_result_files_verified": len(frozen),
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    for name, digest in frozen.items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Existing result changed during analysis: {name}")


if __name__ == "__main__":
    analyze()
