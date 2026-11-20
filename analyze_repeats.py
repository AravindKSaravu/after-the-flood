"""Compare repeated post-event runs, matched frozen controls, and optional auxiliary training."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from finetune import RoadModel
from sklearn.metrics import average_precision_score

from followup import sha256


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def analyze():
    reference = json.loads(Path("work/experiment-reference.json").read_text())
    if any(sha256(Path(name)) != digest for name, digest in reference.items()):
        raise ValueError("An existing result changed")
    baseline = read_csv(Path("results/followup/development_predictions.csv"))
    baseline_by_id = {row["segment_id"]: row for row in baseline}
    candidates = [Path("work/finetune/rutgers/1356620-post")]
    candidates.extend(sorted(Path("work/repeats").glob("*-tuned-*")))
    candidates.extend(sorted(Path("work/repeats").glob("*-frozen-*")))
    expanded = sorted(Path("work/expanded").glob("*-floodnet"))
    candidates.extend(expanded)
    if len(candidates) < 6:
        raise ValueError("Expected all three seeds and their three matched frozen controls")
    output = Path("results/data_experiments")
    output.mkdir(exist_ok=True)
    runs, groups = [], defaultdict(list)
    pretrained = RoadModel(False).encoder.state_dict()
    expected_manifest = sha256(Path("work/ilab-transfer/manifest.jsonl"))
    for run in candidates:
        config = json.loads((run / "config.json").read_text())
        history = json.loads((run / "history.json").read_text())
        prediction = read_csv(run / "validation_predictions.csv")
        if config["manifest_sha256"] != expected_manifest or config["method"] != "post":
            raise ValueError(f"Unexpected run {run}")
        if len(prediction) != len(baseline) or {row["segment_id"] for row in prediction} != set(baseline_by_id):
            raise ValueError(f"Different validation candidates in {run}")
        for row in prediction:
            if int(row["label"]) != int(baseline_by_id[row["segment_id"]]["label"]):
                raise ValueError("Validation label mismatch")
        ordered = sorted(prediction, key=lambda row: (-float(row["score"]), row["segment_id"]))
        found = sum(int(row["label"]) for row in ordered[:20])
        ap = float(average_precision_score([int(row["label"]) for row in prediction],
                                           [float(row["score"]) for row in prediction]))
        best = max(history, key=lambda row: (row["found"], row["average_precision"]))
        if found != best["found"] or abs(ap - best["average_precision"]) > 1e-12:
            raise ValueError("Saved validation predictions disagree with selected epoch")
        group = "floodnet_then_finetune" if config.get("aux_work") else (
            "frozen_control" if config.get("freeze_encoder", False) else "finetuned")
        result = {"run": run.name, "group": group, "seed": config["seed"],
                  "best_epoch": best["epoch"], "epochs_run": len(history),
                  "found": found, "precision_at_20": found / 20, "average_precision": ap,
                  "input_sha256": {name: sha256(run / name) for name in
                      ("config.json", "history.json", "validation_predictions.csv", "best.pt")}}
        runs.append(result)
        groups[group].append(result)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["epoch"] != best["epoch"] or checkpoint["config"] != config:
            raise ValueError("Checkpoint metadata differ from archived run")
        changed = [key for key, value in pretrained.items()
                   if not torch.equal(value, checkpoint["model"]["encoder." + key])]
        if config.get("freeze_encoder", False) and changed:
            raise ValueError("A frozen control changed encoder state")
        if not config.get("freeze_encoder", False) and not changed:
            raise ValueError("A fine-tuned encoder did not change")
        result["changed_encoder_state_tensors"] = len(changed)
        target = output / run.name
        target.mkdir(exist_ok=True)
        for name in ("config.json", "history.json", "validation_predictions.csv"):
            shutil.copyfile(run / name, target / name)
        if (run / "auxiliary.json").exists():
            shutil.copyfile(run / "auxiliary.json", target / "auxiliary.json")
    summary = {}
    for group, values in groups.items():
        if group != "floodnet_then_finetune" and sorted(row["seed"] for row in values) != [2026, 2027, 2028]:
            raise ValueError("Missing or duplicated seeds")
        summary[group] = {
            "runs": len(values),
            "mean_found": float(np.mean([row["found"] for row in values])),
            "min_found": min(row["found"] for row in values),
            "max_found": max(row["found"] for row in values),
            "mean_precision_at_20": float(np.mean([row["precision_at_20"] for row in values])),
            "std_precision_at_20": float(np.std([row["precision_at_20"] for row in values], ddof=1))
                if len(values) > 1 else None,
            "mean_average_precision": float(np.mean([row["average_precision"] for row in values])),
        }
    seed_gains = []
    for seed in (2026, 2027, 2028):
        tuned = next(row for row in groups["finetuned"] if row["seed"] == seed)
        frozen = next(row for row in groups["frozen_control"] if row["seed"] == seed)
        seed_gains.append({"seed": seed, "additional_found": tuned["found"] - frozen["found"],
                           "ap_difference": tuned["average_precision"] - frozen["average_precision"]})
    if Path("work/expanded/FloodNet-provenance.json").exists():
        shutil.copyfile("work/expanded/FloodNet-provenance.json", output / "FloodNet-provenance.json")
    (output / "comparison.json").write_text(json.dumps({
        "scope": "Same Germany validation candidates, selected checkpoints",
        "eligible": len(baseline), "flooded": sum(int(row["label"]) for row in baseline),
        "runs": runs, "groups": summary, "tuned_minus_frozen_by_seed": seed_gains,
        "existing_result_files_verified": len(reference),
    }, indent=2), encoding="utf-8")
    if any(sha256(Path(name)) != digest for name, digest in reference.items()):
        raise ValueError("An existing result changed during analysis")
    print(json.dumps({"groups": summary, "seed_gains": seed_gains,
                      "runs": [{key: row[key] for key in ("group", "seed", "found", "average_precision")} for row in runs]},
                     indent=2), flush=True)


if __name__ == "__main__":
    analyze()
