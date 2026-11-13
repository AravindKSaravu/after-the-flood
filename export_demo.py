"""Export a self-contained offline inspection interface and held-out evidence."""
import json
from pathlib import Path
import shutil

from PIL import Image

from benchmark import BUDGET, METHODS
from dataset import inventory, tile_images, write_json


def cases(rows):
    ordered = sorted(rows, key=lambda row: row["ranks"]["paired"])
    choices = {
        "paired_false_positive": next((row for row in ordered
                                       if not row["label"] and row["ranks"]["paired"] <= BUDGET), None),
        "paired_miss": next((row for row in ordered
                             if row["label"] and row["ranks"]["paired"] > BUDGET), None),
        "paired_only_hit_vs_post": next((row for row in ordered
                                        if row["label"] and row["ranks"]["paired"] <= BUDGET <
                                        row["ranks"]["post"]), None),
    }
    return {name: row for name, row in choices.items() if row is not None}


def export(root, work, output):
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    predictions = json.loads((output / "predictions.json").read_text(encoding="utf-8"))
    plan = json.loads((output / "split.json").read_text(encoding="utf-8"))
    area = max(metrics["areas"], key=lambda key: metrics["areas"][key]["eligible"])
    rows = [row for row in predictions if row["group"] == area]
    evidence = output / "evidence"
    evidence.mkdir(exist_ok=True)
    examples = {}
    for name, row in cases(rows).items():
        crop = row["crops"][len(row["crops"]) // 2]
        files = []
        for date, filename in zip(("before", "after"), crop["evidence"]):
            target = f"{name}_{date}.png"
            shutil.copyfile(work / "evidence" / filename, evidence / target)
            files.append(target)
        examples[name] = {key: row[key] for key in
                          ("segment_id", "source_road_id", "tile_id", "label", "ranks", "scores")}
        examples[name]["images"] = files
    write_json(evidence / "cases.json", examples)

    demo = output / "demo"
    assets = demo / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    tiles = {tile.id: tile for tile in inventory(root)}
    backdrop = []
    for item in plan["tiles"]:
        if item["group"] != area:
            continue
        tile = tiles[item["tile_id"]]
        _, after, valid, _, _ = tile_images(tile)
        after[:, ~valid] = 28
        image = Image.fromarray(after.transpose(1, 2, 0))
        image.thumbnail((360, 360), Image.Resampling.LANCZOS)
        name = f"tile_{tile.id}.jpg"
        image.save(assets / name, quality=85)
        backdrop.append({"bounds": item["bounds_wgs84"], "image": name})
    for row in rows:
        for crop in row["crops"]:
            for name in crop["evidence"]:
                shutil.copyfile(work / "evidence" / name, assets / name)
    payload = {
        "roads": [{**{key: row[key] for key in ("segment_id", "source_road_id", "tile_id",
                                                "geometry", "scores", "ranks", "label")},
                   "crops": [crop["evidence"] for crop in row["crops"]]} for row in rows],
        "tiles": backdrop, "methods": METHODS, "budget": BUDGET, "area": area,
        "metrics": metrics["areas"][area],
    }
    with (demo / "data.js").open("w", encoding="utf-8") as stream:
        stream.write("window.INSPECTION = ")
        json.dump(payload, stream, separators=(",", ":"), allow_nan=False)
        stream.write(";\n")
    shutil.copyfile(Path(__file__).with_name("demo.html"), demo / "index.html")
    print(f"Offline demo: {demo / 'index.html'}", flush=True)
