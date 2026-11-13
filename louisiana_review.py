"""Recreate evidence for the symmetric difference of the saved Louisiana shortlists."""
import csv
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from dataset import extract_road, metric_transforms, road_records, tile_images, write_json
from followup import frozen_reference, sha256
from louisiana_test import DATASET, EPSG, inventory, materialize

RESULTS = Path("results")
LOUISIANA = RESULTS / "louisiana"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def evaluation_hashes():
    return {
        "germany": frozen_reference(RESULTS),
        "louisiana": {name: sha256(LOUISIANA / name) for name in
                      ("metrics.json", "protocol.json", "predictions.csv",
                       "top20_original_post.csv", "top20_revised_paired.csv")},
    }


def review():
    frozen = evaluation_hashes()
    post = read_csv(LOUISIANA / "top20_original_post.csv")
    paired = read_csv(LOUISIANA / "top20_revised_paired.csv")
    post_ids = {row["segment_id"] for row in post}
    paired_ids = {row["segment_id"] for row in paired}
    cohorts = {"paired_only": [row for row in paired if row["segment_id"] not in post_ids],
               "post_only": [row for row in post if row["segment_id"] not in paired_ids]}
    targets = {row["segment_id"]: row for rows in cohorts.values() for row in rows}
    tile_ids = {row["tile_id"] for row in targets.values()}
    metric = metric_transforms(EPSG)
    output = LOUISIANA / "review"
    output.mkdir(exist_ok=True)
    work = Path("work/louisiana")
    try:
        with TemporaryDirectory(dir=work) as scratch:
            root = Path(scratch)
            crops = root / "crops"
            crops.mkdir()
            path = Path("data") / f"{DATASET}.tar.gz"
            with tarfile.open(path, "r:gz") as archive:
                members = {member.name: member for member in archive.getmembers() if member.isfile()}
                tiles = [tile for tile in inventory(archive, members, root) if tile.id in tile_ids]
                records = road_records(tiles, root)
                found = set()
                for tile in tiles:
                    for path in (tile.pre, tile.post):
                        materialize(archive, members, root, path.relative_to(root).as_posix())
                    data = tile_images(tile)
                    for row in tile.roads:
                        sid = row["segment_id"]
                        if sid not in targets:
                            continue
                        row["qa"] = True
                        extract_road(row, data, crops, crops, metric)
                        saved = targets[sid]
                        if row["label"] != int(saved["label"]) or len(row["crops"]) != int(saved["crops"]):
                            raise ValueError(f"Reconstructed data disagree with saved evaluation: {sid}")
                        found.add(sid)
                if found != targets.keys():
                    raise ValueError("Some shortlist segments could not be reconstructed")
            by_id = {row["segment_id"]: row for row in records if row["segment_id"] in targets}
            panels = {}
            for key, rows in cohorts.items():
                for saved in rows:
                    sid = saved["segment_id"]
                    examples = by_id[sid]["crops"]
                    panels[sid] = [max(range(len(examples)), key=lambda index: examples[index]["adjusted"])]
                    if len(examples) > 1 and len(examples) // 2 not in panels[sid]:
                        panels[sid].insert(0, len(examples) // 2)
                contact_sheet(key, rows, by_id, panels, crops, output)
            write_json(output / "audit.json", {
                "evaluation_sha256": frozen, "shared_segments": len(post_ids & paired_ids),
                "shared_flooded": sum(int(row["label"]) for row in post if row["segment_id"] in paired_ids),
                "cohorts": cohorts, "illustrated_crop_indices_zero_based": panels,
            })
    finally:
        if evaluation_hashes() != frozen:
            raise RuntimeError("Frozen evaluation file changed")


def contact_sheet(key, rows, by_id, panels, crops, output):
    sheet = Image.new("RGB", (990, 50 + 257 * len(rows)), "#172323")
    draw = ImageDraw.Draw(sheet)
    title = "Only the revised paired model's top 20" if key == "paired_only" else "Only the original post-event model's top 20"
    draw.text((16, 12), title, font=ImageFont.load_default(size=23), fill="#f7e6a4")
    font = ImageFont.load_default(size=15)
    for index, row in enumerate(rows):
        top = 48 + index * 257
        sid = row["segment_id"]
        label = "Flooded" if row["label"] == "1" else "Unflooded"
        draw.text((16, top), f"{row['source_road_id']} | {row['tile_id']} | {label} | "
                  f"Post #{row['original_post_rank']} · Paired #{row['revised_paired_rank']}",
                  font=font, fill="white")
        examples = by_id[sid]["crops"]
        for column, crop_index in enumerate(panels[sid]):
            x = 16 + column * 485
            peak = column == len(panels[sid]) - 1
            caption = "Largest adjusted corridor change" if peak else "Middle crop"
            draw.text((x, top + 22), f"{caption} · crop {crop_index + 1}/{len(examples)}",
                      font=font, fill="#b9cbc6")
            for date, filename in enumerate(examples[crop_index]["evidence"]):
                left = x + date * 229
                draw.text((left, top + 44), ("Before", "After")[date], font=font, fill="white")
                with Image.open(crops / filename) as image:
                    sheet.paste(image.resize((186, 186), Image.Resampling.NEAREST), (left, top + 65))
    sheet.save(output / f"{key}.png")


if __name__ == "__main__":
    review()
