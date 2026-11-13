"""Build the frozen geographic split and aligned SpaceNet 8 road examples."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from shapely.geometry import box, mapping, shape
from shapely.ops import transform
from shapely.strtree import STRtree

MAPPING = "Germany_Training_Public_label_image_mapping.csv"
SIZE = 128
STEP_METERS = 25
CORRIDOR_METERS = 4
def metric_transforms(epsg):
    return (Transformer.from_crs(4326, epsg, always_xy=True).transform,
            Transformer.from_crs(epsg, 4326, always_xy=True).transform)


TO_METERS, TO_WGS84 = metric_transforms(32632)


@dataclass
class Tile:
    id: str
    pre: Path
    post: Path
    labels: Path
    footprint: object
    group: str = ""
    split: str = "excluded"
    roads: list = field(default_factory=list)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def load_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def inventory(root):
    tiles = []
    with (root / MAPPING).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pre = root / "PRE-event" / row["pre-event image"].strip()
            post_name = next((row[key].strip() for key in
                              ("post-event image 1", "post-event image 2") if row[key].strip()), "")
            if not post_name:
                raise ValueError(f"No mapped post-event raster for {pre.name}")
            post = root / "POST-event" / post_name
            labels = root / "annotations" / row["label"].strip()
            for path in (pre, post, labels):
                if not path.is_file():
                    raise FileNotFoundError(path)
            with rasterio.open(pre) as ds:
                perimeter = transform(Transformer.from_crs(ds.crs, 4326, always_xy=True).transform,
                                      box(*ds.bounds))
            tiles.append(Tile(labels.stem, pre, post, labels, perimeter))
    if len({tile.id for tile in tiles}) != len(tiles):
        raise ValueError("Duplicate tile IDs in source mapping")
    return sorted(tiles, key=lambda tile: tile.id)


def geographic_split(tiles):
    # Fixed longitude cuts at 46% and 74% of the mapped Germany extent.
    west = min(tile.footprint.bounds[0] for tile in tiles)
    east = max(tile.footprint.bounds[2] for tile in tiles)
    cuts = [west + (east - west) * fraction for fraction in (.46, .74)]
    for tile in tiles:
        left, _, right, _ = tile.footprint.bounds
        if right < cuts[0]:
            tile.group, tile.split = "germany-west", "train"
        elif cuts[0] < left and right < cuts[1]:
            tile.group, tile.split = "germany-central", "validation"
        elif cuts[1] < left:
            tile.group, tile.split = "germany-east", "test"
        else:
            tile.group = "boundary-buffer"
    footprints = [tile.footprint for tile in tiles]
    tree = STRtree(footprints)
    overlaps = []
    for index, tile in enumerate(tiles):
        for other_index in tree.query(tile.footprint, predicate="intersects"):
            if other_index <= index or tile.footprint.intersection(footprints[other_index]).area <= 1e-15:
                continue
            other = tiles[other_index]
            overlaps.append([tile.id, other.id])
            if tile.split != "excluded" and other.split != "excluded" and tile.split != other.split:
                raise ValueError(f"Cross-split imagery overlap: {tile.id}, {other.id}")
    return cuts, overlaps


def road_records(tiles, root):
    by_source = defaultdict(list)
    records = []
    for tile in tiles:
        annotation = json.loads(tile.labels.read_text(encoding="utf-8"))
        for index, feature in enumerate(annotation["features"]):
            props = feature["properties"]
            if props.get("highway") is None:
                continue
            geo = feature["geometry"]
            source_id = props.get("id") or props.get("@id")
            flood = props.get("flooded")
            label = int(flood in ("yes", 1, True))
            reason = "ready"
            if props.get("lanes") is None:
                reason = "official_missing_lanes"
            elif geo is None or geo["type"] not in ("LineString", "MultiLineString"):
                reason = "non_line_geometry"
            elif not source_id:
                reason = "missing_source_road_id"
            identifier = hashlib.sha256(f"{tile.id}/{index}/{source_id}".encode()).hexdigest()[:18]
            row = {
                "segment_id": identifier, "tile_id": tile.id, "feature_index": index,
                "source_road_id": source_id, "alternate_source_road_id": props.get("@id"),
                "source_pre_image_id": props.get("image_id"),
                "group": tile.group, "split": tile.split, "label": label, "raw_flooded": flood,
                "unexpected_flood_value": flood not in (None, "yes", "no", 0, 1, True, False),
                "pre": tile.pre.relative_to(root).as_posix(), "post": tile.post.relative_to(root).as_posix(),
                "annotation": tile.labels.relative_to(root).as_posix(),
                "status": reason, "geometry": geo, "crops": [],
            }
            records.append(row)
            tile.roads.append(row)
            if reason == "ready":
                by_source[source_id].append(row)
    for copies in by_source.values():
        retained = {row["split"] for row in copies} - {"excluded"}
        if len(retained) > 1:
            for row in copies:
                row["status"] = "source_road_crosses_split"
    for row in records:
        if row["status"] == "ready" and row["split"] == "excluded":
            row["status"] = "boundary_tile"
    return records


def deduplicate(records, to_meters=TO_METERS):
    candidates = []
    for row in records:
        if row["status"] != "ready":
            continue
        geom = transform(to_meters, shape(row["geometry"]))
        if geom.is_empty or not geom.is_valid or geom.length < 1:
            row["status"] = "invalid_or_short_line"
        else:
            candidates.append((row, geom))
    candidates.sort(key=lambda pair: (-pair[1].length, pair[0]["tile_id"], pair[0]["feature_index"]))
    geometries = [geom for _, geom in candidates]
    tree = STRtree(geometries)
    for index, (row, geom) in enumerate(candidates):
        if row["status"] != "ready":
            continue
        corridor = geom.buffer(.75)
        copies = []
        for other_index in sorted(tree.query(corridor, predicate="intersects")):
            if other_index <= index:
                continue
            other, other_geom = candidates[other_index]
            if other["status"] != "ready":
                continue
            if other_geom.length < .85 * geom.length:
                continue
            if (other_geom.intersection(corridor).length < .9 * other_geom.length or
                    geom.intersection(other_geom.buffer(.75)).length < .9 * geom.length):
                continue
            copies.append(other)
        conflict = any(other["label"] != row["label"] or other["split"] != row["split"] for other in copies)
        if conflict:
            row["status"] = "conflicting_duplicate"
        for other in copies:
            other["status"] = "conflicting_duplicate" if conflict else "duplicate_segment"
            other["duplicate_of"] = row["segment_id"]


def image_rgb(ds):
    if ds.count < 3 or any(dtype != "uint8" for dtype in ds.dtypes[:3]):
        raise ValueError(f"Expected three uint8 RGB bands in {ds.name}")
    pixels = ds.read((1, 2, 3))
    valid = (ds.read_masks((1, 2, 3)) != 0).all(axis=0)
    return pixels, valid


def tile_images(tile):
    with rasterio.open(tile.pre) as pre, rasterio.open(tile.post) as post:
        before, before_mask = image_rgb(pre)
        with WarpedVRT(post, crs=pre.crs, transform=pre.transform, width=pre.width,
                       height=pre.height, resampling=Resampling.bilinear,
                       add_alpha=True) as aligned:
            after, after_mask = image_rgb(aligned)
            after_mask &= aligned.read(aligned.count) != 0
        return before, after, before_mask & after_mask, pre.transform, pre.crs


def parts(geom):
    return [geom] if geom.geom_type == "LineString" else list(geom.geoms)


def draw_line(image, geom, affine):
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for line in parts(geom):
        xy = [(~affine) * (x, y) for x, y in line.coords]
        draw.line(xy, fill="#172326", width=5)
        draw.line(xy, fill="#f6e05e", width=2)
    return overlay


def extract_road(row, tile_data, crops_dir, evidence_dir, metric=(TO_METERS, TO_WGS84)):
    to_meters, to_wgs84 = metric
    before, after, shared_mask, affine, crs = tile_data
    geo = shape(row["geometry"])
    road_meters = transform(to_meters, geo)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True).transform
    road_grid = transform(to_grid, geo)
    corridor = transform(to_grid, transform(to_wgs84, road_meters.buffer(CORRIDOR_METERS)))
    height, width = shared_mask.shape
    if min(height, width) < SIZE:
        row["status"] = "raster_smaller_than_crop"
        return
    windows = set()
    for line in parts(road_meters):
        count = max(1, math.ceil(line.length / STEP_METERS))
        for index in range(count):
            point = transform(to_grid, transform(to_wgs84, line.interpolate((index + .5) / count,
                                                                            normalized=True)))
            x, y = (~affine) * (point.x, point.y)
            if not (0 <= x < width and 0 <= y < height):
                continue
            left = min(width - SIZE, max(0, round(x) - SIZE // 2))
            top = min(height - SIZE, max(0, round(y) - SIZE // 2))
            windows.add((left, top))
    for left, top in sorted(windows):
        section = np.s_[top:top + SIZE, left:left + SIZE]
        valid = shared_mask[section]
        if valid.mean() < .85:
            continue
        local = rasterio.windows.transform(Window(left, top, SIZE, SIZE), affine)
        near = rasterize([(corridor, 1)], out_shape=(SIZE, SIZE), transform=local).astype(bool) & valid
        if near.sum() < 25:
            continue
        pair = np.stack([before[:, section[0], section[1]], after[:, section[0], section[1]]])
        difference = (pair[1].astype(np.float32) - pair[0]) / 255
        raw = np.abs(difference[:, near]).mean(axis=0)
        offset = np.median(difference[:, valid], axis=1)
        adjusted = np.abs(difference[:, near] - offset[:, None]).mean(axis=0)
        pair[:, :, ~valid] = 128
        names = []
        evidence = None
        for time_index, date in enumerate(("before", "after")):
            name = f"{row['segment_id']}_{len(row['crops']):03d}_{date}.png"
            image = Image.fromarray(pair[time_index].transpose(1, 2, 0))
            image.save(crops_dir / name, compress_level=1)
            names.append(name)
            if evidence is None:
                evidence = []
            if row["split"] == "test" or row.get("qa"):
                draw_line(image, road_grid, local).save(evidence_dir / name, compress_level=1)
                evidence.append(name)
        row["crops"].append({"images": names, "evidence": evidence, "window": [left, top, SIZE, SIZE],
                             "raw": float(np.quantile(raw, .9)),
                             "adjusted": float(np.quantile(adjusted, .9)),
                             "valid_fraction": float(valid.mean())})
    row["status"] = "eligible" if row["crops"] else "no_valid_paired_crop"


def split_plan(root, work):
    tiles = inventory(root)
    cuts, overlaps = geographic_split(tiles)
    records = road_records(tiles, root)
    deduplicate(records)
    plan = {"longitude_cuts": cuts, "overlap_pairs": overlaps,
            "tiles": [{"tile_id": tile.id, "group": tile.group, "split": tile.split,
                       "pre": tile.pre.relative_to(root).as_posix(),
                       "post": tile.post.relative_to(root).as_posix(),
                       "bounds_wgs84": list(tile.footprint.bounds)} for tile in tiles]}
    write_json(work / "split.json", plan)
    return tiles, records


def prepare(root, work):
    start = perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    crops_dir = work / "crops"
    evidence_dir = work / "evidence"
    for folder in (crops_dir, evidence_dir):
        folder.mkdir(exist_ok=True)
    tiles, records = split_plan(root, work)
    for tile in tiles:
        usable = [row for row in tile.roads if row["status"] == "ready"]
        if usable:
            data = tile_images(tile)
            for row in usable:
                extract_road(row, data, crops_dir, evidence_dir)
    write_rows(work / "manifest.jsonl", records)
    counts = Counter((row["split"], row["status"], row["label"]) for row in records)
    summary = [{"split": split, "status": status, "label": label, "count": count}
               for (split, status, label), count in sorted(counts.items())]
    write_json(work / "preprocessing.json", {
        "seconds": perf_counter() - start, "counts": summary,
        "crops": sum(len(row["crops"]) for row in records),
        "unexpected_flood_values": [row["segment_id"] for row in records if row["unexpected_flood_value"]],
    })
    print(f"Prepared {sum(row['status'] == 'eligible' for row in records)} segments", flush=True)


def overlays(root, output):
    output.mkdir(parents=True, exist_ok=True)
    tiles, _ = split_plan(root, output)
    qa_dir = output / "qa"
    qa_dir.mkdir(exist_ok=True)
    wanted = {0, 1}
    selected = []
    for tile in tiles:
        # Keep visual QA outside the held-out geography.
        if tile.split != "train":
            continue
        candidates = [row for row in tile.roads if row["status"] == "ready" and row["label"] in wanted]
        if not candidates:
            continue
        data = tile_images(tile)
        for row in candidates:
            if row["label"] not in wanted:
                continue
            row["qa"] = True
            extract_road(row, data, qa_dir, qa_dir)
            if row["status"] != "eligible":
                continue
            wanted.remove(row["label"])
            chosen = row["crops"][len(row["crops"]) // 2]
            panel = Image.new("RGB", (720, 398), "#13222c")
            draw = ImageDraw.Draw(panel)
            label = "Flooded" if row["label"] else "Unflooded"
            draw.text((16, 12), f"{label} | {row['source_road_id']} | tile {tile.id}", fill="white")
            for index, name in enumerate(chosen["evidence"]):
                left = 16 + index * 350
                draw.text((left, 37), ("Before", "After")[index] + " | " +
                          Path(row[("pre", "post")[index]]).stem.split("_")[0], fill="white")
                with Image.open(qa_dir / name) as image:
                    panel.paste(image.resize((336, 336), Image.Resampling.NEAREST), (left, 54))
            panel.save(output / f"{label.lower()}.png")
            selected.append(row)
        if not wanted:
            break
    if wanted:
        raise RuntimeError(f"Missing QA labels: {wanted}")
    write_json(output / "overlays.json", selected)
