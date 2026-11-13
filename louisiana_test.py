"""Evaluate two frozen Germany-trained heads on SpaceNet 8 Louisiana East."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

import indexed_gzip
from joblib import load
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from benchmark import BUDGET, WEIGHTS
from dataset import Tile, deduplicate, extract_road, metric_transforms, road_records, tile_images, write_json
from followup import frozen_reference, score_features, sha256
from road_features import extract

DATASET = "Louisiana-East_Training_Public"
ARCHIVE_BYTES = 3_336_023_039
EPSG = 32616
PAIRED = "paired_matched_resolution"
METHODS = ("original_post", "revised_paired")
MIB = 1024 ** 2
MAX_BATCH_RASTER_BYTES = 160 * MIB
MAX_BATCH_ROADS = 180


def filename(value):
    name = value.strip()
    if not name or PurePosixPath(name).name != name or "\\" in name:
        raise ValueError(f"Expected a mapped filename, found {name!r}")
    return name


def materialize(archive, members, root, relative):
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.extractfile(members[relative]) as source, target.open("wb") as destination:
        shutil.copyfileobj(source, destination, length=MIB)


def inventory(archive, members, root):
    mapping = f"{DATASET}_label_image_mapping.csv"
    materialize(archive, members, root, mapping)
    tiles = []
    with (root / mapping).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            label = "annotations/" + filename(row["label"])
            pre = "PRE-event/" + filename(row["pre-event image"])
            post = "POST-event/" + filename(row["post-event image 1"].strip() or row["post-event image 2"])
            for name in (label, pre, post):
                if name not in members:
                    raise FileNotFoundError(name)
            materialize(archive, members, root, label)
            tiles.append(Tile(Path(label).stem, root / pre, root / post, root / label, None,
                              "louisiana-east", "external"))
    if not tiles or len({tile.id for tile in tiles}) != len(tiles):
        raise ValueError("Invalid Louisiana mapping tile IDs")
    return sorted(tiles, key=lambda tile: tile.id)


def batches(tiles, members, root):
    batch, used, count = [], 0, 0
    for tile in tiles:
        candidates = sum(row["status"] == "ready" for row in tile.roads)
        if not candidates:
            continue
        size = sum(members[path.relative_to(root).as_posix()].size for path in (tile.pre, tile.post))
        if batch and (used + size > MAX_BATCH_RASTER_BYTES or count + candidates > MAX_BATCH_ROADS):
            yield batch
            batch, used, count = [], 0, 0
        batch.append(tile)
        used += size
        count += candidates
    if batch:
        yield batch


def infer(archive, members, tiles, root, work, heads, threads):
    metric = metric_transforms(EPSG)
    scores = []
    no_temporal_coverage = 0
    tile_batches = list(batches(tiles, members, root))
    for index, tiles_in_batch in enumerate(tile_batches, 1):
        free = shutil.disk_usage(work).free
        if free < 450 * MIB:
            raise RuntimeError(f"Only {free / MIB:.0f} MiB free before Louisiana batch {index}")
        with TemporaryDirectory(prefix="batch-", dir=work) as scratch:
            batch = Path(scratch)
            crops = batch / "crops"
            crops.mkdir()
            rows = []
            for tile in tiles_in_batch:
                for path in (tile.pre, tile.post):
                    materialize(archive, members, root, path.relative_to(root).as_posix())
                data = tile_images(tile)
                for row in tile.roads:
                    if row["status"] == "ready":
                        extract_road(row, data, crops, None, metric)
                        if row["status"] == "eligible":
                            rows.append(row)
            if rows:
                raw, pixel, _, _, after = extract(root, batch, batch, rows, threads,
                                                 external_metric_epsg=EPSG, include_global=True)
                matched, matched_pixel, _, missing = extract(root, batch, batch, rows, threads,
                                                            harmonize=True, external_metric_epsg=EPSG)
                no_temporal_coverage += missing
                features = {"after": after, "road_after": raw[:, 1], "road_rgb_after": pixel[:, :12],
                            "matched_road_delta": matched[:, 1] - matched[:, 0],
                            "matched_road_rgb_change": matched_pixel[:, 12:]}
                with threadpool_limits(limits=threads):
                    post = heads[0]["head"].decision_function(heads[0]["reducer"].transform(after))
                    paired = score_features(heads[1], features)
                for row, post_score, paired_score in zip(rows, post, paired, strict=True):
                    scores.append({"segment_id": row["segment_id"], "source_road_id": row["source_road_id"],
                                   "tile_id": row["tile_id"], "label": row["label"], "crops": len(row["crops"]),
                                   "original_post_score": float(post_score),
                                   "revised_paired_score": float(paired_score)})
        for tile in tiles_in_batch:
            for path in (tile.pre, tile.post):
                path.unlink()
        print(f"Louisiana batch {index}/{len(tile_batches)}: {len(scores)} roads scored", flush=True)
    return scores, no_temporal_coverage


def summarize(scores):
    positive = sum(row["label"] for row in scores)
    if len(scores) < BUDGET or not 0 < positive < len(scores):
        raise ValueError("Louisiana evaluation requires at least 20 candidates and both classes")
    result, top = {}, {}
    for method in METHODS:
        ordered = sorted(scores, key=lambda row: (-row[f"{method}_score"], row["segment_id"]))
        for index, row in enumerate(ordered, 1):
            row[f"{method}_rank"] = index
        top[method] = ordered[:BUDGET]
        found = sum(row["label"] for row in top[method])
        result[method] = {"flooded_found": found, "precision_at_20": found / BUDGET,
                          "recall_at_20": found / positive,
                          "average_precision": float(average_precision_score(
                              [row["label"] for row in scores], [row[f"{method}_score"] for row in scores]))}
    overlap = {r["segment_id"] for r in top[METHODS[0]]} & {r["segment_id"] for r in top[METHODS[1]]}
    return result, top, len(overlap)


def write_csv(path, records):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def evaluate(args):
    start = perf_counter()
    if args.archive.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("Unexpected size for the public Louisiana East archive")
    original = frozen_reference(args.germany_results)
    model_paths = (args.germany_work / "post.joblib",
                   args.germany_work / "followup" / "development_heads.joblib")
    fingerprints = {path.name: sha256(path) for path in model_paths}
    post, bundle = (load(path) for path in model_paths)
    if post["encoder"] != WEIGHTS or bundle["encoder"] != WEIGHTS or bundle["selected_paired"] != PAIRED:
        raise ValueError("Expected the two original Germany-trained checkpoints")
    args.output.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    protocol = {
        "dataset": DATASET, "archive_sha256": sha256(args.archive), "budget": BUDGET,
        "paired_candidate": PAIRED, "germany_reference_sha256": original,
        "checkpoint_sha256": fingerprints, "metric_epsg": EPSG,
        "ranking_scope": "One top-20 ranking for the entire Louisiana East area",
        "tie_break": "Ascending segment ID",
    }
    write_json(args.output / "protocol.json", protocol)
    try:
        with indexed_gzip.IndexedGzipFile(str(args.archive), spacing=2 * MIB) as stream:
            stream.build_full_index()
            stream.seek(0)
            with tarfile.open(fileobj=stream, mode="r:") as archive:
                members = {member.name: member for member in archive.getmembers() if member.isfile()}
                with TemporaryDirectory(prefix="louisiana-", dir=args.work) as scratch:
                    work = Path(scratch)
                    root = work / "source"
                    tiles = inventory(archive, members, root)
                    records = road_records(tiles, root)
                    deduplicate(records, metric_transforms(EPSG)[0])
                    print(f"Louisiana: {len(tiles)} tiles, {len(records)} road records", flush=True)
                    scores, missing = infer(archive, members, tiles, root, work,
                                            (post, bundle["models"][PAIRED]), args.threads)
        if len({row["segment_id"] for row in scores}) != len(scores):
            raise ValueError("Duplicate scored Louisiana segment")
        summary, top, overlap = summarize(scores)
        for method, ranking in top.items():
            write_csv(args.output / f"top20_{method}.csv", ranking)
        write_csv(args.output / "predictions.csv", scores)
        statuses = Counter((row["status"], row["label"]) for row in records)
        write_json(args.output / "metrics.json", {
            **protocol, "mapped_tiles": len(tiles), "eligible": len(scores),
            "flooded": sum(row["label"] for row in scores), "top20_overlap": overlap,
            "methods": summary, "revised_paired_minus_original_post": (
                summary["revised_paired"]["flooded_found"] - summary["original_post"]["flooded_found"]),
            "preprocessing_counts": [{"status": status, "label": label, "count": count}
                                     for (status, label), count in sorted(statuses.items())],
            "roads_without_usable_matched_temporal_crops": missing,
            "seconds": perf_counter() - start,
        })
        print(summary, flush=True)
    finally:
        if frozen_reference(args.germany_results) != original:
            raise RuntimeError("Germany split or prediction artifacts changed")
        if any(sha256(path) != fingerprints[path.name] for path in model_paths):
            raise RuntimeError("A frozen checkpoint changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data") / f"{DATASET}.tar.gz")
    parser.add_argument("--germany-results", type=Path, default=Path("results"))
    parser.add_argument("--germany-work", type=Path, default=Path("work"))
    parser.add_argument("--work", type=Path, default=Path("work/louisiana"))
    parser.add_argument("--output", type=Path, default=Path("results/louisiana"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.output.resolve() == args.germany_results.resolve():
        parser.error("Use positive threads and an output directory separate from Germany results")
    evaluate(args)


if __name__ == "__main__":
    main()
