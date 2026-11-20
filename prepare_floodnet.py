"""Prepare FloodNet's official training images as auxiliary road-flood examples."""
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

URL = ("https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc"
       "?rlkey=ao2493wzl1cltonowjdbrnp7f&e=2&dl=1")
SIZE = 256
MAX_PER_CLASS_IMAGE = 8
# FloodNet's numeric semantic masks use 3=road flooded and 4=road non-flooded.
ROAD_CLASSES = {3: 1, 4: 0}


def download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with urlopen(URL, timeout=120) as response:
        size = int(response.headers["Content-Length"])
        if shutil.disk_usage(path.parent).free < size + 3_000_000_000:
            raise RuntimeError("Need archive size plus 3 GB of free workspace")
        partial = path.with_suffix(".partial")
        print(f"Downloading official FloodNet archive, {size:,} bytes", flush=True)
        with partial.open("wb") as stream:
            copied = 0
            while chunk := response.read(8 * 1024 * 1024):
                stream.write(chunk)
                copied += len(chunk)
                if copied // (512 * 1024 * 1024) != (copied - len(chunk)) // (512 * 1024 * 1024):
                    print(f"Downloaded {copied:,}/{size:,} bytes", flush=True)
    if partial.stat().st_size != size:
        raise RuntimeError("Incomplete FloodNet download")
    partial.replace(path)


def numeric_mask(archive, member):
    with Image.open(BytesIO(archive.read(member))) as image:
        array = np.array(image)
    if array.ndim != 2 or not set(np.unique(array)).issubset(set(range(10))):
        raise ValueError(f"Expected numeric FloodNet 0..9 label mask: {member}")
    return array


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / "FloodNet.zip"
    download(archive_path)
    crops = root / "crops"
    crops.mkdir(exist_ok=True)
    manifest = root / "manifest.jsonl"
    temporary = manifest.with_suffix(".tmp")
    counts, skipped, source_images, class_counts = Counter(), Counter(), set(), Counter()
    with ZipFile(archive_path) as archive:
        # Use only the official train directory. Preserve official val and test as unused.
        members = [name for name in archive.namelist()
                   if "/train/" in name and "FloodNet-Supervised_v1.0/" in name]
        images = {PurePosixPath(name).stem: name for name in members
                  if PurePosixPath(name).suffix.lower() in {".jpg", ".jpeg"}}
        masks = {PurePosixPath(name).stem.removesuffix("_lab"): name for name in members
                 if PurePosixPath(name).suffix.lower() == ".png" and "label" in name.lower()}
        if len(images) < 1000 or not masks:
            raise ValueError(f"Unexpected official train inventory: {len(images)} images, {len(masks)} masks")
        if set(images) != set(masks):
            raise ValueError("Unmatched FloodNet training image and mask IDs")
        print(f"Official training pairs: {len(images)}", flush=True)
        with temporary.open("w", encoding="utf-8") as stream:
            for index, image_id in enumerate(sorted(images)):
                mask = numeric_mask(archive, masks[image_id])
                class_counts.update({str(value): int((mask == value).sum()) for value in np.unique(mask)})
                height, width = mask.shape
                candidates = {0: [], 1: []}
                for y in range(0, height - SIZE + 1, SIZE):
                    for x in range(0, width - SIZE + 1, SIZE):
                        local = mask[y:y + SIZE, x:x + SIZE]
                        flooded = int((local == 3).sum())
                        dry = int((local == 4).sum())
                        road = flooded + dry
                        if road < .08 * SIZE * SIZE:
                            continue
                        purity = max(flooded, dry) / road
                        if purity < .9:
                            skipped["mixed_road_label_window"] += 1
                            continue
                        label = int(flooded > dry)
                        tie = hashlib.sha256(f"{image_id}/{x}/{y}".encode()).hexdigest()
                        candidates[label].append((tie, x, y, road / (SIZE * SIZE), purity))
                if not any(candidates.values()):
                    skipped["image_without_eligible_road_window"] += 1
                    continue
                with Image.open(BytesIO(archive.read(images[image_id]))) as source:
                    source = source.convert("RGB")
                    if source.size != (width, height):
                        raise ValueError(f"Image/mask size mismatch for {image_id}")
                    source_images.add(image_id)
                    for label in (0, 1):
                        for _, x, y, coverage, purity in sorted(candidates[label])[:MAX_PER_CLASS_IMAGE]:
                            sid = "floodnet-" + hashlib.sha256(f"{image_id}/{x}/{y}".encode()).hexdigest()[:18]
                            filename = sid + ".png"
                            source.crop((x, y, x + SIZE, y + SIZE)).resize((128, 128),
                                Image.Resampling.BILINEAR).save(crops / filename)
                            row = {
                                "segment_id": sid, "source_road_id": "floodnet-image-" + image_id,
                                "dataset": "FloodNet official train", "source_image": images[image_id],
                                "source_mask": masks[image_id], "label": label,
                                "split": "train", "status": "eligible",
                                "window_pixels": [x, y, SIZE, SIZE],
                                "road_fraction": coverage, "road_label_purity": purity,
                                "crops": [{"images": [filename, filename]}],
                            }
                            stream.write(json.dumps(row) + "\n")
                            counts[str(label)] += 1
                if index % 100 == 0:
                    print(f"Processed {index + 1}/{len(images)} images, {sum(counts.values())} road patches",
                          flush=True)
    if min(counts.values(), default=0) < 100 or len(counts) != 2:
        raise ValueError("Insufficient auxiliary patches for both road classes")
    temporary.replace(manifest)
    with archive_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = {
        "source": URL, "archive_bytes": archive_path.stat().st_size, "archive_sha256": digest,
        "official_train_pairs": len(images), "contributing_train_images": len(source_images),
        "patches_by_label": counts, "mask_pixels_by_class": class_counts, "exclusions": skipped,
        "road_class_ids": ROAD_CLASSES, "crop_input_pixels": SIZE, "crop_output_pixels": 128,
        "max_patches_per_class_per_image": MAX_PER_CLASS_IMAGE,
        "note": "Auxiliary drone road patches. Counts are correlated patches, not independent satellite roads.",
    }
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/FloodNet"))
    args = parser.parse_args()
    prepare(args.output)
