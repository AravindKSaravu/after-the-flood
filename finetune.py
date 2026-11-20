"""Fine-tune matching post-event and paired models using the frozen development split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from torchvision.transforms.functional import to_tensor
from sklearn.metrics import average_precision_score


class Roads(Dataset):
    def __init__(self, root, rows, training):
        self.root, self.rows, self.training = root, rows, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        crop = random.choice(row["crops"]) if self.training else row["crop"]
        images = []
        flip = self.training and random.random() < .5
        for filename in crop["images"]:
            with Image.open(self.root / "crops" / filename) as source:
                image = source.convert("RGB")
            if flip:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if self.training:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(.85, 1.15))
                if random.random() < .2:
                    image = image.filter(ImageFilter.GaussianBlur(random.uniform(.2, .8)))
            tensor = to_tensor(image)
            tensor = (tensor - tensor.new_tensor([.485, .456, .406])[:, None, None]) / tensor.new_tensor(
                [.229, .224, .225])[:, None, None]
            images.append(tensor)
        return torch.stack(images), float(row["label"]), row["segment_id"]


class RoadModel(nn.Module):
    def __init__(self, paired, pretrained=True, freeze_encoder=False):
        super().__init__()
        self.paired = paired
        base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = base.features
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        if not freeze_encoder:
            for block in self.encoder[-3:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True
        self.project = nn.Linear(576 * (3 if paired else 1), 64)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))

    def train(self, mode=True):
        super().train(mode)
        # Keep pretrained normalization statistics stable on the small road dataset.
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, pair):
        batch = pair.shape[0]
        if self.paired:
            embeddings = self.encoder(pair.reshape(-1, *pair.shape[2:])).mean(dim=(2, 3)).reshape(batch, 2, -1)
            before, after = embeddings.unbind(1)
            features = torch.cat([after, before, after - before], dim=1)
        else:
            features = self.encoder(pair[:, 1]).mean(dim=(2, 3))
        return self.head(self.project(features)).squeeze(1)


def validate(model, loader, device):
    aggregated = {}
    model.eval()
    with torch.inference_mode():
        for pair, labels, ids in loader:
            scores = model(pair.to(device)).float().cpu().numpy()
            for sid, label, score in zip(ids, labels.tolist(), scores):
                item = aggregated.setdefault(sid, {"label": int(label), "scores": []})
                item["scores"].append(float(score))
    rows = [{"segment_id": sid, "label": item["label"], "score": float(np.mean(item["scores"]))}
            for sid, item in aggregated.items()]
    rows.sort(key=lambda row: (-row["score"], row["segment_id"]))
    found = sum(row["label"] for row in rows[:20])
    metrics = {"found": found, "precision_at_20": found / 20,
               "average_precision": float(average_precision_score(
                   [row["label"] for row in rows], [row["score"] for row in rows]))}
    return metrics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("post", "paired"), required=True)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--aux-work", type=Path)
    parser.add_argument("--aux-epochs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.aux_epochs) < 1 or args.workers < 0:
        parser.error("Training counts must be positive and workers nonnegative")
    if args.aux_work and (args.method != "post" or args.freeze_encoder):
        parser.error("Auxiliary FloodNet pretraining requires post-event fine-tuning")
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run this through a Slurm GPU allocation.")
    if args.device == "cpu":
        torch.set_num_threads(4)
    device = torch.device(args.device)
    manifest = args.work / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    train = [row for row in rows if row["status"] == "eligible" and row["split"] == "train"]
    val = [row for row in rows if row["status"] == "eligible" and row["split"] == "validation"]
    if min(len(train), len(val)) < 20:
        raise ValueError("Need at least 20 eligible development roads per split")
    if {row["source_road_id"] for row in train} & {row["source_road_id"] for row in val}:
        raise ValueError("Source roads cross train and validation")
    expanded = [{**row, "crop": crop} for row in val for crop in row["crops"]]
    loaders = [DataLoader(Roads(args.work, examples, training), batch_size=args.batch_size,
                          shuffle=training, num_workers=args.workers, pin_memory=device.type == "cuda")
               for examples, training in ((train, True), (expanded, False))]
    model = RoadModel(args.method == "paired", freeze_encoder=args.freeze_encoder).to(device)
    encoder = [p for p in model.encoder.parameters() if p.requires_grad]
    other = list(model.project.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW([{"params": encoder, "lr": 1e-5},
                                    {"params": other, "lr": 1e-3}], weight_decay=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    aux_history = []
    auxiliary = None
    if args.aux_work:
        aux_manifest = args.aux_work / "manifest.jsonl"
        auxiliary = [json.loads(line) for line in aux_manifest.read_text(encoding="utf-8").splitlines()]
        if any(row["split"] != "train" or row.get("dataset") != "FloodNet official train" for row in auxiliary):
            raise ValueError("Auxiliary stage requires only official FloodNet training examples")
        if len({row["label"] for row in auxiliary}) != 2:
            raise ValueError("Auxiliary data must include both road classes")
        aux_loader = DataLoader(Roads(args.aux_work, auxiliary, True), batch_size=args.batch_size,
                                shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
        for aux_epoch in range(1, args.aux_epochs + 1):
            model.train()
            total = 0.
            for pair, labels, _ in aux_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(pair.to(device)), labels.to(device, dtype=torch.float32))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                total += loss.item() * len(pair)
            aux_history.append({"epoch": aux_epoch, "loss": total / len(auxiliary)})
            print(json.dumps({"auxiliary": aux_history[-1]}), flush=True)
        optimizer = torch.optim.AdamW([{"params": encoder, "lr": 1e-5},
                                       {"params": other, "lr": 1e-3}], weight_decay=1e-3)
        (args.output / "auxiliary.json").write_text(json.dumps({
            "manifest_sha256": hashlib.sha256(aux_manifest.read_bytes()).hexdigest(),
            "patches": len(auxiliary),
            "source_images": len({row["source_road_id"] for row in auxiliary}),
            "history": aux_history}, indent=2), encoding="utf-8")
    config = {**vars(args), "work": str(args.work), "output": str(args.output),
              "aux_work": str(args.aux_work) if args.aux_work else None,
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "train_roads": len(train), "validation_roads": len(val),
              "selection": "validation hits at 20, then AP", "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    best, stale, history = (-1, -1.), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for pair, labels, _ in loaders[0]:
            optimizer.zero_grad(set_to_none=True)
            logits = model(pair.to(device))
            loss = criterion(logits, labels.to(device, dtype=torch.float32))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(pair)
        metrics, predictions = validate(model, loaders[1], device)
        history.append({"epoch": epoch, "training_loss": total / len(train), **metrics})
        print(json.dumps(history[-1]), flush=True)
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        score = metrics["found"], metrics["average_precision"]
        if score > best:
            best, stale = score, 0
            temporary = args.output / "best.tmp.pt"
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch,
                        "validation": metrics}, temporary)
            temporary.replace(args.output / "best.pt")
            with (args.output / "validation_predictions.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["segment_id", "label", "score"])
                writer.writeheader()
                writer.writerows(predictions)
        else:
            stale += 1
        if stale >= args.patience:
            break


if __name__ == "__main__":
    main()
