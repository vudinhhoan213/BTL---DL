"""Fine-tune RealWaste CNN and ResNet18 from their selected checkpoints.

Examples:
    python scripts/finetune_remaining_models.py --model both --epochs 5
    python scripts/finetune_remaining_models.py --model resnet18 --epochs 8

Only train and validation splits are read. Original checkpoints are preserved.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import WasteImageDataset
from src.data.transforms import build_transforms
from src.models.cnn import WasteCNN

BASE_RUN = ROOT / "artifacts/realwaste_comparison/20261130_105117_601940"
DATA_DIR = ROOT / "realwaste-main/RealWaste"
OUTPUT_ROOT = ROOT / "artifacts/realwaste_finetune"


def macro_f1(model, loader, device, class_count):
    model.eval()
    targets, predictions = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=True))
            targets.extend(labels.tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
    return float(f1_score(targets, predictions, labels=list(range(class_count)),
                          average="macro", zero_division=0))


def run_model(name, args, run_dir, device, manifest):
    source = BASE_RUN / f"{name}_best.pt"
    saved = torch.load(source, map_location="cpu", weights_only=True)
    if saved["model_name"] != name:
        raise ValueError(f"Unexpected model in {source}")
    classes = [label for label, index in sorted(saved["class_to_index"].items(),
                                                key=lambda item: item[1])]
    if sorted(saved["class_to_index"].values()) != list(range(len(classes))):
        raise ValueError("Checkpoint has invalid class indices")
    config = saved.get("config", {})
    expected_hash = config.get("manifest_sha256")
    actual_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if expected_hash and expected_hash != actual_hash:
        raise ValueError("Split manifest differs from the baseline checkpoint")

    seed = int(saved["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if name == "cnn":
        model = WasteCNN(num_classes=len(classes))
    else:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.to(device)

    train_transform, eval_transform = build_transforms(int(saved["image_size"]))
    train_set = WasteImageDataset(DATA_DIR, manifest, "train", train_transform, classes)
    val_set = WasteImageDataset(DATA_DIR, manifest, "validation", eval_transform, classes)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=device.type == "cuda",
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=device.type == "cuda")
    counts = torch.bincount(torch.tensor([label for _, label in train_set.samples]),
                            minlength=len(classes)).float()
    if (counts == 0).any():
        raise ValueError("A class has no train examples")
    criterion = nn.CrossEntropyLoss(weight=(len(train_set) / (len(classes) * counts)).to(device))

    if name == "cnn":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.cnn_lr,
                                      weight_decay=args.weight_decay)
        learning_rates = {"all": args.cnn_lr}
    else:
        model.requires_grad_(True)
        optimizer = torch.optim.AdamW([
            {"params": model.fc.parameters(), "lr": args.head_lr},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")],
             "lr": args.backbone_lr},
        ], weight_decay=args.weight_decay)
        learning_rates = {"head": args.head_lr, "backbone": args.backbone_lr}

    best_f1 = float(saved["best_validation_macro_f1"])
    best_epoch = 0
    stale_epochs = 0
    history = []
    output = run_dir / f"{name}_finetuned_best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        if name == "resnet18":
            # Small datasets can destabilize pretrained BatchNorm running statistics.
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
        score = macro_f1(model, val_loader, device, len(classes))
        train_loss = running_loss / len(train_set)
        improved = score > best_f1 + args.min_delta
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_macro_f1": score, "improved": improved})
        print(f"{name} epoch {epoch}/{args.epochs}: loss={train_loss:.4f}, "
              f"val_macro_f1={score:.4f}", flush=True)
        if improved:
            best_f1, best_epoch, stale_epochs = score, epoch, 0
            torch.save({**saved, "model_state_dict": model.state_dict(),
                        "backbone_frozen": False if name == "resnet18" else saved["backbone_frozen"],
                        "best_validation_macro_f1": best_f1, "finetune_epoch": epoch,
                        "source_checkpoint": str(source.relative_to(ROOT)),
                        "finetune_learning_rates": learning_rates,
                        "finetune_weight_decay": args.weight_decay}, output)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"{name}: early stopping after {epoch} epochs", flush=True)
                break

    with (run_dir / f"{name}_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "val_macro_f1", "improved"])
        writer.writeheader()
        writer.writerows(history)
    return {"model": name, "baseline_val_macro_f1": saved["best_validation_macro_f1"],
            "best_val_macro_f1": best_f1, "improved_epoch": best_epoch,
            "checkpoint": str(output.relative_to(ROOT)) if output.exists() else None,
            "epochs_run": len(history), "learning_rates": learning_rates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnn", "resnet18", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--cnn-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    args = parser.parse_args()
    if any(v <= 0 for v in (args.epochs, args.batch_size, args.patience,
                             args.cnn_lr, args.head_lr, args.backbone_lr)):
        parser.error("epochs, batch size, patience, and learning rates must be positive")
    if args.min_delta < 0 or args.weight_decay < 0:
        parser.error("min-delta and weight-decay cannot be negative")
    manifest = BASE_RUN / "split_manifest.csv"
    for path in (DATA_DIR, manifest, *(BASE_RUN / f"{name}_best.pt" for name in
                                      (("cnn", "resnet18") if args.model == "both" else (args.model,)))):
        if not path.exists():
            raise FileNotFoundError(path)
    run_dir = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = ("cnn", "resnet18") if args.model == "both" else (args.model,)
    results = [run_model(name, args, run_dir, device, manifest) for name in names]
    (run_dir / "summary.json").write_text(json.dumps({"device": str(device),
        "selection_metric": "validation_macro_f1", "test_used": False,
        "models": results}, indent=2), encoding="utf-8")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
