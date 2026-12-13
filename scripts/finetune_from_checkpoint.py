"""Fine-tune MobileNetV2 from the completed RealWaste checkpoint.

Run from the project root: python scripts/finetune_from_checkpoint.py
The original checkpoint is never overwritten.
"""
from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import WasteImageDataset
from src.data.transforms import build_transforms

OLD_RUN = ROOT / "artifacts/realwaste_comparison/20261130_105117_601940"
OLD_CHECKPOINT = OLD_RUN / "mobilenet_v2_best.pt"
MANIFEST = OLD_RUN / "split_manifest.csv"
DATA_DIR = ROOT / "realwaste-main/RealWaste"
FINETUNE_ROOT = ROOT / "artifacts/realwaste_finetune"


def evaluate(model, loader, device, num_classes):
    model.eval()
    targets, predictions = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=True))
            targets.extend(labels.tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return f1_score(
        targets, predictions, labels=list(range(num_classes)),
        average="macro", zero_division=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    for path in (OLD_CHECKPOINT, MANIFEST, DATA_DIR):
        if not path.exists():
            raise FileNotFoundError(path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(OLD_CHECKPOINT, map_location="cpu", weights_only=True)
    if saved["model_name"] != "mobilenet_v2":
        raise ValueError("The checkpoint is not a MobileNetV2 model")
    class_to_index = saved["class_to_index"]
    classes = tuple(label for label, _ in sorted(class_to_index.items(), key=lambda item: item[1]))
    if list(class_to_index.values()) != list(range(len(classes))):
        raise ValueError("Checkpoint class indices are not contiguous")

    seed = int(saved["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = mobilenet_v2(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.to(device)
    model.requires_grad_(True)

    train_transform, eval_transform = build_transforms(int(saved["image_size"]))
    train_set = WasteImageDataset(DATA_DIR, MANIFEST, "train", train_transform, classes=classes)
    val_set = WasteImageDataset(DATA_DIR, MANIFEST, "validation", eval_transform, classes=classes)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda",
    )

    counts = torch.bincount(
        torch.tensor([label for _, label in train_set.samples]), minlength=len(classes)
    ).float()
    if (counts == 0).any():
        raise ValueError("At least one class has no train images")
    class_weights = len(train_set) / (len(classes) * counts)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam([
        {"params": model.features.parameters(), "lr": 1e-5},
        {"params": model.classifier.parameters(), "lr": 1e-4},
    ])

    run_dir = FINETUNE_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    new_checkpoint = run_dir / "mobilenet_v2_finetuned_best.pt"
    best_f1 = float(saved["best_validation_macro_f1"])
    print(f"Device: {device}; original validation macro F1: {best_f1:.4f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        # Freeze BatchNorm running statistics while allowing affine weights to learn.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        val_f1 = evaluate(model, val_loader, device, len(classes))
        print(f"Epoch {epoch}/{args.epochs}: validation macro F1 = {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save({
                **saved,
                "model_state_dict": model.state_dict(),
                "backbone_frozen": False,
                "best_validation_macro_f1": best_f1,
                "finetune_epoch": epoch,
                "source_checkpoint": str(OLD_CHECKPOINT),
            }, new_checkpoint)
            print(f"Saved improved checkpoint: {new_checkpoint}", flush=True)
    print(f"Best validation macro F1: {best_f1:.4f}", flush=True)
    if not new_checkpoint.exists():
        print("No fine-tuned checkpoint improved on the original run.")


if __name__ == "__main__":
    main()
