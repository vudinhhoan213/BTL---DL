"""Evaluate available fine-tuned RealWaste checkpoints on the original test split."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2, resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import WasteImageDataset
from src.data.transforms import build_transforms
from src.models.cnn import WasteCNN

BASE = ROOT / "artifacts/realwaste_comparison/20261130_105117_601940"
FINETUNE = ROOT / "artifacts/realwaste_finetune"
DATA = ROOT / "realwaste-main/RealWaste"


def main() -> None:
    manifest = BASE / "split_manifest.csv"
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    output = []
    for name in ("cnn", "resnet18", "mobilenet_v2"):
        candidates = sorted(FINETUNE.glob(f"*/{name}_finetuned_best.pt"))
        path = candidates[-1] if candidates else BASE / f"{name}_best.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["model_name"] != name:
            raise ValueError(f"Model mismatch: {path}")
        expected_hash = checkpoint.get("config", {}).get("manifest_sha256")
        if expected_hash and expected_hash != manifest_hash:
            raise ValueError(f"Manifest mismatch: {path}")
        classes = [label for label, _ in sorted(checkpoint["class_to_index"].items(), key=lambda x: x[1])]
        if sorted(checkpoint["class_to_index"].values()) != list(range(len(classes))):
            raise ValueError(f"Invalid class mapping: {path}")
        if name == "cnn":
            model = WasteCNN(num_classes=len(classes))
        elif name == "resnet18":
            model = resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(classes))
        else:
            model = mobilenet_v2(weights=None)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        _, transform = build_transforms(int(checkpoint["image_size"]))
        dataset = WasteImageDataset(DATA, manifest, "test", transform, classes)
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
        targets, predictions, rows = [], [], []
        with torch.inference_mode():
            offset = 0
            for images, labels in loader:
                probs = model(images).softmax(dim=1)
                confidence, predicted = probs.max(dim=1)
                for i in range(len(labels)):
                    true_id, pred_id = int(labels[i]), int(predicted[i])
                    targets.append(true_id)
                    predictions.append(pred_id)
                    rows.append({"path": str(dataset.samples[offset + i][0].relative_to(DATA)),
                                 "true_label": classes[true_id], "predicted_label": classes[pred_id],
                                 "confidence": float(confidence[i])})
                offset += len(labels)
        stem = "finetuned" if candidates else "baseline"
        predictions_path = FINETUNE / f"{name}_{stem}_test_predictions.csv"
        with predictions_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        report = classification_report(targets, predictions, target_names=classes, output_dict=True, zero_division=0)
        result = {"model": name, "checkpoint": str(path.relative_to(ROOT)),
                  "test_images": len(dataset), "test_accuracy": accuracy_score(targets, predictions),
                  "test_macro_f1": f1_score(targets, predictions, average="macro"),
                  "validation_macro_f1": float(checkpoint["best_validation_macro_f1"]),
                  "per_class_f1": {label: report[label]["f1-score"] for label in classes},
                  "predictions": str(predictions_path.relative_to(ROOT))}
        output.append(result)
        print(f"{name} ({stem}): accuracy={result['test_accuracy']:.4f}, macro F1={result['test_macro_f1']:.4f}", flush=True)
    (FINETUNE / "test_evaluation.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
