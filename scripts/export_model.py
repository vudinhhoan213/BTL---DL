"""Export the latest improved RealWaste MobileNetV2 checkpoint to TorchScript."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v2

ROOT = Path(__file__).resolve().parents[1]
FINETUNE_ROOT = ROOT / "artifacts/realwaste_finetune"
EXPORT_DIR = ROOT / "artifacts/exported_model"


def main():
    candidates = sorted(FINETUNE_ROOT.glob("*/mobilenet_v2_finetuned_best.pt"))
    if not candidates:
        raise FileNotFoundError("No improved fine-tuned checkpoint was found")
    source = candidates[-1]
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint["model_name"] != "mobilenet_v2":
        raise ValueError("Expected MobileNetV2 checkpoint")
    mapping = checkpoint["class_to_index"]
    classes = [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
    if [mapping[name] for name in classes] != list(range(len(classes))):
        raise ValueError("Invalid class index mapping")

    model = mobilenet_v2(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    scripted = torch.jit.script(model)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = EXPORT_DIR / "realwaste_mobilenet_v2.pt"
    metadata_path = EXPORT_DIR / "metadata.json"
    buffer = io.BytesIO()
    torch.jit.save(scripted, buffer)
    model_path.write_bytes(buffer.getvalue())
    metadata = {
        "model_name": "mobilenet_v2",
        "classes": classes,
        "image_size": checkpoint["image_size"],
        "resize_shorter_side": checkpoint["image_size"] + 32,
        "imagenet_mean": list(checkpoint["imagenet_mean"]),
        "imagenet_std": list(checkpoint["imagenet_std"]),
        "selection_metric": "validation_macro_f1",
        "validation_macro_f1": checkpoint["best_validation_macro_f1"],
        "source_checkpoint": str(source.relative_to(ROOT)).replace("\\", "/"),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    loaded = torch.jit.load(io.BytesIO(model_path.read_bytes()), map_location="cpu").eval()
    with torch.inference_mode():
        result = loaded(torch.zeros(1, 3, checkpoint["image_size"], checkpoint["image_size"]))
    if result.shape != (1, len(classes)) or not torch.isfinite(result).all():
        raise RuntimeError("Export validation failed")
    print(f"Exported: {model_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Validation macro F1: {metadata['validation_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
