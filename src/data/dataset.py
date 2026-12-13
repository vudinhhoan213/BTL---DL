from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from src.data.labels import CLASSES

ImageTransform = Callable[[Image.Image], Tensor]


class WasteImageDataset(Dataset[tuple[Tensor | Image.Image, int]]):
    """Image dataset backed by the preprocessing split manifest."""

    def __init__(
        self,
        data_dir: Path,
        manifest_path: Path,
        split: str,
        transform: ImageTransform | None = None,
        classes: Sequence[str] = CLASSES,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be 'train', 'validation', or 'test'.")
        if not classes or len(classes) != len(set(classes)):
            raise ValueError("classes must contain unique class names.")

        self.data_dir = data_dir.resolve()
        self.transform = transform
        self.class_to_index = {label: index for index, label in enumerate(classes)}
        self.samples: list[tuple[Path, int]] = []

        with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
            reader = csv.DictReader(manifest_file)
            required_columns = {"path", "label", "split"}
            if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
                raise ValueError(
                    "Manifest must contain path, label, and split columns."
                )

            seen_paths: set[str] = set()
            for line_number, row in enumerate(reader, start=2):
                if row["split"] != split:
                    continue
                relative_path = Path(row["path"])
                if relative_path.is_absolute():
                    raise ValueError(f"Manifest path must be relative at line {line_number}.")
                image_path = (self.data_dir / relative_path).resolve()
                if not image_path.is_relative_to(self.data_dir):
                    raise ValueError(f"Manifest path escapes data directory at line {line_number}.")
                label = row["label"]
                if label not in self.class_to_index:
                    raise ValueError(f"Unknown class label at line {line_number}: {label}")
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Manifest image does not exist at line {line_number}: {row['path']}"
                    )

                normalized_path = image_path.as_posix().casefold()
                if normalized_path in seen_paths:
                    raise ValueError(f"Duplicate image path in manifest at line {line_number}.")
                seen_paths.add(normalized_path)
                self.samples.append((image_path, self.class_to_index[label]))

        if not self.samples:
            raise ValueError(f"No images found for split '{split}'.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor | Image.Image, int]:
        image_path, label_index = self.samples[index]
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")

        if self.transform is not None:
            return self.transform(rgb_image), label_index
        return rgb_image, label_index
