import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from torch import Tensor

from src.data.labels import CLASSES
from src.data.dataset import WasteImageDataset


class WasteImageDatasetTests(unittest.TestCase):
    def write_manifest(self, path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as manifest_file:
            writer = csv.DictWriter(
                manifest_file, fieldnames=("path", "label", "split")
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_reads_rgb_image_and_class_index_from_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_path = root / "plastic" / "sample.png"
            image_path.parent.mkdir()
            Image.new("L", (5, 7), color=90).save(image_path)
            manifest = root / "manifest.csv"
            self.write_manifest(
                manifest,
                [{"path": "plastic/sample.png", "label": "plastic", "split": "train"}],
            )

            dataset = WasteImageDataset(root, manifest, "train")
            image, label_index = dataset[0]

            self.assertEqual(len(dataset), 1)
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (5, 7))
            self.assertEqual(label_index, CLASSES.index("plastic"))

    def test_reads_custom_class_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_path = root / "Food Organics" / "sample.png"
            image_path.parent.mkdir()
            Image.new("RGB", (5, 7), color=(1, 2, 3)).save(image_path)
            manifest = root / "manifest.csv"
            self.write_manifest(
                manifest,
                [{"path": "Food Organics/sample.png", "label": "Food Organics", "split": "train"}],
            )

            dataset = WasteImageDataset(
                root,
                manifest,
                "train",
                classes=("Cardboard", "Food Organics", "Glass"),
            )

            self.assertEqual(dataset[0][1], 1)

    def test_applies_transform_and_rejects_paths_outside_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_path = root / "cardboard.png"
            Image.new("RGB", (4, 4), color=(1, 2, 3)).save(image_path)
            manifest = root / "manifest.csv"
            self.write_manifest(
                manifest,
                [{"path": "cardboard.png", "label": "cardboard", "split": "validation"}],
            )

            def transform(_image: Image.Image) -> Tensor:
                from torch import zeros

                return zeros((3, 4, 4))

            dataset = WasteImageDataset(root, manifest, "validation", transform)
            tensor, _ = dataset[0]
            self.assertEqual(tuple(tensor.shape), (3, 4, 4))

            self.write_manifest(
                manifest,
                [{"path": "..\\outside.png", "label": "cardboard", "split": "train"}],
            )
            with self.assertRaises((ValueError, FileNotFoundError)):
                WasteImageDataset(root, manifest, "train")

    def test_rejects_empty_split_and_unknown_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest = root / "manifest.csv"
            self.write_manifest(
                manifest,
                [{"path": "sample.png", "label": "unknown", "split": "train"}],
            )
            with self.assertRaises(ValueError):
                WasteImageDataset(root, manifest, "train")
            with self.assertRaises(ValueError):
                WasteImageDataset(root, manifest, "test")


if __name__ == "__main__":
    unittest.main()
