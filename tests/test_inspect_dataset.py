import csv
import json
import tempfile
import unittest
from pathlib import Path
from shutil import copyfile

from PIL import Image

from scripts.inspect_dataset import (
    create_split_assignments,
    exclude_cross_label_duplicates,
    find_cross_label_duplicates,
    inspect_dataset,
    write_outputs,
)
from src.data.labels import CLASSES


def create_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


class InspectDatasetTests(unittest.TestCase):
    def test_inspection_and_split_support_custom_class_names(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            classes = ("Food Organics", "Textile Trash")
            for class_index, label in enumerate(classes):
                for index in range(4):
                    create_image(
                        root / label / f"{index}.png",
                        (class_index, index, 10),
                    )

            records, issues = inspect_dataset(root, classes)
            assignments = create_split_assignments(records, seed=7, classes=classes)
            output_dir = root / "processed"
            write_outputs(output_dir, records, issues, assignments, classes=classes)
            report = json.loads(
                (output_dir / "dataset_report.json").read_text(encoding="utf-8")
            )

            self.assertFalse(issues)
            self.assertEqual(len(assignments), 8)
            self.assertEqual(report["classes"], list(classes))
            self.assertEqual(set(report["class_counts"]), set(classes))

    def test_inspection_finds_corrupt_image_and_missing_class(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for label in CLASSES[:-1]:
                create_image(root / label / "valid.png", (1, 2, 3))
            corrupt_path = root / "paper" / "corrupt.png"
            corrupt_path.parent.mkdir(parents=True, exist_ok=True)
            corrupt_path.write_bytes(b"not an image")
            (root / ".DS_Store").write_bytes(b"macOS metadata")

            records, issues = inspect_dataset(root)

            self.assertEqual(len(records), len(CLASSES) - 1)
            self.assertIn("unreadable_image", {issue.code for issue in issues})
            self.assertIn("missing_class_directory", {issue.code for issue in issues})
            self.assertNotIn("file_outside_class_directory", {issue.code for issue in issues})

    def test_split_is_deterministic_and_keeps_duplicates_together(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for label_index, label in enumerate(CLASSES):
                for index in range(4):
                    image_path = root / label / f"{index}.png"
                    create_image(image_path, (label_index, index, 10))
                duplicate_path = root / label / "duplicate.png"
                duplicate_path.parent.mkdir(parents=True, exist_ok=True)
                copyfile(root / label / "0.png", duplicate_path)

            records, issues = inspect_dataset(root)
            self.assertFalse(issues)

            first = create_split_assignments(records, seed=7)
            second = create_split_assignments(records, seed=7)

            self.assertEqual(first, second)
            for label in CLASSES:
                class_records = [record for record in records if record.label == label]
                duplicate_group = [record for record in class_records if record.sha256 == class_records[0].sha256]
                self.assertEqual(len(duplicate_group), 2)
                self.assertEqual(first[duplicate_group[0].path], first[duplicate_group[1].path])
                self.assertEqual(
                    {first[record.path] for record in class_records},
                    {"train", "validation", "test"},
                )

            output_dir = root / "processed"
            write_outputs(output_dir, records, issues, first)
            with (output_dir / "split_manifest.csv").open(
                newline="", encoding="utf-8"
            ) as manifest_file:
                manifest = list(csv.DictReader(manifest_file))
            report = json.loads((output_dir / "dataset_report.json").read_text(encoding="utf-8"))

            self.assertEqual(len(manifest), len(records))
            self.assertTrue(report["manifest_generated"])

    def test_conflicting_duplicate_labels_are_excluded_and_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for label_index, label in enumerate(CLASSES):
                for index in range(4):
                    path = root / label / f"{index}.png"
                    create_image(path, (label_index, index, 1))
            shared_bytes_path = root / "cardboard" / "0.png"
            (root / "glass" / "0.png").write_bytes(shared_bytes_path.read_bytes())

            records, issues = inspect_dataset(root)

            self.assertEqual(len(find_cross_label_duplicates(records)), 1)
            retained, excluded = exclude_cross_label_duplicates(records)
            assignments = create_split_assignments(retained)
            output_dir = root / "processed"
            write_outputs(output_dir, retained, issues, assignments, excluded)

            with (output_dir / "split_manifest.csv").open(
                newline="", encoding="utf-8"
            ) as manifest_file:
                manifest = list(csv.DictReader(manifest_file))
            with (output_dir / "excluded_conflicting_duplicates.csv").open(
                newline="", encoding="utf-8"
            ) as excluded_file:
                exclusions = list(csv.DictReader(excluded_file))
            report = json.loads((output_dir / "dataset_report.json").read_text(encoding="utf-8"))

            self.assertEqual(len(excluded), 2)
            self.assertEqual(len(manifest), len(records) - 2)
            self.assertEqual(len(exclusions), 2)
            self.assertEqual(report["total_excluded_conflicting_duplicates"], 2)
            self.assertTrue(report["manifest_generated"])


if __name__ == "__main__":
    unittest.main()
