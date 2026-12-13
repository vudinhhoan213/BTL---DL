from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.prepare_expanded_trashnet import (
    REALWASTE_LABEL_MAP,
    TRASHNET_CLASSES,
    prepare_expanded_dataset,
)


def create_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


class PrepareExpandedTrashNetTests(unittest.TestCase):
    def test_builds_mapped_copy_without_modifying_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            trashnet = root / "TrashNet"
            realwaste = root / "RealWaste"
            output = root / "TrashNetExpanded"

            for index, label in enumerate(TRASHNET_CLASSES):
                create_image(trashnet / label / "original.png", (index, 0, 0))
            for index, source_label in enumerate(REALWASTE_LABEL_MAP):
                create_image(
                    realwaste / source_label / "sample.png",
                    (index, 1, 0),
                )

            counts = prepare_expanded_dataset(trashnet, realwaste, output)

            self.assertEqual(len(list((trashnet / "trash").glob("*.png"))), 1)
            self.assertTrue(
                (output / "trash" / "realwaste" / "Food Organics" / "sample.png").is_file()
            )
            self.assertEqual(counts["trash"], 5)
            self.assertEqual(sum(counts.values()), len(TRASHNET_CLASSES) + 9)

    def test_refuses_to_overwrite_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "TrashNetExpanded"
            output.mkdir()

            with self.assertRaises(FileExistsError):
                prepare_expanded_dataset(root / "TrashNet", root / "RealWaste", output)


if __name__ == "__main__":
    unittest.main()
