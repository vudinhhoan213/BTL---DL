from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.inspect_dataset import SUPPORTED_EXTENSIONS

REALWASTE_LABEL_MAP = {
    "Cardboard": "cardboard",
    "Food Organics": "trash",
    "Glass": "glass",
    "Metal": "metal",
    "Miscellaneous Trash": "trash",
    "Paper": "paper",
    "Plastic": "plastic",
    "Textile Trash": "trash",
    "Vegetation": "trash",
}
TRASHNET_CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")


def _image_files(class_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def prepare_expanded_dataset(
    trashnet_dir: Path,
    realwaste_dir: Path,
    output_dir: Path,
) -> dict[str, int]:
    trashnet_root = trashnet_dir.resolve()
    realwaste_root = realwaste_dir.resolve()
    output_root = output_dir.resolve()

    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite it: {output_root}"
        )

    for root, name in (
        (trashnet_root, "TrashNet"),
        (realwaste_root, "RealWaste"),
    ):
        if not root.is_dir():
            raise FileNotFoundError(f"{name} dataset directory does not exist: {root}")
        if output_root == root or root in output_root.parents:
            raise ValueError(f"Output directory cannot be inside the {name} source.")

    missing_trashnet = [
        label for label in TRASHNET_CLASSES if not (trashnet_root / label).is_dir()
    ]
    missing_realwaste = [
        label for label in REALWASTE_LABEL_MAP if not (realwaste_root / label).is_dir()
    ]
    if missing_trashnet or missing_realwaste:
        raise ValueError(
            "Missing expected class directories. "
            f"TrashNet: {missing_trashnet}; RealWaste: {missing_realwaste}"
        )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    image_counts = {label: 0 for label in TRASHNET_CLASSES}
    with tempfile.TemporaryDirectory(
        dir=output_root.parent,
        prefix=f".{output_root.name}.",
    ) as temporary_dir:
        staging_root = Path(temporary_dir) / "dataset"
        staging_root.mkdir()
        for label in TRASHNET_CLASSES:
            (staging_root / label).mkdir()

        for label in TRASHNET_CLASSES:
            source_dir = trashnet_root / label
            for source_path in _image_files(source_dir):
                relative_path = source_path.relative_to(source_dir)
                destination = staging_root / label / relative_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, destination)
                image_counts[label] += 1

        for source_label, target_label in REALWASTE_LABEL_MAP.items():
            source_dir = realwaste_root / source_label
            for source_path in _image_files(source_dir):
                relative_path = source_path.relative_to(source_dir)
                destination = (
                    staging_root
                    / target_label
                    / "realwaste"
                    / source_label
                    / relative_path
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, destination)
                image_counts[target_label] += 1

        if any(count == 0 for count in image_counts.values()):
            raise ValueError(
                f"Every output class must contain images; counts: {image_counts}"
            )
        staging_root.rename(output_root)

    return image_counts


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build a separate TrashNet dataset augmented with mapped RealWaste images."
    )
    parser.add_argument(
        "--trashnet-dir",
        type=Path,
        default=project_root / "data" / "raw" / "TrashNet",
        help="TrashNet class-folder dataset.",
    )
    parser.add_argument(
        "--realwaste-dir",
        type=Path,
        default=project_root / "realwaste-main" / "RealWaste",
        help="RealWaste class-folder dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "raw" / "TrashNetExpanded",
        help="New output directory; an existing directory is never overwritten.",
    )
    return parser.parse_args()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")

    args = parse_args()
    try:
        image_counts = prepare_expanded_dataset(
            args.trashnet_dir,
            args.realwaste_dir,
            args.output_dir,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        return 2

    print(f"Expanded dataset created: {args.output_dir.resolve()}")
    for label, count in image_counts.items():
        print(f"{label}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
