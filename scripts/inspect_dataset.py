from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.labels import CLASSES

SUPPORTED_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
IGNORED_FILES = {".ds_store"}
DEFAULT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: str
    sha256: str
    width: int
    height: int
    mode: str


@dataclass(frozen=True)
class DatasetIssue:
    path: str
    code: str
    message: str


class DatasetError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_dataset(
    data_dir: Path,
    classes: Iterable[str] = CLASSES,
) -> tuple[list[ImageRecord], list[DatasetIssue]]:
    root = data_dir.resolve()
    if not root.is_dir():
        raise DatasetError(f"Dataset directory does not exist: {root}")

    class_names = tuple(classes)
    if not class_names or len(class_names) != len(set(class_names)):
        raise DatasetError("Classes must contain unique class directory names.")

    records: list[ImageRecord] = []
    issues: list[DatasetIssue] = []

    for path in sorted(root.iterdir()):
        if path.is_file():
            if path.name.lower() in IGNORED_FILES:
                continue
            issues.append(
                DatasetIssue(
                    path=path.relative_to(root).as_posix(),
                    code="file_outside_class_directory",
                    message="Place image files inside a directory named for their class.",
                )
            )
        elif path.is_dir() and path.name not in class_names:
            issues.append(
                DatasetIssue(
                    path=path.relative_to(root).as_posix(),
                    code="unexpected_class_directory",
                    message=f"Expected one of: {', '.join(class_names)}.",
                )
            )

    for label in class_names:
        class_dir = root / label
        if not class_dir.is_dir():
            issues.append(
                DatasetIssue(
                    path=label,
                    code="missing_class_directory",
                    message="Expected a directory for this class.",
                )
            )
            continue

        for path in sorted(class_dir.rglob("*")):
            if not path.is_file():
                continue

            if path.name.lower() in IGNORED_FILES:
                continue

            relative_path = path.relative_to(root).as_posix()
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                issues.append(
                    DatasetIssue(
                        path=relative_path,
                        code="unsupported_file_extension",
                        message=f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
                    )
                )
                continue

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        width, height = image.size
                        mode = image.mode
                if width <= 0 or height <= 0:
                    raise ValueError("Image dimensions must be positive.")
            except (
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
                OSError,
                SyntaxError,
                ValueError,
            ) as error:
                issues.append(
                    DatasetIssue(
                        path=relative_path,
                        code="unreadable_image",
                        message=str(error) or type(error).__name__,
                    )
                )
                continue

            records.append(
                ImageRecord(
                    path=relative_path,
                    label=label,
                    sha256=_sha256(path),
                    width=width,
                    height=height,
                    mode=mode,
                )
            )

    return records, issues


def find_cross_label_duplicates(records: Iterable[ImageRecord]) -> list[DatasetIssue]:
    labels_by_hash: dict[str, set[str]] = defaultdict(set)
    paths_by_hash: dict[str, list[str]] = defaultdict(list)
    for record in records:
        labels_by_hash[record.sha256].add(record.label)
        paths_by_hash[record.sha256].append(record.path)

    issues = []
    for digest, labels in sorted(labels_by_hash.items()):
        if len(labels) > 1:
            issues.append(
                DatasetIssue(
                    path=", ".join(sorted(paths_by_hash[digest])),
                    code="duplicate_content_different_labels",
                    message=f"Identical file content has conflicting labels: {', '.join(sorted(labels))}.",
                )
            )
    return issues


def exclude_cross_label_duplicates(
    records: list[ImageRecord],
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    labels_by_hash: dict[str, set[str]] = defaultdict(set)
    for record in records:
        labels_by_hash[record.sha256].add(record.label)

    conflicting_hashes = {
        digest for digest, labels in labels_by_hash.items() if len(labels) > 1
    }
    retained = [record for record in records if record.sha256 not in conflicting_hashes]
    excluded = [record for record in records if record.sha256 in conflicting_hashes]
    return retained, excluded


def _group_counts(group_count: int, ratios: dict[str, float]) -> dict[str, int]:
    if group_count < len(ratios):
        raise DatasetError(
            f"Need at least {len(ratios)} unique image groups per class to populate "
            "train, validation, and test."
        )

    targets = {split: group_count * ratio for split, ratio in ratios.items()}
    counts = {split: 1 for split in ratios}
    for _ in range(group_count - len(ratios)):
        split = max(ratios, key=lambda name: (targets[name] - counts[name], -list(ratios).index(name)))
        counts[split] += 1
    return counts


def create_split_assignments(
    records: list[ImageRecord],
    seed: int = 42,
    ratios: dict[str, float] | None = None,
    classes: Iterable[str] | None = None,
) -> dict[str, str]:
    split_ratios = ratios or DEFAULT_RATIOS
    if set(split_ratios) != {"train", "validation", "test"}:
        raise DatasetError("Ratios must define train, validation, and test.")
    if any(ratio <= 0 for ratio in split_ratios.values()):
        raise DatasetError("All split ratios must be greater than zero.")
    if abs(sum(split_ratios.values()) - 1.0) > 1e-8:
        raise DatasetError("Split ratios must sum to 1.")

    records_by_class_and_hash: dict[str, dict[str, list[ImageRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        records_by_class_and_hash[record.label][record.sha256].append(record)

    class_names = tuple(classes) if classes is not None else tuple(
        sorted(records_by_class_and_hash, key=str.casefold)
    )
    if not class_names or len(class_names) != len(set(class_names)):
        raise DatasetError("Classes must contain unique class names.")
    unknown_classes = set(records_by_class_and_hash).difference(class_names)
    if unknown_classes:
        raise DatasetError(f"Records contain unknown classes: {sorted(unknown_classes)}")

    assignments: dict[str, str] = {}
    for label in class_names:
        groups = records_by_class_and_hash[label]
        if not groups:
            raise DatasetError(f"No valid images found for class '{label}'.")

        counts = _group_counts(len(groups), split_ratios)
        seed_material = hashlib.sha256(f"{seed}:{label}".encode("utf-8")).digest()
        class_rng = random.Random(int.from_bytes(seed_material[:8], "big"))
        group_hashes = sorted(groups)
        class_rng.shuffle(group_hashes)

        offset = 0
        for split, count in counts.items():
            for digest in group_hashes[offset : offset + count]:
                for record in groups[digest]:
                    assignments[record.path] = split
            offset += count

    return assignments


def _build_report(
    records: list[ImageRecord],
    issues: list[DatasetIssue],
    assignments: dict[str, str] | None,
    excluded_records: list[ImageRecord],
    classes: Iterable[str] = CLASSES,
) -> dict[str, object]:
    class_names = tuple(classes)
    all_records = [*records, *excluded_records]
    valid_by_class = Counter(record.label for record in all_records)
    excluded_by_class = Counter(record.label for record in excluded_records)
    splits_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    if assignments is not None:
        for record in records:
            splits_by_class[record.label][assignments[record.path]] += 1

    class_counts = {}
    for label in class_names:
        class_counts[label] = {
            "valid_images": valid_by_class[label],
            "excluded_conflicting_duplicates": excluded_by_class[label],
            "used_images": valid_by_class[label] - excluded_by_class[label],
            "unique_images": len({r.sha256 for r in records if r.label == label}),
            "split_counts": {
                split: splits_by_class[label][split]
                for split in ("train", "validation", "test")
            },
        }

    return {
        "classes": list(class_names),
        "total_valid_images": len(all_records),
        "total_excluded_conflicting_duplicates": len(excluded_records),
        "total_issues": len(issues),
        "issue_counts": dict(sorted(Counter(issue.code for issue in issues).items())),
        "class_counts": class_counts,
        "manifest_generated": assignments is not None,
        "issues": [asdict(issue) for issue in issues],
    }


def write_outputs(
    output_dir: Path,
    records: list[ImageRecord],
    issues: list[DatasetIssue],
    assignments: dict[str, str] | None,
    excluded_records: list[ImageRecord] | None = None,
    classes: Iterable[str] = CLASSES,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    excluded = excluded_records or []
    report = _build_report(records, issues, assignments, excluded, classes)
    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if assignments is None:
        return

    with (output_dir / "excluded_conflicting_duplicates.csv").open(
        "w", newline="", encoding="utf-8"
    ) as excluded_file:
        writer = csv.DictWriter(
            excluded_file,
            fieldnames=("path", "label", "sha256", "reason"),
        )
        writer.writeheader()
        for record in sorted(excluded, key=lambda item: item.path):
            writer.writerow(
                {
                    "path": record.path,
                    "label": record.label,
                    "sha256": record.sha256,
                    "reason": "Identical image content appears under conflicting class labels.",
                }
            )

    manifest_path = output_dir / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(
            manifest_file,
            fieldnames=("path", "label", "split", "sha256", "width", "height", "mode"),
        )
        writer.writeheader()
        for record in sorted(records, key=lambda item: item.path):
            writer.writerow(
                {
                    **asdict(record),
                    "split": assignments[record.path],
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect a class-folder image dataset and create a reproducible split manifest."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/TrashNet"),
        help="Dataset root containing one subdirectory per class.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for dataset_report.json and split_manifest.csv.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=CLASSES,
        help="Expected class directory names (defaults to the TrashNet classes).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    classes = tuple(args.classes)
    try:
        records, issues = inspect_dataset(args.data_dir, classes)
        duplicate_issues = find_cross_label_duplicates(records)
        issues.extend(duplicate_issues)
        records, excluded_records = exclude_cross_label_duplicates(records)
        if any(issue.code == "missing_class_directory" for issue in issues):
            assignments = None
        else:
            try:
                assignments = create_split_assignments(
                    records, seed=args.seed, classes=classes
                )
            except DatasetError as error:
                assignments = None
                issues.append(
                    DatasetIssue(
                        path="",
                        code="split_not_created",
                        message=str(error),
                    )
                )

        write_outputs(
            args.output_dir, records, issues, assignments, excluded_records, classes
        )
    except DatasetError as error:
        print(f"Dataset inspection failed: {error}", file=sys.stderr)
        return 2

    print(f"Eligible images: {len(records)}")
    print(f"Excluded conflicting duplicates: {len(excluded_records)}")
    print(f"Dataset findings: {len(issues)}")
    print(f"Report: {args.output_dir / 'dataset_report.json'}")
    if assignments is None:
        print("Split manifest not created; review the report and fix blocking issues.")
        return 1

    print(f"Manifest: {args.output_dir / 'split_manifest.csv'}")
    if issues:
        print("Manifest created; review dataset findings and exclusions in the report.")
        return 0
    print("Dataset inspection and split creation completed without issues.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
