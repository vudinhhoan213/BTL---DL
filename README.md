# Smart Waste Classifier

## Fine-tune the remaining RealWaste models

Continue the selected CNN and ResNet18 checkpoints on the original train/validation split:

```powershell
python scripts/finetune_remaining_models.py --model both --epochs 5
```

Use `--model cnn` or `--model resnet18` to run one model. The script uses a lower
learning rate for CNN, differential head/backbone learning rates for ResNet18,
weighted cross-entropy, validation macro F1 checkpoint selection, and early
stopping. Each run writes its best improved checkpoint, epoch history, and
`summary.json` under `artifacts/realwaste_finetune/<timestamp>/`. If validation
macro F1 does not beat the original checkpoint, no replacement checkpoint is
saved. The test split is not read during tuning.

## Giao diện phân loại RealWaste

Mô hình MobileNetV2 đã fine-tune được xuất thành TorchScript tại
`artifacts/exported_model/realwaste_mobilenet_v2.pt`; nhãn và thông số tiền xử lý
được lưu ở `artifacts/exported_model/metadata.json`. Để chạy giao diện cục bộ:

```powershell
python app/server.py
```

Mở `http://127.0.0.1:8000` và tải ảnh lên. Ứng dụng nhận ảnh tối đa 10 MB,
hiển thị lớp dự đoán và các khả năng khác. Dừng máy chủ bằng `Ctrl+C`.
Để xuất lại từ checkpoint fine-tune mới nhất, chạy `python scripts/export_model.py`.
Checkpoint huấn luyện gốc không bị ghi đè. Điểm validation macro F1 trong giao diện
là kết quả chọn checkpoint, không phải điểm test của mô hình fine-tune.

Python-based image classification project supporting class-folder datasets such as
TrashNet and RealWaste. The default TrashNet classes are:
`cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash`.

The RealWaste download is supported with its nine original folder names:
`Cardboard`, `Food Organics`, `Glass`, `Metal`, `Miscellaneous Trash`, `Paper`,
`Plastic`, `Textile Trash`, and `Vegetation`.

## Stage 1: inspect the dataset

Place the dataset in class-folder layout. The existing default is:

```text
data/raw/TrashNet/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

Install the image reader dependency and run the inspection:

```powershell
python -m pip install -r requirements.txt
python scripts/inspect_dataset.py
```

To select another dataset path or seed:

```powershell
python scripts/inspect_dataset.py --data-dir "D:\datasets\TrashNet" --seed 42
```

For RealWaste, pass its actual class directory names:

```powershell
python scripts/inspect_dataset.py `
  --data-dir "realwaste-main\RealWaste" `
  --classes "Cardboard" "Food Organics" "Glass" "Metal" "Miscellaneous Trash" "Paper" "Plastic" "Textile Trash" "Vegetation"
```

Use `notebooks/waste_classification_pipeline.ipynb` for TrashNet and
`notebooks/realwaste_classification_pipeline.ipynb` for RealWaste. The RealWaste
notebook discovers class names from its immediate subdirectories and uses them
consistently for inspection, label indices, and model outputs.

The script writes:

- `data/processed/dataset_report.json`: class counts, image issues, and split counts.
- `data/processed/split_manifest.csv`: relative image paths, labels, splits, hashes, and image dimensions.
- `data/processed/excluded_conflicting_duplicates.csv`: audit trail of excluded image files and reasons.

The split is deterministic for the same dataset and seed. Exact duplicate images with the
same label are kept in the same split. Identical image content assigned to different labels,
are all excluded from the generated split manifest and listed in the exclusion audit.
Missing class directories or too few unique image groups prevent manifest generation.
Unreadable or unsupported files are reported; readable images can still be placed in the
manifest, but the command exits with a warning status so these issues are not overlooked.

The default proportions are 70% train, 15% validation, and 15% test, stratified by class
at the unique-image-group level. Duplicate groups mean final image counts may differ slightly
from those proportions. Do not apply augmentation before splitting; augmentation belongs
only in the training data pipeline.

### TrashNet-specific preprocessing finding

The current dataset inspection found 2,527 readable images and three exact-content
duplicate groups whose copies have conflicting labels:

- `glass/glass115.jpg` and `metal/metal91.jpg`
- `glass/glass176.jpg` and `plastic/plastic152.jpg`
- `glass/glass389.jpg` and `plastic/plastic332.jpg`

These are data-quality conflicts, not model errors. Do not assign the same image content to
different classes or allow copies to cross train/validation/test splits. Review the images
against the dataset's labeling rules. If the correct class cannot be established reliably,
exclude every copy in that conflicting group from the experiment and document the exclusion.
The preprocessing script automatically excludes every copy in a cross-label duplicate group
from `split_manifest.csv`, preserves the raw files unchanged, and records the paths/reasons in
`excluded_conflicting_duplicates.csv`. For the current report, six files across three groups
are excluded, leaving 2,521 eligible images if the source dataset has not changed. The report
and manifest created by running the script are authoritative if the dataset differs.
`.DS_Store` is ignored as operating-system metadata.

### Building an expanded TrashNet experiment

To keep the original TrashNet experiment reproducible, create a separate dataset that copies
TrashNet and adds RealWaste images using the project's six-class rule:

- `Cardboard`, `Glass`, `Metal`, `Paper`, and `Plastic` map to their matching TrashNet labels.
- `Food Organics`, `Miscellaneous Trash`, `Textile Trash`, and `Vegetation` map to `trash`.

The preparation script preserves the source class names under each class folder for provenance,
does not modify either source dataset, and refuses to overwrite an existing output directory.
Run:

```powershell
python scripts/prepare_expanded_trashnet.py
python scripts/inspect_dataset.py `
  --data-dir "data/raw/TrashNetExpanded" `
  --output-dir "data/processed/TrashNetExpanded" `
  --seed 42
```

Inspect `data/processed/TrashNetExpanded/dataset_report.json` and the duplicate-exclusion
CSV before training. To train on this experiment in
`notebooks/waste_classification_pipeline.ipynb`, set `DATA_DIR` to
`PROJECT_ROOT / "data" / "raw" / "TrashNetExpanded"` and `PROCESSED_DIR` to
`PROJECT_ROOT / "data" / "processed" / "TrashNetExpanded"`, then rerun the notebook from
the beginning. Do not mix the expanded manifest with the original TrashNet directory.

RealWaste is licensed CC BY-NC-SA 4.0. Use the images only in accordance with that license,
include the required attribution, and preserve the share-alike terms for adaptations. This
expanded experiment combines TrashNet's controlled-background images with RealWaste's
landfill images, so report the source/domain difference when interpreting evaluation metrics.

## Stage 2: PyTorch dataset

`src/data/dataset.py` provides `WasteImageDataset`, which reads a split from the manifest,
loads the corresponding image as RGB, maps labels to the selected class indices, and applies an
optional image transform. It rejects invalid labels, missing files, duplicate manifest paths,
and paths that resolve outside the dataset directory.

After generating the manifest, a training script can construct a dataset like this:

```python
from pathlib import Path
from src.data.dataset import WasteImageDataset

train_data = WasteImageDataset(
    data_dir=Path("data/raw/TrashNet"),
    manifest_path=Path("data/processed/split_manifest.csv"),
    split="train",
)
```

In the training stage, provide a tensor transform with augmentation for the training dataset
and deterministic resize/normalization transforms for validation and test. Do not apply
random augmentation to validation or test.

## Stage 3: transforms and CNN baseline

`src/data/transforms.py` defines separate transforms for training and evaluation. Training
uses a modest random resized crop and horizontal flip to introduce realistic variation.
Validation/test use deterministic resize and center crop, so repeated evaluation does not
change the input. Both paths convert images to tensors and normalize using ImageNet channel
statistics; this is appropriate for the planned ResNet18 transfer-learning comparison.

`src/models/cnn.py` implements a compact baseline with three convolution/ReLU/max-pooling
stages, adaptive average pooling, and a configurable-output linear classifier (six outputs
by default for TrashNet). Convolution weights use Kaiming initialization for ReLU; the
classifier uses Xavier initialization. The model returns logits, not softmax probabilities,
so training can pass logits directly to
`CrossEntropyLoss` (which includes the log-softmax calculation internally).

Example model and dataset setup:

```python
from pathlib import Path
from torch.utils.data import DataLoader
from src.data.dataset import WasteImageDataset
from src.data.transforms import build_transforms
from src.models.cnn import WasteCNN

train_transform, evaluation_transform = build_transforms()
train_data = WasteImageDataset(
    Path("data/raw/TrashNet"),
    Path("data/processed/split_manifest.csv"),
    "train",
    transform=train_transform,
)
validation_data = WasteImageDataset(
    Path("data/raw/TrashNet"),
    Path("data/processed/split_manifest.csv"),
    "validation",
    transform=evaluation_transform,
)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
validation_loader = DataLoader(validation_data, batch_size=32, shuffle=False)
model = WasteCNN()
```

The reusable model module defines the CNN architecture; the notebook below contains the
training loop, checkpointing, and evaluation workflow. RealWaste is licensed CC BY-NC-SA 4.0;
cite the original RealWaste paper when using it. No accuracy claim is made until that
workflow is run on the chosen dataset and configuration.

## End-to-end notebook

Open the notebook matching the dataset: `notebooks/waste_classification_pipeline.ipynb`
for TrashNet or `notebooks/realwaste_classification_pipeline.ipynb` for RealWaste. It automatically searches the current
working directory and notebook location for the project root (folder containing `src/` and
`data/`). If it cannot find it, enter that folder when prompted or set the
`SMART_WASTE_PROJECT_ROOT` environment variable. The notebook performs
dataset inspection/preprocessing, creates the split manifest, loads data, trains pretrained
ResNet18 by default (or CNN when `MODEL_NAME = "cnn"`), selects the best checkpoint using validation macro F1, and
reports final test metrics, confusion matrix, inference timing, and misclassified examples.
Set the model and epoch count in the configuration cell. ResNet18 ImageNet
weights may be downloaded by torchvision if enabled and not cached. Test results are reported
only after training and must not be used to tune hyperparameters.

## Run focused tests

```powershell
python -m unittest discover -s tests -v
```

Dataset files, generated reports, manifests, environments, and model artifacts are excluded
from Git by `.gitignore`. Record the dataset source and its license before using or sharing it.
