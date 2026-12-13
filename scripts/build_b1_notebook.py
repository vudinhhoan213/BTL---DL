"""Generate the documented RealWaste B1 experiment notebook."""
from pathlib import Path
import nbformat as nbf


cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md('''
# B1 — Phân loại rác RealWaste bằng hai CNN tự xây dựng

**Mục tiêu:** huấn luyện từ đầu và so sánh `WasteCNN` hiện có với `DeepWasteCNN`
(CNN sâu hơn, có BatchNorm và Dropout). Cả hai **không sử dụng pretrained weights**.
B2 sẽ là thí nghiệm riêng với hai mô hình pretrained, dùng lại manifest của B1.

Notebook gồm: cấu hình → kiểm tra dữ liệu → chia train/validation/test → trực quan hóa
→ DataLoader → kiến trúc → train và chọn checkpoint → test → so sánh → dự đoán ảnh mới.
Mỗi giai đoạn có giải thích và code riêng. Chạy các cell từ trên xuống bằng **Run All**.

**Dữ liệu:** giữ nguyên 9 nhãn RealWaste, không gộp thành 6 lớp TrashNet.
Nguồn: [RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning](https://www.mdpi.com/2078-2489/14/12/633).
Giấy phép dữ liệu: CC BY-NC-SA 4.0; cần ghi nguồn khi sử dụng.

**Quy tắc thí nghiệm:** train để cập nhật trọng số; validation để chọn epoch và mô hình;
test chỉ dùng sau khi đã chốt hai checkpoint. Không điều chỉnh siêu tham số theo test.
Notebook chưa chứa kết quả huấn luyện; bảng và hình được sinh khi chạy trên máy của bạn.
''')
md('''
## 1. Môi trường và cấu hình

Cài các thư viện trong `requirements.txt` ở thư mục gốc dự án bằng
`python -m pip install -r requirements.txt`, rồi chọn đúng Python kernel trong Jupyter/VS Code.
GPU CUDA được dùng nếu có; CPU vẫn chạy được nhưng có thể lâu.
Đặt `EPOCHS = 1` để thử luồng chạy; dùng cấu hình đầy đủ cho báo cáo chính thức.
`NUM_WORKERS = 0` giúp notebook chạy ổn định trên Windows.
''')
code('''
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, f1_score,
)
from IPython.display import display

# Chạy được từ thư mục gốc hoặc notebooks/. Nếu cần, đặt biến môi trường này.
start = Path(os.environ.get("SMART_WASTE_PROJECT_ROOT", Path.cwd())).resolve()
PROJECT_ROOT = next(
    (p for p in [start, *start.parents]
     if (p / "src").is_dir() and (p / "scripts").is_dir()), None
)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Mở notebook trong dự án hoặc đặt SMART_WASTE_PROJECT_ROOT.")
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.inspect_dataset import (
    inspect_dataset, find_cross_label_duplicates, exclude_cross_label_duplicates,
    create_split_assignments, write_outputs,
)
from src.data.dataset import WasteImageDataset
from src.data.transforms import build_transforms
from src.models.cnn import WasteCNN

DATA_DIR = PROJECT_ROOT / "realwaste-main" / "RealWaste"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "RealWaste_B1"
RUN_DIR = PROJECT_ROOT / "artifacts" / "realwaste_b1" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
RUN_DIR.mkdir(parents=True, exist_ok=False)
CLASSES = (
    "Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
    "Paper", "Plastic", "Textile Trash", "Vegetation",
)
SEED = 42
IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 7
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)
print("Project:", PROJECT_ROOT)
print("Device:", DEVICE, "| PyTorch:", torch.__version__)
print("Artifacts:", RUN_DIR)
''')
md('''
## 2. Kiểm tra và chia dữ liệu

Đọc thử ảnh, thống kê nhãn và phát hiện file lỗi trước khi train. Ảnh có cùng SHA-256
được giữ trong cùng split; các bản sao trùng file nhưng khác nhãn bị loại khỏi manifest,
không xóa ảnh gốc. Đây là kiểm tra trùng **nội dung file**, chưa phát hiện ảnh gần giống
hoặc ảnh cùng phiên chụp. Nếu có thông tin phiên chụp, nên chia theo nhóm phiên để đánh giá tốt hơn.

Chia phân tầng theo lớp, theo nhóm hash với tỷ lệ mục tiêu **70% / 15% / 15%**.
Số lượng thực tế có thể lệch nhẹ do làm tròn và nhóm trùng.
Lưu manifest để hai mô hình và B2 dùng đúng cùng phép chia.
''')
code('''
records, issues = inspect_dataset(DATA_DIR, CLASSES)
issues.extend(find_cross_label_duplicates(records))
records, excluded = exclude_cross_label_duplicates(records)
assignments = create_split_assignments(records, seed=SEED, classes=CLASSES)
write_outputs(PROCESSED_DIR, records, issues, assignments, excluded, CLASSES)
if issues:
    display(pd.DataFrame([asdict(issue) for issue in issues]))
print(f"Ảnh hợp lệ: {len(records)} | Loại do xung đột nhãn: {len(excluded)}")

MANIFEST_PATH = PROCESSED_DIR / "split_manifest.csv"
manifest = pd.read_csv(MANIFEST_PATH)
assert manifest.groupby("sha256")["split"].nunique().max() == 1
assert manifest["path"].is_unique
counts = pd.crosstab(manifest["label"], manifest["split"]).reindex(
    index=CLASSES, columns=["train", "validation", "test"], fill_value=0
)
assert (counts > 0).all().all(), "Mỗi lớp phải có ảnh ở cả ba split."
display(counts.assign(total=counts.sum(axis=1)))
counts.plot.bar(stacked=True, figsize=(12, 4), title="Phân bố lớp và tập dữ liệu")
plt.ylabel("Số ảnh")
plt.tight_layout()
plt.show()

# Snapshot của manifest đi cùng mỗi lần chạy, tránh mất phép chia khi thay dữ liệu.
(RUN_DIR / "split_manifest.csv").write_bytes(MANIFEST_PATH.read_bytes())
config = {
    "seed": SEED, "classes": list(CLASSES), "data_dir": str(DATA_DIR),
    "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
    "patience": PATIENCE, "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY, "torch_version": str(torch.__version__),
    "device": str(DEVICE), "pretrained": False,
    "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
}
(RUN_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
''')
md('''
## 3. Quan sát ảnh và tạo DataLoader

Hiển thị một ảnh **train** mỗi lớp để kiểm tra nhãn. Augmentation chỉ áp dụng cho train:
crop ngẫu nhiên nhẹ, lật ngang, xoay và thay đổi màu nhẹ. Validation/test dùng resize và
center crop cố định. Cả hai CNN dùng cùng kích thước, normalization và augmentation.
Normalization ImageNet ở đây chỉ là các hằng số chuẩn hóa, không phải trọng số pretrained.
Ảnh 128×128 giúp thử nghiệm từ đầu vừa sức hơn; nếu đổi kích thước, chạy lại cả hai mô hình.
''')
code('''
fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for ax, label in zip(axes.flat, CLASSES):
    row = manifest[(manifest.label == label) & (manifest.split == "train")].iloc[0]
    with Image.open(DATA_DIR / row.path) as image:
        ax.imshow(image.convert("RGB"))
    ax.set_title(label)
    ax.axis("off")
plt.tight_layout()
plt.show()

train_transform, evaluation_transform = build_transforms(IMAGE_SIZE)
datasets = {
    split: WasteImageDataset(
        DATA_DIR, MANIFEST_PATH, split,
        transform=train_transform if split == "train" else evaluation_transform,
        classes=CLASSES,
    )
    for split in ("train", "validation", "test")
}

def make_loaders():
    # Gọi lại trước mỗi mô hình để thứ tự shuffle bắt đầu từ cùng seed.
    return {
        split: DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=(split == "train"),
            num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
            generator=torch.Generator().manual_seed(SEED),
        )
        for split, dataset in datasets.items()
    }

print({split: len(dataset) for split, dataset in datasets.items()})
''')
md('''
## 4. Xây dựng hai CNN từ đầu

1. **WasteCNN:** baseline hiện có, 3 tầng Conv–ReLU–MaxPool, global average pooling,
   Linear. Dùng trực tiếp implementation trong dự án.
2. **DeepWasteCNN:** 4 block, mỗi block gồm 2 Conv–BatchNorm–ReLU và MaxPool;
   global average pooling, Dropout và Linear. BatchNorm ổn định tối ưu,
   Dropout giảm overfit; mạng sâu hơn không bảo đảm sẽ tốt hơn trên dữ liệu ít.

Đầu ra gồm 9 logits; `CrossEntropyLoss` nhận logits trực tiếp, không thêm Softmax khi train.
Chỉ dùng Softmax khi cần xác suất dự đoán.
''')
code('''
class DeepWasteCNN(nn.Module):
    """Four convolution blocks, trained from random initialization."""

    def __init__(self, num_classes):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in (32, 64, 128, 256):
            for _ in range(2):
                layers.extend([
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ])
                in_channels = out_channels
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, images):
        return self.classifier(self.features(images))

MODEL_FACTORIES = {
    "WasteCNN": lambda: WasteCNN(num_classes=len(CLASSES)),
    "DeepWasteCNN": lambda: DeepWasteCNN(num_classes=len(CLASSES)),
}
parameter_counts = {}
for name, factory in MODEL_FACTORIES.items():
    model = factory().eval()
    with torch.no_grad():
        output = model(torch.zeros(2, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert output.shape == (2, len(CLASSES))
    parameter_counts[name] = sum(p.numel() for p in model.parameters() if p.requires_grad)
display(pd.Series(parameter_counts, name="Trainable parameters").to_frame())
del model
''')
md('''
## 5. Hàm train và validation

Hai mô hình dùng AdamW, cùng learning rate, weight decay và số epoch tối đa.
Dùng CrossEntropy không trọng số làm baseline chung; macro F1 và balanced accuracy giúp
đọc kết quả khi lớp mất cân bằng. Nếu thử class weights, chỉ tính từ train và ghi thành thí nghiệm mới.

Sau mỗi epoch, đánh giá validation với `eval()` và tắt gradient. Lưu checkpoint khi
**validation macro F1 tăng**; dừng sớm sau 7 epoch không tăng. Không đọc test trong vòng train.
Loss báo cáo là trung bình theo ảnh. Lưu history, checkpoint và thời gian train cho mỗi mô hình.
''')
code('''
def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            targets.extend(labels.detach().cpu().tolist())
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, labels=list(range(len(CLASSES))),
                             average="macro", zero_division=0),
    }


def train_model(name, factory):
    seed_everything(SEED)
    loaders = make_loaders()
    model = factory().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history, best_f1, stale_epochs = [], -1.0, 0
    checkpoint_path = RUN_DIR / f"{name}_best.pt"
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, optimizer)
        val_metrics = run_epoch(model, loaders["validation"], criterion)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()},
               **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(f"{name} | {epoch:02d}/{EPOCHS} | train loss={train_metrics['loss']:.4f} "
              f"| val loss={val_metrics['loss']:.4f} | val F1={val_metrics['macro_f1']:.4f}", flush=True)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            stale_epochs = 0
            torch.save({"model_name": name, "state_dict": model.state_dict(),
                        "classes": list(CLASSES), "image_size": IMAGE_SIZE,
                        "epoch": epoch, "val_macro_f1": best_f1,
                        "config": config}, checkpoint_path)
        else:
            stale_epochs += 1
        if stale_epochs >= PATIENCE:
            print("Early stopping.")
            break
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    history = pd.DataFrame(history)
    history.to_csv(RUN_DIR / f"{name}_history.csv", index=False)
    del model, optimizer
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return {"history": history, "checkpoint": checkpoint_path,
            "train_seconds": elapsed, "best_val_macro_f1": best_f1}
''')
md('''
## 6. Huấn luyện hai mô hình

Cell này thực hiện toàn bộ training, có thể mất nhiều thời gian trên CPU.
Các output nằm trong thư mục artifacts riêng cho lần chạy này.
Seed giúp tái lập trên cùng môi trường; kết quả có thể khác giữa phần cứng và phiên bản thư viện.
''')
code('''
experiments = {}
for name, factory in MODEL_FACTORIES.items():
    experiments[name] = train_model(name, factory)
''')
md('''
## 7. Đường cong học và chốt mô hình theo validation

Train loss giảm nhưng validation loss tăng thường là dấu hiệu overfit. Macro F1 tính
F1 từng lớp rồi lấy trung bình, nên mỗi lớp có vai trò ngang nhau.
Chọn mô hình đề xuất bằng validation trước khi mở kết quả test.
''')
code('''
fig, axes = plt.subplots(len(experiments), 2, figsize=(12, 4 * len(experiments)))
for row, (name, experiment) in enumerate(experiments.items()):
    history = experiment["history"]
    for column, metric in enumerate(("loss", "macro_f1")):
        ax = axes[row, column]
        ax.plot(history.epoch, history[f"train_{metric}"], label="train")
        ax.plot(history.epoch, history[f"val_{metric}"], label="validation")
        ax.set(title=f"{name}: {metric}", xlabel="Epoch", ylabel=metric)
        ax.legend()
plt.tight_layout()
plt.savefig(RUN_DIR / "learning_curves.png", dpi=150)
plt.show()

selected_name = max(experiments, key=lambda name: experiments[name]["best_val_macro_f1"])
print("Mô hình đề xuất theo validation:", selected_name)
''')
md('''
## 8. Test checkpoint tốt nhất của từng mô hình

Nạp lại trọng số ở epoch có validation macro F1 cao nhất, đánh giá mỗi mô hình một lượt
trên cùng test set. Báo cáo accuracy, macro F1, weighted F1, balanced accuracy,
precision/recall/F1 từng lớp và confusion matrix. Hàng ma trận là nhãn thật, cột là dự đoán.
Weighted F1 có thể cao vì lớp lớn; luôn đọc kèm macro F1 và recall của các lớp ít ảnh.
''')
code('''
def load_best_model(name):
    checkpoint = torch.load(experiments[name]["checkpoint"], map_location="cpu", weights_only=True)
    assert checkpoint["classes"] == list(CLASSES)
    model = MODEL_FACTORIES[name]()
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(DEVICE).eval(), checkpoint


@torch.inference_mode()
def predict_loader(model, loader):
    targets, predictions, probabilities = [], [], []
    for images, labels in loader:
        probs = model(images.to(DEVICE)).softmax(dim=1).cpu()
        targets.extend(labels.tolist())
        predictions.extend(probs.argmax(1).tolist())
        probabilities.extend(probs.tolist())
    return np.array(targets), np.array(predictions), np.array(probabilities)


test_outputs, comparison_rows = {}, []
test_loader = make_loaders()["test"]
for name in MODEL_FACTORIES:
    model, checkpoint = load_best_model(name)
    targets, predictions, probabilities = predict_loader(model, test_loader)
    test_outputs[name] = (targets, predictions, probabilities)
    report = classification_report(targets, predictions, labels=list(range(len(CLASSES))),
                                   target_names=list(CLASSES), output_dict=True, zero_division=0)
    print(name)
    report_df = pd.DataFrame(report).T
    display(report_df.round(4))
    report_df.to_csv(RUN_DIR / f"{name}_classification_report.csv")
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(
        ax=ax, xticks_rotation=90, colorbar=False, cmap="Blues"
    )
    ax.set_title(f"{name} — test")
    plt.tight_layout()
    plt.savefig(RUN_DIR / f"{name}_confusion_matrix.png", dpi=150)
    plt.show()
    pd.DataFrame({
        "path": [path.relative_to(DATA_DIR).as_posix() for path, _ in datasets["test"].samples],
        "true_label": [CLASSES[i] for i in targets],
        "predicted_label": [CLASSES[i] for i in predictions],
        "confidence": probabilities.max(axis=1),
    }).to_csv(RUN_DIR / f"{name}_test_predictions.csv", index=False)
    comparison_rows.append({
        "model": name, "parameters": parameter_counts[name],
        "best_epoch": checkpoint["epoch"],
        "val_macro_f1": checkpoint["val_macro_f1"],
        "test_accuracy": accuracy_score(targets, predictions),
        "test_macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "test_weighted_f1": f1_score(targets, predictions, average="weighted", zero_division=0),
        "test_balanced_accuracy": balanced_accuracy_score(targets, predictions),
        "train_minutes": experiments[name]["train_seconds"] / 60,
        "checkpoint_mb": experiments[name]["checkpoint"].stat().st_size / 1024**2,
    })
    del model

comparison = pd.DataFrame(comparison_rows).set_index("model")
display(comparison.round(4))
comparison.to_csv(RUN_DIR / "comparison_b1.csv")
''')
md('''
## 9. Phân tích ảnh dự đoán sai

Xem tối đa 9 lỗi của mô hình đã chọn bằng validation. Mục đích là hiểu lớp dễ nhầm,
ảnh có nhiều vật thể hoặc nền phức tạp; không sửa cấu hình dựa trên các lỗi test này.
Nếu dùng chúng để phát triển tiếp, cần một test set mới cho đánh giá cuối cùng.
''')
code('''
targets, predictions, probabilities = test_outputs[selected_name]
wrong_indices = np.flatnonzero(targets != predictions)[:9]
if len(wrong_indices) == 0:
    print("Không có ảnh dự đoán sai trên test.")
else:
    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, wrong_indices):
        path, _ = datasets["test"].samples[index]
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(f"Thật: {CLASSES[targets[index]]}\\n"
                     f"Đoán: {CLASSES[predictions[index]]} ({probabilities[index].max():.1%})", fontsize=9)
    plt.tight_layout()
    plt.savefig(RUN_DIR / "misclassified_examples.png", dpi=150)
    plt.show()
''')
md('''
## 10. Dự đoán một ảnh mới

Dùng đúng biến đổi validation/test và thứ tự nhãn trong checkpoint. Xác suất Softmax
là mức tin cậy của mô hình, chưa được hiệu chỉnh và không bảo đảm đúng với ảnh ngoài phân phối.
Thay `NEW_IMAGE_PATH` bằng ảnh cần dự đoán; mặc định bỏ qua cell dự đoán.
''')
code('''
@torch.inference_mode()
def predict_image(image_path, model_name=selected_name):
    model, checkpoint = load_best_model(model_name)
    with Image.open(image_path) as image:
        tensor = evaluation_transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    probabilities = model(tensor).softmax(1)[0].cpu().numpy()
    return pd.Series(probabilities, index=checkpoint["classes"], name="probability").sort_values(ascending=False)

NEW_IMAGE_PATH = None  # Ví dụ: PROJECT_ROOT / "my_waste.jpg"
if NEW_IMAGE_PATH is not None:
    display(predict_image(NEW_IMAGE_PATH).head(3))
''')
md('''
## 11. Nhận xét và chuẩn bị B2

Sau khi chạy, viết nhận xét dựa trên **số liệu thật**:

- Mô hình nào được chọn bằng validation macro F1? Test macro F1 và accuracy của nó là bao nhiêu?
- CNN sâu hơn có cải thiện không? Đổi lại bao nhiêu tham số và thời gian train?
- Train/validation có chênh lệch lớn không? Những lớp nào có recall thấp, thường nhầm với lớp nào?
- Kết quả này chỉ là một seed và một phép chia; chưa đủ để kết luận có ý nghĩa thống kê.
  Nếu cần độ ổn định, chạy nhiều seed với thiết kế đánh giá chốt trước và báo cáo trung bình ± độ lệch chuẩn.

**Đầu ra:** config, snapshot manifest, hai checkpoint, lịch sử học, biểu đồ,
classification report, dự đoán test và `comparison_b1.csv` trong thư mục RUN_DIR.
Đây là nền tảng cho B2: dùng đúng manifest và 9 nhãn này cho hai mô hình pretrained.
Cần phân biệt pretrained **ImageNet** và checkpoint đã train **phân loại rác**;
nếu yêu cầu checkpoint chuyên rác, phải xác minh nguồn, nhãn, giấy phép và dữ liệu huấn luyện
có trùng RealWaste test hay không trước khi so sánh. B1 không tải hoặc dùng checkpoint bên ngoài.
''')

if __name__ == "__main__":
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    output = Path(__file__).resolve().parents[1] / "notebooks" / "realwaste_b1_two_cnns.ipynb"
    nbf.validate(notebook)
    nbf.write(notebook, output)
    print(output.name)
