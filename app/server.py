"""Local RealWaste image classification app. Run: python app/server.py"""
from __future__ import annotations

import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / "artifacts/exported_model"
MODEL_PATH = EXPORT_DIR / "realwaste_mobilenet_v2.pt"
METADATA_PATH = EXPORT_DIR / "metadata.json"
MAX_IMAGE_BYTES = 10 * 1024 * 1024

LABEL_VI = {
    "Cardboard": "Bìa carton",
    "Food Organics": "Rác hữu cơ thực phẩm",
    "Glass": "Thủy tinh",
    "Metal": "Kim loại",
    "Miscellaneous Trash": "Rác hỗn hợp",
    "Paper": "Giấy",
    "Plastic": "Nhựa",
    "Textile Trash": "Vải và dệt may",
    "Vegetation": "Thực vật",
}


def load_predictor():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    model = torch.jit.load(io.BytesIO(MODEL_PATH.read_bytes()), map_location="cpu").eval()
    preprocess = transforms.Compose([
        transforms.Resize(metadata["resize_shorter_side"]),
        transforms.CenterCrop(metadata["image_size"]),
        transforms.ToTensor(),
        transforms.Normalize(metadata["imagenet_mean"], metadata["imagenet_std"]),
    ])
    return model, metadata, preprocess


MODEL, METADATA, PREPROCESS = load_predictor()


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, value):
        self.send_bytes(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/":
            self.send_bytes(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/styles.css":
            self.send_bytes(200, (Path(__file__).parent / "styles.css").read_bytes(), "text/css; charset=utf-8")
        elif self.path == "/app.js":
            self.send_bytes(200, (Path(__file__).parent / "app.js").read_bytes(), "text/javascript; charset=utf-8")
        elif self.path == "/api/model":
            self.send_json(200, {
                "model": METADATA["model_name"],
                "validation_macro_f1": METADATA["validation_macro_f1"],
                "classes": METADATA["classes"],
            })
        else:
            self.send_json(404, {"error": "Không tìm thấy trang."})

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_json(404, {"error": "Không tìm thấy API."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size < 1 or size > MAX_IMAGE_BYTES:
            self.send_json(413, {"error": "Ảnh phải nhỏ hơn 10 MB."})
            return
        if not self.headers.get("Content-Type", "").startswith("image/"):
            self.send_json(415, {"error": "Vui lòng chọn tệp ảnh."})
            return
        try:
            raw = self.rfile.read(size)
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                if image.width * image.height > 30_000_000:
                    raise ValueError("Ảnh quá lớn; vui lòng chọn ảnh dưới 30 megapixel.")
                tensor = PREPROCESS(image.convert("RGB")).unsqueeze(0)
            with torch.inference_mode():
                probabilities = torch.softmax(MODEL(tensor), dim=1)[0].tolist()
            ranked = sorted(zip(METADATA["classes"], probabilities), key=lambda item: item[1], reverse=True)
            self.send_json(200, {
                "predictions": [
                    {"label": label, "label_vi": LABEL_VI.get(label, label), "probability": probability}
                    for label, probability in ranked
                ]
            })
        except (UnidentifiedImageError, OSError):
            self.send_json(400, {"error": "Không đọc được ảnh này."})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})


if __name__ == "__main__":
    host, port = "127.0.0.1", 8000
    print(f"RealWaste app: http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
