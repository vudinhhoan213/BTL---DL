"""Build an editable RealWaste report; inspect and preview the saved PPTX.

Usage: python presentations/realwaste-report/src/build_report.py
Pillow previews are package-based approximations, not PowerPoint render parity.
"""
from __future__ import annotations

import io
import json
import math
import textwrap
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont, ImageOps
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
DECK = HERE.parent
ROOT = HERE.parents[2]
SCRATCH = DECK / "scratch"
OUTPUT = DECK / "output"
for folder in (SCRATCH, OUTPUT, SCRATCH / "previews"):
    folder.mkdir(parents=True, exist_ok=True)
CONTENT = json.loads((HERE / "content.json").read_text(encoding="utf-8"))
REPORT = json.loads((ROOT / "data/processed/RealWaste/dataset_report.json").read_text(encoding="utf-8"))
DATA = ROOT / "realwaste-main/RealWaste"
P = CONTENT["palette"]
WHITE = "FFFFFF"
FONT = "Segoe UI"
FONT_NORMAL = Path("C:/Windows/Fonts/segoeui.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/segoeuib.ttf")
WIDTH, HEIGHT = 13.333333, 7.5
SCALE = 144
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
prs.core_properties.title = CONTENT["title"]
prs.core_properties.subject = CONTENT["subtitle"]
prs.core_properties.author = "Nhóm bài tập lớn Học sâu và ứng dụng 2"
prs.core_properties.keywords = "RealWaste, CNN, ResNet18, MobileNetV2, image classification"


def rgb(color):
    return RGBColor.from_string(color)


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_NORMAL), round(size * SCALE / 72))


def wrapped(text, width, size, bold=False):
    f = font(size, bold)
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            attempt = f"{line} {word}".strip()
            if line and f.getlength(attempt) > width * SCALE:
                lines.append(line)
                line = word
            else:
                line = attempt
        lines.append(line)
    return "\n".join(lines)


def txt(slide, text, x, y, w, size=24, bold=False, color=None, align="left", name=None):
    text = wrapped(text, w, size, bold)
    count = text.count("\n") + 1
    h = count * size * 1.2 / 72 + .07
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = name or f"text-{len(slide.shapes)}"
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = rgb(color or P["ink"])
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = Pt(size * 1.2)
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
    return h


def rect(slide, x, y, w, h, color, name="plane"):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.name = name
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)
    shape.line.fill.background()
    return shape


def photo(slide, label, x, y, w, h):
    # Use only train images, selected by the persisted manifest.
    import csv
    with (ROOT / "data/processed/RealWaste/split_manifest.csv").open(encoding="utf-8", newline="") as handle:
        row = next(r for r in csv.DictReader(handle) if r["label"] == label and r["split"] == "train")
    path = DATA / row["path"]
    with Image.open(path) as img:
        crop = ImageOps.fit(img.convert("RGB"), (round(w * SCALE), round(h * SCALE)), method=Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        crop.save(stream, format="PNG")
    stream.seek(0)
    slide.shapes.add_picture(stream, Inches(x), Inches(y), Inches(w), Inches(h))


def footer(slide, number, source=""):
    rect(slide, .65, 6.88, 12.02, .012, "CAD3CA", "footer-rule")
    source = source.replace("notebooks/waste_classification_pipeline.ipynb", "Notebook pipeline RealWaste")
    txt(slide, source or "REALWASTE · HỌC SÂU VÀ ỨNG DỤNG 2", .65, 7.03, 11.25, 10.5, color=P["muted"], name="source")
    txt(slide, f"{number:02d}", 12.1, 6.99, .55, 12, color=P["muted"], align="right", name="page-number")


def header(slide, spec, number):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(P["paper"])
    txt(slide, "NGHIÊN CỨU PHÂN LOẠI RÁC", .65, .29, 10, 10.5, color=P["green"], bold=True, name="section-label")
    title = spec["title"]
    if spec["type"] == "capacity":
        title = "MobileNetV2: ít tham số hơn ResNet18 khoảng 5 lần"
    txt(slide, title, .65, .67, 12, 30, True, name="slide-title")
    footer(slide, number, spec.get("source", ""))


def callout(slide, value, y=6.02, color=None):
    rect(slide, .65, y + .03, .045, .5, color or P["accent"], "callout-marker")
    txt(slide, value, .85, y, 11.65, 18, bold=True, color=color or P["green"], name="callout")


def bullets(slide, values, x=.85, y=1.95, w=11.6, size=24, gap=.28):
    for i, value in enumerate(values):
        txt(slide, "•", x - .22, y, .18, size, color=P["green"], name=f"bullet-{i}")
        h = txt(slide, value, x, y, w, size, name=f"body-{i}")
        y += h + gap
    return y


def table(slide, headers, rows, widths, x=.65, y=2.02, row_height=.66, size=19):
    full_width = sum(widths)
    for row_index, row in enumerate([headers, *rows]):
        yy = y + row_index * row_height
        if row_index == 0:
            rect(slide, x, yy, full_width, row_height, P["ink"], "table-header")
        elif row_index % 2:
            rect(slide, x, yy, full_width, row_height, "E9EDE5", "table-row")
        xx = x
        for col_index, (value, ww) in enumerate(zip(row, widths)):
            txt(slide, str(value), xx + .13, yy + .15, ww - .26, size,
                bold=(row_index == 0 or col_index == 0),
                color=WHITE if row_index == 0 else P["ink"],
                name=f"table-r{row_index}-c{col_index}")
            xx += ww


def native_chart(slide, categories, values, x, y, w, h, chart_type=XL_CHART_TYPE.BAR_CLUSTERED):
    data = CategoryChartData()
    data.categories = categories
    data.add_series("Số ảnh", values)
    chart = slide.shapes.add_chart(chart_type, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    chart.has_legend = False
    chart.chart_style = 10
    chart.font.name = FONT
    chart.font.size = Pt(15)
    plot = chart.plots[0]
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.font.name = FONT
    labels.font.size = Pt(14)
    labels.font.color.rgb = rgb(P["ink"])
    labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for i, point in enumerate(chart.series[0].points):
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = rgb(P["accent"] if values[i] == max(values) else P["green"])
        point.format.line.fill.background()
    chart.category_axis.tick_labels.font.name = FONT
    chart.category_axis.tick_labels.font.size = Pt(14)
    chart.category_axis.tick_labels.font.color.rgb = rgb(P["ink"])
    chart.category_axis.reverse_order = True
    chart.category_axis.format.line.fill.background()
    chart.value_axis.minimum_scale = 0
    chart.value_axis.maximum_scale = 1000
    chart.value_axis.tick_labels.font.name = FONT
    chart.value_axis.tick_labels.font.size = Pt(12)
    chart.value_axis.has_major_gridlines = True
    chart.value_axis.major_gridlines.format.line.color.rgb = rgb("D6DED4")
    chart.value_axis.format.line.fill.background()
    return chart


def flow(slide, labels, y=2.15, sublabels=None):
    n = len(labels)
    gap = .36
    w = (12 - gap * (n - 1)) / n
    for i, label in enumerate(labels):
        x = .65 + i * (w + gap)
        rect(slide, x, y, w, 1.2, "E5ECE2", "diagram-stage")
        txt(slide, label, x + .12, y + .25, w - .24, 20, True, align="center", name=f"stage-{i}")
        if i < n - 1:
            txt(slide, "→", x + w + .035, y + .35, .3, 20, color=P["green"], name=f"arrow-{i}")
        if sublabels:
            txt(slide, sublabels[i], x, y + 1.48, w, 16, color=P["muted"], align="center", name=f"stage-caption-{i}")


for number, spec in enumerate(CONTENT["slides"], 1):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    kind = spec["type"]
    if kind == "cover":
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = rgb(P["ink"])
        txt(slide, "HỌC SÂU VÀ ỨNG DỤNG 2 / BÁO CÁO BÀI TẬP LỚN", .65, .42, 12, 13, color="C4D7C2", bold=True)
        txt(slide, spec["title"], .65, 1.15, 12, 44, True, WHITE, name="cover-title")
        txt(slide, spec["subtitle"], .68, 3.14, 12, 24, color="DBE6D8", name="cover-subtitle")
        txt(slide, "Bài toán · Dữ liệu · Mô hình · Thiết kế đánh giá", .68, 3.79, 12, 18, color="C4D7C2")
        for i, label in enumerate(("Plastic", "Metal", "Vegetation")):
            photo(slide, label, .65 + i * 4.05, 4.72, 3.92, 1.72)
        txt(slide, "Ảnh: RealWaste (CC BY-NC-SA 4.0) · Kết quả thực nghiệm trên 705 ảnh test", .65, 6.86, 12, 12, color="C4D7C2")
    else:
        header(slide, spec, number)
        if kind == "agenda":
            for i, value in enumerate(spec["body"]):
                txt(slide, value[:2], .7, 1.95 + i * .95, .9, 30, True, P["green"])
                txt(slide, value[4:], 1.85, 2.02 + i * .95, 10.6, 26)
        elif kind == "problem":
            photo(slide, "Cardboard", .65, 2.05, 3.15, 3.25)
            txt(slide, "Ảnh RGB", .65, 5.47, 3.15, 17, align="center")
            txt(slide, "→", 4, 3.18, .7, 35, color=P["green"])
            bullets(slide, spec["body"], 5.05, 2.0, 7.3, 23, .3)
            callout(slide, spec["callout"])
        elif kind == "questions":
            for i, value in enumerate(spec["body"]):
                txt(slide, f"Q{i+1}", .65, 1.93 + i * 1.14, .8, 25, True, P["green"])
                txt(slide, value, 1.7, 1.93 + i * 1.14, 10.6, 25)
            callout(slide, spec["callout"])
        elif kind == "source":
            bullets(slide, spec["body"], .85, 1.95, 7, 23, .3)
            photo(slide, "Food Organics", 8.6, 2.0, 4.05, 3.45)
            callout(slide, spec["callout"])
        elif kind == "gallery":
            classes = list(REPORT["classes"])
            for i, label in enumerate(classes):
                x, y = .65 + (i % 3) * 4.05, 1.78 + (i // 3) * 1.63
                photo(slide, label, x, y, 3.83, 1.17)
                txt(slide, label, x, y + 1.21, 3.83, 16, True, name=f"class-{i}")
        elif kind == "distribution":
            labels = list(REPORT["classes"])
            values = [REPORT["class_counts"][label]["used_images"] for label in labels]
            native_chart(slide, labels, values, .55, 1.85, 8.15, 4.7)
            txt(slide, "4.715", 9.02, 2.0, 3.55, 46, True, P["green"])
            txt(slide, "ảnh hợp lệ", 9.05, 2.86, 3.5, 21)
            txt(slide, "Lớp lớn nhất / nhỏ nhất", 9.05, 4.02, 3.5, 18, color=P["muted"])
            txt(slide, "2,78 lần", 9.05, 4.52, 3.5, 31, True, P["green"])
        elif kind == "cleaning":
            for i, value in enumerate(spec["body"]):
                txt(slide, f"{i+1:02d}", .65, 1.88 + i * .88, .65, 23, True, P["green"])
                txt(slide, value, 1.55, 1.88 + i * .88, 10.9, 23)
            callout(slide, spec["callout"])
        elif kind == "split":
            table(slide, ["Tập dữ liệu", "Số ảnh", "Vai trò"], [
                ["Train", "3.301", "Cập nhật trọng số"],
                ["Validation", "709", "Chọn checkpoint / mô hình"],
                ["Test", "705", "Đánh giá cuối cùng"],
            ], [3.1, 2.1, 6.8], row_height=.8, size=23)
            callout(slide, spec["callout"])
        elif kind == "preprocess":
            txt(slide, "Chung: RGB → tensor 224×224 → chuẩn hóa ImageNet", .65, 1.9, 12, 23, True)
            txt(slide, "TRAIN", .65, 2.9, 5.6, 22, True, P["green"])
            bullets(slide, ["Crop ngẫu nhiên nhẹ", "Lật ngang, xoay ±10°", "Thay đổi màu nhẹ"], .87, 3.52, 5.25, 23, .22)
            txt(slide, "VALIDATION / TEST", 7.0, 2.9, 5.6, 22, True, P["green"])
            bullets(slide, ["Resize cạnh ngắn 256", "Center crop 224×224", "Biến đổi cố định"], 7.22, 3.52, 5.15, 23, .22)
            callout(slide, "Chỉ augment train sau khi chia tập; kiểm tra biến đổi bằng quan sát ảnh.")
        elif kind == "models":
            table(slide, ["Mô hình", "Khởi tạo", "Vai trò"], [
                ["CNN", "Ngẫu nhiên", "Baseline học từ đầu"],
                ["ResNet18", "ImageNet", "Chuyển giao đặc trưng"],
                ["MobileNetV2", "ImageNet", "So sánh chi phí / chất lượng"],
            ], [3, 3, 6], row_height=.78, size=22)
            callout(slide, spec["callout"])
        elif kind == "cnn":
            flow(slide, ["Conv 32\nReLU + Pool", "Conv 64\nReLU + Pool", "Conv 128\nReLU + Pool", "GAP\nLinear → 9"], y=2.22)
            txt(slide, "Tích chập trích xuất đặc trưng → pooling giảm chiều → phân loại", .65, 4.38, 12, 23)
            callout(slide, spec["callout"])
        elif kind == "resnet":
            txt(slide, "F(x) + x", .65, 2.02, 4.0, 49, True, P["green"])
            txt(slide, "Residual connection", .68, 3.12, 4.1, 20, color=P["muted"])
            bullets(slide, spec["body"], 5.2, 1.95, 7.05, 23, .32)
            callout(slide, spec["callout"])
        elif kind == "mobile":
            flow(slide, ["1×1\nExpansion", "3×3\nDepthwise", "1×1\nLinear projection"], y=2.03)
            txt(slide, "Backbone ImageNet → Dropout → Linear 1280→9", .65, 4.15, 12, 25, True)
            txt(slide, "Đóng băng backbone, chỉ học classifier mới ở cấu hình mặc định.", .65, 4.98, 12, 22)
            callout(slide, spec["callout"])
        elif kind == "training":
            bullets(slide, spec["body"], .88, 1.92, 11.6, 23, .27)
            callout(slide, spec["callout"])
        elif kind == "metrics":
            table(slide, ["Chỉ số", "Câu hỏi cần trả lời"], [
                ["Accuracy", "Bao nhiêu ảnh được dự đoán đúng?"],
                ["Precision / Recall", "Dự đoán đúng và bao phủ từng lớp ra sao?"],
                ["Macro F1", "Chất lượng trung bình khi 9 lớp ngang nhau?"],
                ["Weighted F1", "Chất lượng trung bình theo số ảnh mỗi lớp?"],
            ], [3.35, 8.65], row_height=.68, size=20)
            callout(slide, spec["callout"])
        elif kind == "protocol":
            bullets(slide, spec["body"], .88, 1.95, 11.5, 23, .27)
            callout(slide, spec["callout"])
        elif kind == "capacity":
            table(slide, ["Mô hình", "Tổng tham số", "Trainable mặc định"], [
                ["CNN", "94.409", "94.409"],
                ["ResNet18", "11.181.129", "4.617"],
                ["MobileNetV2", "2.235.401", "11.529"],
            ], [3.6, 4.1, 4.3], row_height=.85, size=23)
            callout(slide, "Ít tham số không tự động đồng nghĩa với nhanh hơn hoặc chính xác hơn.")
        elif kind == "results":
            txt(slide, "Kết quả cùng lần chạy · test 705 ảnh", .65, 1.88, 12, 22, True, P["green"])
            table(slide, ["Mô hình", "Accuracy", "Macro F1", "Forward ms/ảnh"], [
                ["CNN", "46,38%", "46,09%", "20,70"],
                ["ResNet18", "80,85%", "81,21%", "42,22"],
                ["MobileNetV2", "83,55%", "83,79%", "25,20"],
            ], [3, 3, 3, 3], y=2.65, row_height=.65, size=19)
            callout(slide, spec["callout"])
        elif kind in {"analysis", "limitations", "next", "appendix"}:
            bullets(slide, spec["body"], .88, 1.95, 11.5, 23, .28)
            if spec.get("callout"):
                callout(slide, spec["callout"])
        elif kind == "closing":
            bullets(slide, spec["body"], .88, 2.0, 11.5, 25, .4)
            callout(slide, spec["callout"])
        elif kind == "references":
            sources = CONTENT["sources"]
            items = [
                (sources[0]["title"], sources[0]["url"]),
                (sources[1]["title"], sources[1]["url"]),
                (sources[2]["title"], sources[2]["url"]),
                ("Torchvision: ResNet18 và MobileNetV2", "docs.pytorch.org/vision/stable/models/"),
                ("Nguồn nội bộ", "Notebook pipeline · dataset_report.json · split_manifest.csv"),
            ]
            for i, (title, url) in enumerate(items):
                y = 1.85 + i * .9
                txt(slide, title, .65, y, 12, 19, True)
                txt(slide, url, .65, y + .38, 12, 14, color=P["green"])
        else:
            bullets(slide, spec["body"])
    notes = spec.get("notes", "")
    if spec.get("source"):
        notes += "\n\nNguồn: " + spec["source"]
    if kind in {"references", "source", "resnet", "mobile", "models"}:
        notes += "\n\n" + "\n".join(f"{s['id']}: {s['url']}" for s in CONTENT["sources"])
    slide.notes_slide.notes_text_frame.text = notes

PPTX = OUTPUT / "Bao_cao_phan_loai_rac_RealWaste_ket_qua.pptx"
prs.save(PPTX)


def get_text_style(shape):
    p = shape.text_frame.paragraphs[0]
    f = p.runs[0].font if p.runs else p.font
    size = (f.size or p.font.size or Pt(20)).pt
    bold = bool(f.bold if f.bold is not None else p.font.bold)
    color = P["ink"]
    for candidate in (f, p.font):
        try:
            if candidate.color.rgb is not None:
                color = str(candidate.color.rgb)
                break
        except (AttributeError, TypeError):
            continue
    return size, bold, color, p.alignment


def validate_and_preview():
    """Reopen final OpenXML; check bounds/fit/collisions; preview saved objects."""
    saved = Presentation(PPTX)
    issues = []
    for number, slide in enumerate(saved.slides, 1):
        try:
            bg = str(slide.background.fill.fore_color.rgb)
        except (AttributeError, TypeError):
            bg = P["paper"]
        canvas = Image.new("RGB", (round(WIDTH * SCALE), round(HEIGHT * SCALE)), f"#{bg}")
        draw = ImageDraw.Draw(canvas)
        text_boxes = []
        for shape in slide.shapes:
            x, y, w, h = [v / 914400 for v in (shape.left, shape.top, shape.width, shape.height)]
            bounds = [round(v * SCALE) for v in (x, y, x + w, y + h)]
            if x < -.005 or y < -.005 or x + w > WIDTH + .01 or y + h > HEIGHT + .01:
                issues.append(f"Slide {number}: out of bounds: {shape.name}")
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                with Image.open(io.BytesIO(shape.image.blob)) as pic:
                    image = pic.convert("RGB").resize((bounds[2]-bounds[0], bounds[3]-bounds[1]), Image.Resampling.LANCZOS)
                    canvas.paste(image, bounds[:2])
            elif shape.has_chart:
                # Rebuild the native saved chart as a preview image, preserving embedded values.
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                chart = shape.chart
                categories = [c.label for c in chart.plots[0].categories]
                values = list(chart.series[0].values)
                plt.rcParams["font.family"] = FONT
                fig, ax = plt.subplots(figsize=(w, h), dpi=SCALE)
                fig.patch.set_facecolor(f"#{bg}")
                ax.set_facecolor(f"#{bg}")
                bars = ax.barh(categories, values, color=[f"#{P['accent'] if v == max(values) else P['green']}" for v in values])
                ax.invert_yaxis()
                ax.bar_label(bars, padding=4, fontsize=12)
                ax.set_xlim(0, 1000)
                ax.tick_params(labelsize=12, length=0)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.grid(axis="x", color="#D6DED4", linewidth=.5)
                ax.set_axisbelow(True)
                fig.tight_layout(pad=.4)
                stream = io.BytesIO()
                fig.savefig(stream, format="png")
                plt.close(fig)
                stream.seek(0)
                with Image.open(stream) as pic:
                    canvas.paste(pic.convert("RGB").resize((bounds[2]-bounds[0], bounds[3]-bounds[1])), bounds[:2])
            elif shape.has_text_frame and shape.text:
                size, bold, color, align = get_text_style(shape)
                f = font(size, bold)
                spacing = round(size * SCALE / 72 * 1.2)
                lines = shape.text.split("\n")
                for i, line in enumerate(lines):
                    xx = bounds[0]
                    line_width = f.getlength(line)
                    if line_width > w * SCALE + 2:
                        issues.append(f"Slide {number}: text width overflow: {shape.name}")
                    if align == PP_ALIGN.CENTER:
                        xx += (w * SCALE - line_width) / 2
                    elif align == PP_ALIGN.RIGHT:
                        xx += w * SCALE - line_width
                    draw.text((xx, bounds[1]+i*spacing), line, font=f, fill=f"#{color}", anchor="lt")
                if len(lines)*spacing > h*SCALE+2:
                    issues.append(f"Slide {number}: text height overflow: {shape.name}")
                text_boxes.append((x, y, x+w, y+h, shape.name))
            else:
                try:
                    color = str(shape.fill.fore_color.rgb)
                    draw.rectangle(bounds, fill=f"#{color}")
                except (AttributeError, TypeError):
                    pass
        for i, a in enumerate(text_boxes):
            for b in text_boxes[i+1:]:
                if min(a[2], b[2])-max(a[0], b[0]) > .025 and min(a[3], b[3])-max(a[1], b[1]) > .025:
                    issues.append(f"Slide {number}: text boxes intersect: {a[4]} / {b[4]}")
        canvas.save(SCRATCH / "previews" / f"slide_{number:02d}.png")
    with ZipFile(PPTX) as z:
        assert z.testzip() is None
        slide_xml = [z.read(name).decode() for name in z.namelist() if name.startswith("ppt/slides/slide") and name.endswith(".xml")]
        if any('type="sldNum"' in xml or 'Slide Number' in xml for xml in slide_xml):
            issues.append("Unexpected native slide-number placeholder")
        chart_count = sum(name.startswith("ppt/charts/chart") and name.endswith(".xml") for name in z.namelist())
        notes_count = sum(name.startswith("ppt/notesSlides/notesSlide") and name.endswith(".xml") for name in z.namelist())
    thumbnails = []
    for i in range(1, len(saved.slides)+1):
        with Image.open(SCRATCH / "previews" / f"slide_{i:02d}.png") as img:
            thumbs = img.resize((480, 270))
            thumbnails.append(thumbs.copy())
    for start in range(0, len(thumbnails), 6):
        montage = Image.new("RGB", (960, 810), "#DDE4DB")
        for j, thumb in enumerate(thumbnails[start:start+6]):
            montage.paste(thumb, ((j%2)*480, (j//2)*270))
        montage.save(SCRATCH / f"contact_{start//6+1}.png")
    previews = [Image.open(SCRATCH / "previews" / f"slide_{i:02d}.png").convert("RGB") for i in range(1,len(saved.slides)+1)]
    previews[0].save(SCRATCH / "Bao_cao_RealWaste_preview.pdf", save_all=True, append_images=previews[1:], resolution=SCALE)
    for image in previews:
        image.close()
    result = {"slides": len(saved.slides), "native_charts": chart_count, "notes_slides": notes_count,
              "issues": issues, "pptx": str(PPTX),
              "validation": "Reopened saved PPTX; ZIP/OpenXML, bounds, measured text fit, text intersections.",
              "preview": "Pillow preview from saved PPTX; native chart data rendered with matplotlib.",
              "powerpoint_parity": "Not checked: no headless Office-compatible renderer installed."}
    (SCRATCH / "qa_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"slides": len(saved.slides), "native_charts": chart_count, "notes_slides": notes_count, "issues": issues}, ensure_ascii=False))
    if issues:
        raise SystemExit("QA issues detected. Fix the source and rebuild.")


if __name__ == "__main__":
    validate_and_preview()
