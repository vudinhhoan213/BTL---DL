from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'Báo cáo BTL.pptx'
OUTPUT = ROOT / 'Báo cáo BTL - bổ sung tối ưu và giao diện web.pptx'
OUTPUT = ROOT / 'RealWaste_BTL_cap_nhat_huong_phat_trien.pptx'
SCREENSHOT = ROOT / 'web_interface_result.png'

prs = Presentation(SOURCE)
W, H = prs.slide_width, prs.slide_height
NAVY = RGBColor(18, 42, 52)
GREEN = RGBColor(28, 105, 72)
GRAY = RGBColor(95, 112, 114)
LIGHT = RGBColor(242, 247, 243)

def replace(slide, old, new):
    for shape in slide.shapes:
        if shape.has_text_frame:
            for paragraph in shape.text_frame.paragraphs:
                for run in paragraph.runs:
                    if old in run.text:
                        run.text = run.text.replace(old, new)

replace(prs.slides[21], 'kiến trúc đề xuất', 'kiến trúc ứng dụng đã triển khai')
replace(prs.slides[21], 'THIẾT KẾ · ONLINE', 'ĐÃ TRIỂN KHAI · WEB CỤC BỘ')
replace(prs.slides[21], 'React: tải ảnh và xem kết quả', 'HTML/CSS/JS: tải ảnh và xem kết quả')
replace(prs.slides[21], 'FastAPI: xử lý request / inference', 'Python HTTP server: /api/predict')
replace(prs.slides[21], 'SQLite: lịch sử (tùy phạm vi)', 'TorchScript: MobileNetV2 fine-tune')
replace(prs.slides[24], 'Hoàn thiện API + giao diện.', 'Hoàn thiện giao diện và API cục bộ.')
replace(prs.slides[23], 'chưa xác minh ứng dụng web hoạt động.', 'ứng dụng web mới được kiểm tra cục bộ với ảnh mẫu.')
replace(prs.slides[24], 'Hoàn thiện giao diện và API cục bộ.', 'Kiểm thử thêm giao diện và API cục bộ.')

replace(prs.slides[24],
        'Kiểm thử thêm giao diện và API cục bộ. Đo độ trễ toàn pipeline. Kiểm thử ảnh chụp ngoài tập dữ liệu.',
        'Đánh giá MobileNetV2 đã fine-tune trên test. Tinh chỉnh CNN, ResNet18 trên validation; đo độ trễ web và thử ảnh thực tế.')
replace(prs.slides[24],
        'Lặp nhiều seed. Fine-tune backbone. Phân tích confusion matrix, ảnh khó và hiện tượng domain shift.',
        'Lặp nhiều seed; so sánh mô hình sau tinh chỉnh. Phân tích lỗi theo lớp, hiệu chỉnh độ tin cậy và kiểm tra domain shift.')

def textbox(slide, x, y, w, h, text, size=20, bold=False, color=NAVY, align=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(.02)
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = text
    p.font.name = 'Times New Roman'
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    if align is not None: p.alignment = align
    return box

def base(title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
    textbox(slide, .74, .38, 11.5, .35, 'REALWASTE  /  HỌC SÂU VÀ ỨNG DỤNG', 16, True, GREEN)
    textbox(slide, .53, .88, 12.0, .72, title, 32, True)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.53), Inches(1.58), Inches(12.0), Inches(.025))
    line.fill.solid(); line.fill.fore_color.rgb = GREEN; line.line.fill.background()
    return slide

slide = base('Tinh chỉnh từng mô hình để so sánh công bằng')
rows = [
    ('CNN', 'Overfit sau epoch 7–8', 'Early stopping; thử giảm LR, tăng regularization và augmentation.'),
    ('ResNet18', 'Validation F1 còn tăng ở epoch 10', 'Huấn luyện thêm; giảm LR và cân nhắc mở khóa backbone.'),
    ('MobileNetV2', 'Gần chững lại ở cuối 10 epoch', 'Fine-tune backbone; chọn checkpoint bằng validation Macro F1.'),
]
for i, (name, finding, action) in enumerate(rows):
    y = 1.92 + i * 1.20
    textbox(slide, .72, y, 2.15, .42, name, 23, True, GREEN)
    textbox(slide, 3.0, y, 4.0, .55, finding, 20, True)
    textbox(slide, 7.25, y, 5.25, .74, action, 18)
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.72), Inches(y+.86), Inches(11.75), Inches(.012))
    rule.fill.solid(); rule.fill.fore_color.rgb = RGBColor(217, 227, 220); rule.line.fill.background()
textbox(slide, .72, 5.78, 11.65, .60,
        'So sánh kiến trúc: cùng split, cùng tiêu chí và ngân sách tinh chỉnh. Test chỉ dùng sau khi chốt cấu hình.',
        18, True, NAVY)

slide = base('Giao diện web: tải ảnh và xem kết quả dự đoán')
slide.shapes.add_picture(str(SCREENSHOT), Inches(.66), Inches(1.78), width=Inches(7.9))
textbox(slide, 8.85, 1.85, 3.50, .4, 'MINH HỌA THỰC TẾ', 15, True, GREEN)
textbox(slide, 8.85, 2.35, 3.50, .85, '1  Tải ảnh rác lên', 20, True)
textbox(slide, 8.85, 3.20, 3.50, .90, '2  Nhấn “Phân loại ảnh”', 20, True)
textbox(slide, 8.85, 4.15, 3.50, 1.15, '3  Xem nhãn, độ tin cậy và các lớp khác', 20, True)
textbox(slide, 8.85, 5.48, 3.50, .90, 'Chạy cục bộ với MobileNetV2 đã fine-tune.', 16, False, GRAY)

def move_last_to(index):
    ids = prs.slides._sldIdLst
    item = ids[-1]
    ids.remove(item)
    ids.insert(index, item)

# Insert tuning after original slide 21, web demo after original slide 23.
move_last_to(22)  # web demo (last) is temporarily placed here
move_last_to(21)  # tuning is placed immediately after fine-tuning slide
# Current order: 1–21, tuning, original 22, web, original 23–28.
ids = prs.slides._sldIdLst
item = ids[23]
ids.remove(item)
ids.insert(24, item)

prs.save(OUTPUT)
print('presentation saved')
print('slides:', len(prs.slides))
