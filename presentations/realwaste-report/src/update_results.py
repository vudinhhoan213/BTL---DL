"""Refresh the report source from the completed, single-run comparison."""
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
run = root / 'artifacts/realwaste_comparison/20261130_105117_601940'
content_path = here / 'content.json'
content = json.loads(content_path.read_text(encoding='utf-8'))
rows = list(csv.DictReader((run / 'comparison.csv').open(encoding='utf-8', newline='')))
assert {r['model'] for r in rows} == {'cnn', 'resnet18', 'mobilenet_v2'}
config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
assert config['manifest_sha256'] == '255c7af122a9a6ee3821ec36e2073c9135619a4ca55cc87aa400090e527a263c'

updates = {
    'results': {
        'title': 'Kết quả test: MobileNetV2 dẫn đầu cả accuracy và macro F1',
        'body': ['Cùng một phép chia và cấu hình; mỗi mô hình được chọn checkpoint bằng validation macro F1.',
                 'MobileNetV2: accuracy 83,55%; macro F1 83,79% trên 705 ảnh test.',
                 'ResNet18: accuracy 80,85%; macro F1 81,21%. CNN: 46,38%; 46,09%.'],
        'callout': 'MobileNetV2 cao hơn ResNet18 2,57 điểm macro F1 trên test.',
        'source': 'artifacts/realwaste_comparison/20261130_105117_601940/comparison.csv',
        'notes': 'Kết quả một lần chạy, seed 42; không có khoảng tin cậy. Forward ms/ảnh là thời gian forward theo batch, không gồm I/O hoặc tiền xử lý.'},
    'analysis': {
        'title': 'Phân tích lỗi: Miscellaneous Trash còn khó nhất',
        'body': ['MobileNetV2 đạt F1 0,838 trên 9 lớp; lớp Miscellaneous Trash thấp nhất: F1 0,720.',
                 'Vegetation đạt F1 0,898; Paper 0,882; Food Organics 0,875.',
                 'Xem confusion matrix và ảnh dự đoán sai để xác định cặp nhầm lẫn cụ thể.',
                 'Chênh lệch train/validation cần được đọc từ learning curves của cùng lần chạy.'],
        'callout': 'Kết luận lỗi theo lớp dựa trên classification report của MobileNetV2.',
        'source': 'artifacts/realwaste_comparison/20261130_105117_601940/mobilenet_v2_classification_report.csv'},
    'next': {
        'title': 'Bước tiếp theo: kiểm tra độ ổn định và khả năng triển khai',
        'body': ['Lặp nhiều seed để ước lượng độ biến thiên của accuracy và macro F1.',
                 'Phân tích ảnh sai ở Miscellaneous Trash và các cặp lớp dễ nhầm.',
                 'Đo độ trễ toàn pipeline trên thiết bị đích, kể cả đọc và tiền xử lý ảnh.',
                 'Thử fine-tune backbone với phép chia và tiêu chí chọn mô hình đã chốt.']},
    'closing': {
        'title': 'Kết luận: MobileNetV2 là lựa chọn tốt nhất trong lần chạy này',
        'body': ['Trên 705 ảnh test, MobileNetV2 đạt accuracy 83,55% và macro F1 83,79%.',
                 'Checkpoint 8,76 MB; forward 25,20 ms/ảnh theo phép đo batch hiện tại.',
                 'Cần lặp seed và kiểm tra trên dữ liệu ngoài trước khi khái quát kết quả.'],
        'callout': 'Lựa chọn dựa trên validation macro F1; test dùng để báo cáo kết quả cuối.',
        'source': 'artifacts/realwaste_comparison/20261130_105117_601940/comparison.csv'},
    'appendix': {
        'title': 'Phụ lục · dữ liệu của lần chạy hoàn chỉnh',
        'body': ['Run: 20261130_105117_601940; seed 42; 10 epoch; batch size 32.',
                 'Ba mô hình dùng cùng split manifest, 9 lớp và 705 ảnh test.',
                 'Đối chiếu comparison.csv, history CSV, báo cáo lớp và confusion matrix trong cùng thư mục.',
                 'Config và manifest snapshot được lưu cùng artifacts để truy vết.']},
}
for slide in content['slides']:
    slide.update(updates.get(slide['type'], {}))
content_path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

builder = here / 'build_report.py'
source = builder.read_text(encoding='utf-8')
source = source.replace('Báo cáo phương pháp, chưa có kết quả test đầy đủ', 'Kết quả thực nghiệm trên 705 ảnh test')
start = source.index('        elif kind == "results":')
end = source.index('        elif kind in {"analysis", "limitations", "next", "appendix"}:', start)
replacement = '''        elif kind == "results":
            txt(slide, "Kết quả cùng lần chạy · test 705 ảnh", .65, 1.88, 12, 22, True, P["green"])
            table(slide, ["Mô hình", "Accuracy", "Macro F1", "Forward ms/ảnh"], [
                ["CNN", "46,38%", "46,09%", "20,70"],
                ["ResNet18", "80,85%", "81,21%", "42,22"],
                ["MobileNetV2", "83,55%", "83,79%", "25,20"],
            ], [3, 3, 3, 3], y=2.65, row_height=.65, size=19)
            callout(slide, spec["callout"])
'''
source = source[:start] + replacement + source[end:]
builder.write_text(source, encoding='utf-8')
print('Updated presentation source from completed run')
