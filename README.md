# Phát hiện đối tượng qua mô tả (Open-Vocabulary Detection)

## Cài đặt
```
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Lần chạy đầu sẽ tải trọng số OWL-ViT (~vài trăm MB), cần Internet.

## Chạy
```
python detect.py --source anh.jpg --prompt "a red apple=apple" --prompt "a person wearing a helmet=helmet"
python detect.py --source 0 --prompt "a water bottle" --show
python detect.py --source video.mp4 --prompt "a car" --skip 5
```
Kết quả lưu trong thư mục `output/`.

## Mẹo để kết quả tốt
- Viết mô tả bằng **tiếng Anh**, ngắn gọn, dạng "a photo of a ..." / "a red backpack".
- Dùng cú pháp `mô tả=nhãn` để mô tả dài nhưng nhãn hiển thị gọn.
- Giảm `--conf` (0.05–0.1) nếu bỏ sót, tăng (0.3) nếu nhiều nhận nhầm.
- Chạy CPU sẽ chậm: dùng `--skip` lớn hơn cho video, hoặc dùng GPU / Google Colab.

## Cách hoạt động (để đưa vào báo cáo)
1. Backbone sinh các hộp ứng viên (region proposal).
2. Mã hóa vùng ảnh bằng image encoder (kiểu CLIP).
3. Mã hóa mô tả văn bản bằng text encoder.
4. Tính độ tương đồng vùng–văn bản, gán nhãn có điểm cao nhất.
# Vision-Vid
