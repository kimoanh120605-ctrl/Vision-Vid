"""
Phát hiện đối tượng bằng mô tả văn bản (Open-Vocabulary Object Detection)
Mô hình: OWL-ViT (qua Autodistill) + Supervision để vẽ kết quả.
Không cần huấn luyện: đổi mô tả là đổi đối tượng cần tìm.

Ví dụ:
  python detect.py --source anh.jpg --prompt "a red apple=apple" --prompt "a person wearing a helmet=helmet"
  python detect.py --source video.mp4 --prompt "a cat" --prompt "a dog" --skip 3
  python detect.py --source 0 --prompt "a bottle" --show        # webcam
  python detect.py --source thu_muc_anh/ --prompt "a car"

Chế độ CẮT VẬT THỂ (--crop): lưu từng vật thể thành ảnh riêng, không xuất video vẽ khung.
  python detect.py --source video.mp4 --prompt "a person" --prompt "a bottle" --crop --skip 5 --top-k 20
  python detect.py --source anh.jpg --prompt "a car" --crop --pad 0.1
Kết quả: output/crops/<nhãn>/<tên>.png
"""
import argparse
import os
import tempfile
from pathlib import Path

import cv2
import supervision as sv
from autodistill.detection import CaptionOntology
from autodistill_owl_vit import OWLViT

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def build_model(prompts):
    """prompts: list 'mô tả=nhãn' hoặc 'mô tả'. Trả về (model, danh sách nhãn)."""
    mapping = {}
    for p in prompts:
        desc, _, label = p.partition("=")
        desc = desc.strip()
        mapping[desc] = label.strip() or desc
    model = OWLViT(ontology=CaptionOntology(mapping))
    return model, list(model.ontology.classes())


def annotate(image, detections, labels):
    texts = [
        f"{labels[int(c)]} {conf:.2f}"
        for c, conf in zip(detections.class_id, detections.confidence)
    ]
    out = sv.BoxAnnotator(thickness=2).annotate(scene=image.copy(), detections=detections)
    out = sv.LabelAnnotator(text_scale=0.6, text_thickness=2).annotate(
        scene=out, detections=detections, labels=texts
    )
    return out


INFER_SIDE = 800  # thu nhỏ khung lớn trước khi đưa vào mô hình (mô hình vốn resize về 768)


def detect_frame(model, frame, conf):
    """OWLViT trong Autodistill nhận đường dẫn ảnh -> ghi frame (đã thu nhỏ) ra file tạm,
    rồi quy hộp về kích thước khung gốc."""
    h, w = frame.shape[:2]
    k = INFER_SIDE / max(h, w)
    small = cv2.resize(frame, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else frame
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp = f.name
    try:
        cv2.imwrite(tmp, small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        det = model.predict(tmp, confidence=conf)
        if k < 1 and len(det):
            det.xyxy = det.xyxy / k
        return det
    finally:
        os.remove(tmp)


# ---------------------------------------------------------------- cắt vật thể
def safe_name(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def sharpness(img):
    """Độ nét (phương sai Laplacian) trên ảnh xám đã đưa về cạnh ngắn 128px."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    k = 128 / max(min(h, w), 1)
    g = cv2.resize(g, (max(int(w * k), 1), max(int(h * k), 1)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def quality(score, sharp, k=50.0):
    return score * sharp / (sharp + k)


def upscale_crop(img, min_side):
    h, w = img.shape[:2]
    if min_side <= 0 or min(h, w) >= min_side:
        return img
    k = min_side / min(h, w)
    return cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_LANCZOS4)


def extract_crops(frame, det, labels, pad, min_size=0, min_sharp=0):
    """Trả về list (nhãn, điểm, độ nét, crop BGR). Bỏ crop quá nhỏ / quá mờ."""
    h, w = frame.shape[:2]
    res = []
    if len(det) == 0:
        return res
    for (x1, y1, x2, y2), c, conf in zip(det.xyxy, det.class_id, det.confidence):
        if min(x2 - x1, y2 - y1) < min_size:
            continue
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        a, b = max(int(x1 - px), 0), max(int(y1 - py), 0)
        c2, d = min(int(x2 + px), w), min(int(y2 + py), h)
        if c2 - a < 8 or d - b < 8:
            continue
        crop = frame[b:d, a:c2].copy()
        sh = sharpness(crop)
        if sh < min_sharp:
            continue
        res.append((labels[int(c)], float(conf), sh, crop))
    return res


def crop_images(model, labels, paths, out_dir, conf, pad, min_size, min_sharp, up_to):
    for p in paths:
        frame = cv2.imread(str(p))
        det = model.predict(str(p), confidence=conf)
        crops = extract_crops(frame, det, labels, pad, min_size, min_sharp)
        for n, (lab, score, sh, crop) in enumerate(crops):
            d = out_dir / "crops" / safe_name(lab)
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{p.stem}_{n:03d}_c{score:.2f}_n{sh:.0f}.png"),
                        upscale_crop(crop, up_to))
        print(f"{p.name}: cắt {len(crops)} vật thể -> {out_dir / 'crops'}")


def crop_video(model, labels, source, out_dir, conf, skip, top_k, pad, max_sec, show,
               min_size, min_sharp, up_to):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    limit = int(max_sec * fps) if max_sec > 0 else float("inf")
    cands = {l: [] for l in labels}  # nhãn -> [(xếp hạng, điểm, nét, giây, crop)]
    i = 0
    while i < limit:
        if not cap.grab():            # khung bị bỏ qua: không giải mã đầy đủ -> nhanh hơn
            break
        if i % skip == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            det = detect_frame(model, frame, conf)
            for lab, score, sh, crop in extract_crops(frame, det, labels, pad, min_size, min_sharp):
                cands[lab].append((quality(score, sh), score, sh, i / fps, crop))
                if len(cands[lab]) > top_k * 3:  # cắt bớt để đỡ tốn RAM
                    cands[lab].sort(key=lambda x: -x[0])
                    del cands[lab][top_k:]
            if show:
                cv2.imshow("OVD (q de thoat)", annotate(frame, det, labels))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        i += 1
    cap.release()
    cv2.destroyAllWindows()

    for lab, items in cands.items():
        items.sort(key=lambda x: -x[0])
        kept = items[:top_k]
        d = out_dir / "crops" / safe_name(lab)
        d.mkdir(parents=True, exist_ok=True)
        for n, (_, score, sh, sec, crop) in enumerate(kept):
            cv2.imwrite(str(d / f"{safe_name(lab)}_{n:03d}_t{sec:.1f}s_c{score:.2f}_n{sh:.0f}.png"),
                        upscale_crop(crop, up_to))
        print(f"{lab}: giữ {len(kept)} ảnh -> {d}")


# ---------------------------------------------------------------- chế độ vẽ khung (cũ)
def run_images(model, labels, paths, out_dir, conf, show):
    for p in paths:
        det = model.predict(str(p), confidence=conf)
        img = annotate(cv2.imread(str(p)), det, labels)
        out = out_dir / f"{p.stem}_det.jpg"
        cv2.imwrite(str(out), img)
        print(f"{p.name}: {len(det)} đối tượng -> {out}")
        if show:
            cv2.imshow("OVD", img)
            cv2.waitKey(0)


def run_video(model, labels, source, out_dir, conf, skip, show):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = None
    if not source.isdigit():
        writer = cv2.VideoWriter(
            str(out_dir / "video_det.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
        )
    det, i = sv.Detections.empty(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % skip == 0:  # chỉ chạy mô hình mỗi `skip` khung để đỡ chậm
            det = detect_frame(model, frame, conf)
        vis = annotate(frame, det, labels)
        if writer:
            writer.write(vis)
        if show:
            cv2.imshow("OVD (q de thoat)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        i += 1
    cap.release()
    if writer:
        writer.release()
        print(f"Đã lưu: {out_dir / 'video_det.mp4'}")
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="ảnh / thư mục / video / 0 (webcam)")
    ap.add_argument("--prompt", action="append", required=True,
                    help="'mô tả' hoặc 'mô tả=nhãn' (có thể lặp lại nhiều lần)")
    ap.add_argument("--conf", type=float, default=0.15, help="ngưỡng tin cậy (0-1)")
    ap.add_argument("--skip", type=int, default=3, help="video: chạy mô hình mỗi N khung")
    ap.add_argument("--out", default="output")
    ap.add_argument("--show", action="store_true", help="hiển thị cửa sổ")
    ap.add_argument("--crop", action="store_true",
                    help="cắt từng vật thể ra ảnh riêng (output/crops/<nhãn>/)")
    ap.add_argument("--top-k", type=int, default=20,
                    help="--crop với video: số ảnh tối đa giữ lại cho mỗi nhãn")
    ap.add_argument("--pad", type=float, default=0.05,
                    help="--crop: nới viền crop theo tỉ lệ kích thước hộp (0-0.5)")
    ap.add_argument("--max-sec", type=float, default=0,
                    help="--crop với video: chỉ xử lý N giây đầu (0 = toàn bộ)")
    ap.add_argument("--min-size", type=int, default=48,
                    help="--crop: bỏ vật thể có cạnh ngắn của hộp nhỏ hơn N px")
    ap.add_argument("--min-sharp", type=float, default=40,
                    help="--crop: độ nét tối thiểu (0 = không lọc; ảnh mờ thường < 30)")
    ap.add_argument("--upscale", type=int, default=256,
                    help="--crop: phóng to crop nhỏ lên cạnh ngắn N px (0 = giữ nguyên)")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(exist_ok=True)
    model, labels = build_model(a.prompt)
    print("Nhãn:", labels)

    src = Path(a.source)
    is_video = a.source.isdigit() or src.suffix.lower() in VID_EXT
    if is_video:
        if a.crop:
            crop_video(model, labels, a.source, out_dir, a.conf, a.skip,
                       a.top_k, a.pad, a.max_sec, a.show,
                       a.min_size, a.min_sharp, a.upscale)
        else:
            run_video(model, labels, a.source, out_dir, a.conf, a.skip, a.show)
    else:
        if src.is_dir():
            paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
        else:
            paths = [src]
        if a.crop:
            crop_images(model, labels, paths, out_dir, a.conf, a.pad,
                        a.min_size, a.min_sharp, a.upscale)
        else:
            run_images(model, labels, paths, out_dir, a.conf, a.show)


if __name__ == "__main__":
    main()