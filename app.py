"""
Giao diện web (Gradio) cho Open-Vocabulary Object Detection: tab Ảnh + tab Video (cắt vật thể).
Dùng OWL-ViT trực tiếp qua transformers (không cần autodistill).
Chạy:  python app.py   ->  mở http://127.0.0.1:7860
"""
import colorsys
import json
import os
import shutil
import tempfile

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import OwlViTForObjectDetection, OwlViTProcessor

MODEL_ID = "google/owlvit-base-patch32"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Đang tải mô hình {MODEL_ID} trên {device} ...")
processor = OwlViTProcessor.from_pretrained(MODEL_ID)
model = OwlViTForObjectDetection.from_pretrained(MODEL_ID).to(device).eval()
USE_FP16 = device == "cuda"
if device == "cpu":
    torch.set_num_threads(os.cpu_count() or 4)   # dùng hết nhân CPU
    # Thử nhanh hơn ~1.5-2x (giảm độ chính xác nhẹ): chạy `set OVD_QUANT=1` (Windows)
    # hoặc `export OVD_QUANT=1` (Linux/Mac) trước khi `python app.py`.
    if os.environ.get("OVD_QUANT") == "1":
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        print("Đã bật lượng tử hóa int8 trên CPU.")
if USE_FP16:
    model = model.half()   # GPU: nhanh gần gấp đôi, ít tốn VRAM
INFER_SIDE = 800           # thu nhỏ khung lớn trước khi đưa vào mô hình (mô hình vốn resize về 768)


# ---------------------------------------------------------------- tiện ích
def parse_prompts(text):
    """Mỗi dòng (hoặc cách nhau dấu phẩy) là một mô tả. Hỗ trợ 'mô tả=nhãn'."""
    items = []
    for part in text.replace(",", "\n").splitlines():
        part = part.strip()
        if not part:
            continue
        desc, _, label = part.partition("=")
        items.append((desc.strip(), label.strip() or desc.strip()))
    return items


def nms(boxes, scores, iou_thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def color_for(i, n):
    r, g, b = colorsys.hsv_to_rgb(i / max(n, 1), 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def get_font(size):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def sharpness(pil_img):
    """Độ nét (phương sai Laplacian) tính trên ảnh xám đã đưa về cạnh ngắn 128px."""
    g = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    k = 128 / max(min(h, w), 1)
    g = cv2.resize(g, (max(int(w * k), 1), max(int(h * k), 1)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def quality(score, sharp, k=50.0):
    """Điểm xếp hạng: kết hợp độ tin cậy và độ nét."""
    return score * sharp / (sharp + k)


def upscale_crop(img, min_side):
    """Phóng to crop nhỏ (Lanczos) cho đỡ vỡ hạt khi xem; 0 = không phóng."""
    w, h = img.size
    if min_side <= 0 or min(w, h) >= min_side:
        return img
    k = min_side / min(w, h)
    return img.resize((int(w * k), int(h * k)), Image.LANCZOS)


# ---------------------------------------------------------------- lõi mô hình
def infer(image, queries, thr, iou_thr, out_size=None):
    """Trả về list (chỉ số mô tả, điểm, (x1,y1,x2,y2)) cho 1 ảnh PIL.
    out_size=(W,H): kích thước ảnh gốc để quy hộp về (khi `image` đã được thu nhỏ)."""
    W, H = out_size or image.size
    inputs = processor(text=[queries], images=image, return_tensors="pt").to(device)
    if USE_FP16:
        inputs["pixel_values"] = inputs["pixel_values"].half()
    with torch.inference_mode():
        out = model(**inputs)
    scores_all = out.logits[0].float().sigmoid().cpu().numpy()  # (số hộp, số mô tả)
    c = out.pred_boxes[0].float().cpu().numpy()                 # cx,cy,w,h chuẩn hóa
    boxes_all = np.stack([(c[:, 0] - c[:, 2] / 2) * W, (c[:, 1] - c[:, 3] / 2) * H,
                          (c[:, 0] + c[:, 2] / 2) * W, (c[:, 1] + c[:, 3] / 2) * H], axis=1)
    dets = []
    for q in range(len(queries)):
        mask = scores_all[:, q] > thr
        if not mask.any():
            continue
        b, s = boxes_all[mask], scores_all[mask, q]
        for k in nms(b, s, iou_thr):
            dets.append((q, float(s[k]), tuple(b[k].tolist())))
    return dets


def draw(image, dets, labels):
    canvas = image.copy()
    d = ImageDraw.Draw(canvas)
    H = canvas.size[1]
    font = get_font(max(12, H // 40))
    lw = max(2, H // 300)
    for q, score, (x1, y1, x2, y2) in dets:
        color = color_for(q, len(labels))
        d.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        text = f"{labels[q]} {score:.2f}"
        l, t, r, b = d.textbbox((x1, y1), text, font=font)
        th = b - t + 4
        top = max(y1 - th, 0)
        d.rectangle([x1, top, x1 + (r - l) + 6, top + th], fill=color)
        d.text((x1 + 3, top + 1), text, fill=(0, 0, 0), font=font)
    return canvas


def prepare(prompts_text):
    items = parse_prompts(prompts_text)
    if not items:
        raise gr.Error("Hãy nhập ít nhất một mô tả (tiếng Anh).")
    return [d for d, _ in items], [l for _, l in items]


# ---------------------------------------------------------------- tab Ảnh
def detect_image(image, prompts_text, thr, iou_thr):
    if image is None:
        raise gr.Error("Hãy tải ảnh lên.")
    queries, labels = prepare(prompts_text)
    image = image.convert("RGB")
    dets = infer(image, queries, thr, iou_thr)
    rows = [[labels[q], round(s, 3), int(b[0]), int(b[1]), int(b[2]), int(b[3])]
            for q, s, b in sorted(dets, key=lambda x: -x[1])]
    return draw(image, dets, labels), rows


# ---------------------------------------------------------------- tab Video (cắt vật thể)
def detect_video_crops(video_path, prompts_text, thr, iou_thr, skip, max_seconds,
                       top_k, pad, min_size, min_sharp, up_to, progress=gr.Progress()):
    """Quét video, cắt vật thể ra ảnh riêng. Mỗi nhãn giữ top_k ảnh có điểm
    (tin cậy x độ nét) cao nhất; bỏ crop quá nhỏ / quá mờ; lưu PNG không nén."""
    if video_path is None:
        raise gr.Error("Hãy tải video lên.")
    queries, labels = prepare(prompts_text)
    top_k = int(top_k)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    limit = int(max_seconds * fps) if max_seconds > 0 else total
    total = min(total, limit)

    cands = {l: [] for l in labels}   # nhãn -> [(xếp hạng, điểm, nét, giây, crop)]
    found = {l: 0 for l in labels}    # số phát hiện đạt yêu cầu (trước khi chọn top-K)
    i = 0
    skip = int(skip)
    while i < limit:
        if not cap.grab():                 # khung bị bỏ qua: không giải mã đầy đủ -> nhanh hơn
            break
        if i % skip == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            W, H = pil.size
            sc = INFER_SIDE / max(W, H)
            small = pil.resize((int(W * sc), int(H * sc)), Image.BILINEAR) if sc < 1 else pil
            for q, score, (x1, y1, x2, y2) in infer(small, queries, thr, iou_thr, (W, H)):
                if min(x2 - x1, y2 - y1) < min_size:      # vật thể quá nhỏ trong khung
                    continue
                px, py = (x2 - x1) * pad, (y2 - y1) * pad
                box = (max(int(x1 - px), 0), max(int(y1 - py), 0),
                       min(int(x2 + px), W), min(int(y2 + py), H))
                crop = pil.crop(box)
                sh = sharpness(crop)
                if sh < min_sharp:                         # quá mờ
                    continue
                lab = labels[q]
                found[lab] += 1
                cands[lab].append((quality(score, sh), score, sh, i / fps, crop,
                                   (x1 / W, y1 / H, x2 / W, y2 / H, q)))
                if len(cands[lab]) > top_k * 3:            # cắt bớt để đỡ tốn RAM
                    cands[lab].sort(key=lambda x: -x[0])
                    del cands[lab][top_k:]
        i += 1
        if i % 10 == 0:
            progress(min(i / total, 1.0), desc=f"Khung {i}/{total}")
    cap.release()

    out_dir = tempfile.mkdtemp()
    gallery, summary, times = [], [], []   # times: giây của từng ảnh trong gallery (cùng thứ tự)
    for lab, items in cands.items():
        items.sort(key=lambda x: -x[0])
        kept = items[:top_k]
        safe = "".join(ch if ch.isalnum() else "_" for ch in lab)
        os.makedirs(os.path.join(out_dir, safe), exist_ok=True)
        for n, (_, score, sh, sec, crop, bx) in enumerate(kept):
            crop = upscale_crop(crop, int(up_to))
            name = f"{safe}_{n:03d}_t{sec:.1f}s_c{score:.2f}_n{sh:.0f}.png"
            crop.save(os.path.join(out_dir, safe, name), compress_level=3)   # PNG không mất chất lượng
            gallery.append((crop, f"{lab} {score:.2f} | nét {sh:.0f} @ {sec:.1f}s"))
            r, g, b = color_for(bx[4], len(labels))
            times.append({"t": round(sec, 3), "box": [bx[0], bx[1], bx[2], bx[3]],
                          "text": f"{lab} {score:.2f}", "color": f"#{r:02x}{g:02x}{b:02x}"})
        summary.append([lab, found[lab], len(kept)])

    zip_path = shutil.make_archive(os.path.join(tempfile.mkdtemp(), "crops"),
                                   "zip", out_dir)
    return gallery, zip_path, summary, times


def pick_time(times, evt: gr.SelectData):
    """Bấm vào ảnh trong gallery -> trả về (giây, hộp, nhãn, màu) dạng JSON."""
    i = evt.index if isinstance(evt.index, int) else evt.index[0]
    return json.dumps(times[i]) if times and 0 <= i < len(times) else ""


# JS chạy trên trình duyệt: tua video tới đúng khung, tạm dừng và vẽ hộp quanh vật thể.
# Hộp tự biến mất khi bấm phát hoặc tua đi chỗ khác.
SEEK_JS = """(payload) => {
  if (!payload) return;
  const d = JSON.parse(payload);
  const v = document.querySelector('#vid_in video');
  if (!v) return;
  const host = v.parentElement;
  if (getComputedStyle(host).position === 'static') host.style.position = 'relative';
  const clear = () => host.querySelectorAll('.ovd-box').forEach(e => e.remove());
  // gỡ các trình lắng nghe của lần bấm trước
  if (v._ovdOff) {
    v.removeEventListener('play', v._ovdOff);
    v.removeEventListener('timeupdate', v._ovdOff);
  }
  clear();

  const draw = () => {
    clear();
    const vw = v.videoWidth, vh = v.videoHeight;
    if (!vw || !vh) return;
    const cw = v.clientWidth, ch = v.clientHeight;
    const k = Math.min(cw / vw, ch / vh);          // video hiển thị kiểu "contain"
    const dw = vw * k, dh = vh * k;
    const ox = v.offsetLeft + (cw - dw) / 2, oy = v.offsetTop + (ch - dh) / 2;
    const [x1, y1, x2, y2] = d.box;
    const el = document.createElement('div');
    el.className = 'ovd-box';
    el.style.cssText = 'position:absolute;pointer-events:none;box-sizing:border-box;z-index:10;' +
      `border:3px solid ${d.color};left:${ox + x1 * dw}px;top:${oy + y1 * dh}px;` +
      `width:${(x2 - x1) * dw}px;height:${(y2 - y1) * dh}px;`;
    const tag = document.createElement('span');
    tag.textContent = d.text;
    tag.style.cssText = `position:absolute;left:-3px;bottom:100%;background:${d.color};` +
      'color:#000;font:600 12px sans-serif;padding:1px 6px;white-space:nowrap;';
    el.appendChild(tag);
    host.appendChild(el);
  };

  const off = () => {
    if (!v.paused || Math.abs(v.currentTime - d.t) > 0.5) {
      clear();
      v.removeEventListener('play', off);
      v.removeEventListener('timeupdate', off);
    }
  };
  v._ovdOff = off;

  v.pause();
  const onSeeked = () => { v.removeEventListener('seeked', onSeeked); draw();
                           v.addEventListener('play', off); v.addEventListener('timeupdate', off); };
  v.addEventListener('seeked', onSeeked);
  v.currentTime = d.t;
  v.scrollIntoView({behavior: 'smooth', block: 'center'});
}"""


# ---------------------------------------------------------------- giao diện
HELP = ("Nhập mô tả **tiếng Anh**, mỗi dòng một mô tả. "
        "Dùng `mô tả=nhãn` để đặt tên hiển thị, ví dụ `a person wearing a helmet=helmet`.")
DEFAULT_PROMPTS = "a person\na bottle\na red backpack"

with gr.Blocks(title="Open-Vocabulary Object Detection") as demo:
    gr.Markdown("# Phát hiện đối tượng bằng mô tả (OWL-ViT)\n" + HELP)
    with gr.Tab("Ảnh"):
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="Ảnh đầu vào")
                p1 = gr.Textbox(lines=4, label="Mô tả cần tìm", value=DEFAULT_PROMPTS)
                t1 = gr.Slider(0.01, 0.9, value=0.15, step=0.01, label="Ngưỡng tin cậy")
                i1 = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng NMS")
                b1 = gr.Button("Phát hiện", variant="primary")
            with gr.Column():
                o1 = gr.Image(label="Kết quả")
                tb1 = gr.Dataframe(headers=["nhãn", "điểm", "x1", "y1", "x2", "y2"],
                                   label="Danh sách phát hiện")
        b1.click(detect_image, [img, p1, t1, i1], [o1, tb1])

    with gr.Tab("Video → cắt vật thể"):
        with gr.Row():
            with gr.Column():
                vid = gr.Video(label="Video đầu vào", elem_id="vid_in")
                p2 = gr.Textbox(lines=4, label="Mô tả cần tìm", value=DEFAULT_PROMPTS)
                t2 = gr.Slider(0.01, 0.9, value=0.2, step=0.01, label="Ngưỡng tin cậy")
                i2 = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng NMS")
                sk = gr.Slider(1, 30, value=8 if device == "cuda" else 15, step=1, label="Lấy 1 khung mỗi N khung (lớn = nhanh hơn, nhỏ = nhiều khung để chọn ảnh nét)")
                ms = gr.Slider(0, 60, value=10, step=1,
                               label="Chỉ xử lý N giây đầu (0 = toàn bộ video)")
                tk = gr.Slider(1, 100, value=20, step=1,
                               label="Số ảnh tối đa giữ lại cho mỗi nhãn")
                pd = gr.Slider(0, 0.5, value=0.05, step=0.01,
                               label="Nới viền crop (% kích thước hộp)")
                ml = gr.Slider(0, 300, value=48, step=8,
                               label="Bỏ vật thể nhỏ hơn N px (cạnh ngắn của hộp)")
                sp = gr.Slider(0, 300, value=40, step=5,
                               label="Độ nét tối thiểu (0 = không lọc; ảnh mờ thường < 30)")
                up = gr.Slider(0, 1024, value=256, step=32,
                               label="Phóng to crop nhỏ lên cạnh ngắn N px (0 = giữ nguyên)")
                b2 = gr.Button("Cắt vật thể", variant="primary")
            with gr.Column():
                gal = gr.Gallery(label="Vật thể đã cắt (bấm vào ảnh để tua video tới đoạn đó)",
                                 columns=4, height=500)
                zf = gr.File(label="Tải tất cả (.zip)")
                tb2 = gr.Dataframe(headers=["nhãn", "tổng phát hiện", "số ảnh giữ lại"],
                                   label="Thống kê")
        times_state = gr.State([])
        seek = gr.Textbox(visible=False)
        b2.click(detect_video_crops, [vid, p2, t2, i2, sk, ms, tk, pd, ml, sp, up],
                 [gal, zf, tb2, times_state])
        gal.select(pick_time, times_state, seek).then(None, seek, None, js=SEEK_JS)

if __name__ == "__main__":
    demo.launch()