"""
Giao diện web (Gradio) cho Open-Vocabulary Object Detection: tab Ảnh + tab Video (cắt vật thể).
Dùng OWL-ViT trực tiếp qua transformers (không cần autodistill).
Chạy:  python app.py   ->  mở http://127.0.0.1:7860
"""
import colorsys
import io
import json
import os
import re
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import cv2
import gradio as gr
import numpy as np
import requests
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import OwlViTForObjectDetection, OwlViTProcessor

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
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
STOP = threading.Event()   # nút "Dừng" bật cờ này; vòng lặp video kiểm tra và dừng sớm


def request_stop():
    STOP.set()


def detect_video_crops(video_path, prompts_text, thr, iou_thr, skip, max_seconds,
                       top_k, pad, min_size, min_sharp, up_to, progress=gr.Progress()):
    """Quét video, cắt vật thể ra ảnh riêng. Mỗi nhãn giữ top_k ảnh có điểm
    (tin cậy x độ nét) cao nhất; bỏ crop quá nhỏ / quá mờ; lưu PNG không nén."""
    if video_path is None:
        raise gr.Error("Hãy tải video lên.")
    queries, labels = prepare(prompts_text)
    top_k = int(top_k)
    STOP.clear()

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
        if STOP.is_set():                  # người dùng bấm "Dừng": giữ lại kết quả đã có
            gr.Info("Đã dừng - hiển thị kết quả đã xử lý được.")
            break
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


# ---------------------------------------------------------------- lấy ảnh từ link
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
MAX_IMG_BYTES = 25 * 1024 * 1024   # bỏ ảnh > 25 MB
MAX_URL_IMAGES = 200               # tối đa số ảnh lấy từ link mỗi lần
MIN_URL_SIDE = 64                  # bỏ icon/ảnh quá nhỏ (cạnh ngắn < 64 px)


def _largest_from_srcset(srcset):
    best, best_w = None, -1.0
    for part in srcset.split(","):
        bits = part.strip().split()
        if not bits:
            continue
        try:
            w = float(bits[1][:-1]) if len(bits) > 1 else 0.0
        except ValueError:
            w = 0.0
        if w >= best_w:
            best, best_w = bits[0], w
    return best


class _ImgLinks(HTMLParser):
    """Gom link ảnh trong trang HTML: <img>, <source srcset>, <a href=...jpg>, og:image."""

    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        a = {k: v for k, v in attrs if v}
        if tag in ("img", "source"):
            for k in ("src", "data-src", "data-original", "data-lazy-src"):
                if a.get(k):
                    self.urls.append(a[k])
            ss = a.get("srcset") or a.get("data-srcset")
            if ss:
                big = _largest_from_srcset(ss)
                if big:
                    self.urls.append(big)
        elif tag == "a" and a.get("href"):
            if Path(urlparse(a["href"]).path).suffix.lower() in IMG_EXT:
                self.urls.append(a["href"])
        elif tag == "meta" and (a.get("property") in ("og:image", "twitter:image")
                                or a.get("name") in ("og:image", "twitter:image")):
            if a.get("content"):
                self.urls.append(a["content"])


def _is_img_url(u):
    return Path(urlparse(u).path).suffix.lower() in IMG_EXT


def fetch_url_images(urls_text, progress=None):
    """Mỗi link là ảnh trực tiếp hoặc trang web chứa nhiều ảnh.
    Trả về (list Path đã tải, {Path: link nguồn}, ghi chú)."""
    links = [u for u in (urls_text or "").split() if u.lower().startswith(("http://", "https://"))]
    if not links:
        return [], {}, ""
    cands, notes = [], []          # cands: (url ảnh, referer)
    for n, u in enumerate(links):
        if progress:
            progress(0, desc=f"Đọc link {n + 1}/{len(links)}")
        if _is_img_url(u):
            cands.append((u, None))
            continue
        try:
            r = requests.get(u, headers=HTTP_HEADERS, timeout=20)
            r.raise_for_status()
        except Exception as e:
            notes.append(f"không mở được {u[:60]} ({type(e).__name__})")
            continue
        if r.headers.get("content-type", "").startswith("image/"):
            cands.append((u, None))
        else:
            p = _ImgLinks()
            try:
                p.feed(r.text)
            except Exception:
                pass
            found = 0
            for l in p.urls:
                if l.startswith("data:"):
                    continue
                full = urljoin(r.url, l.strip())
                if full.lower().startswith(("http://", "https://")) \
                        and not full.lower().split("?")[0].endswith(".svg"):
                    cands.append((full, r.url))
                    found += 1
            if found == 0:
                notes.append(f"không thấy ảnh nào trong {u[:60]} "
                             "(trang tải ảnh bằng JavaScript thì chưa đọc được)")

    seen, uniq = set(), []
    for c in cands:
        if c[0] not in seen:
            seen.add(c[0])
            uniq.append(c)
    uniq = uniq[:MAX_URL_IMAGES]

    out_dir = Path(tempfile.mkdtemp(prefix="album_urls_"))

    def download(item):
        idx, (url, ref) = item
        if STOP.is_set():
            return None
        try:
            h = dict(HTTP_HEADERS)
            if ref:
                h["Referer"] = ref
            r = requests.get(url, headers=h, timeout=25, stream=True)
            r.raise_for_status()
            if int(r.headers.get("content-length") or 0) > MAX_IMG_BYTES:
                return None
            data = b""
            for chunk in r.iter_content(1 << 16):
                data += chunk
                if len(data) > MAX_IMG_BYTES:
                    return None
            im = Image.open(io.BytesIO(data))
            if min(im.size) < MIN_URL_SIDE:
                return None
            ext = Path(urlparse(url).path).suffix.lower()
            if ext not in IMG_EXT:
                ext = ".jpg" if (im.format or "").upper() == "JPEG" else f".{(im.format or 'png').lower()}"
            stem = re.sub(r"[^\w\-]+", "_", Path(urlparse(url).path).stem)[:40] or "img"
            path = out_dir / f"{idx:03d}_{stem}{ext}"
            path.write_bytes(data)
            return path, url
        except Exception:
            return None

    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, res in enumerate(ex.map(download, enumerate(uniq))):
            if progress:
                progress(k / max(len(uniq), 1), desc=f"Tải ảnh từ link {k + 1}/{len(uniq)}")
            if res:
                results.append(res)
    paths = [p for p, _ in results]
    sources = {p: u for p, u in results}
    if len(uniq) - len(results) > 0:
        notes.append(f"bỏ {len(uniq) - len(results)} ảnh (lỗi tải, quá nhỏ hoặc không phải ảnh)")
    return paths, sources, "; ".join(notes)


# ---------------------------------------------------------------- tab Album ảnh
def collect_paths(files, folder):
    """Gộp ảnh tải lên + ảnh trong thư mục (đệ quy), bỏ trùng, giữ thứ tự."""
    paths = []
    for f in files or []:
        p = f if isinstance(f, str) else getattr(f, "name", None)
        if p and Path(p).suffix.lower() in IMG_EXT:
            paths.append(Path(p))
    folder = (folder or "").strip().strip('"').strip("'")
    if folder:
        d = Path(folder).expanduser()
        if not d.is_dir():
            raise gr.Error(f"Không tìm thấy thư mục: {folder}")
        paths += sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)
    seen, out = set(), []
    for p in paths:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def search_album(files, folder, urls_text, prompts_text, thr, iou_thr, mode, max_show,
                 progress=gr.Progress()):
    """Quét từng ảnh trong album, giữ ảnh có chứa vật thể khớp mô tả, xếp theo điểm giảm dần."""
    queries, labels = prepare(prompts_text)
    STOP.clear()
    paths = collect_paths(files, folder)
    url_paths, sources, url_note = fetch_url_images(urls_text, progress)
    paths += url_paths
    if not paths:
        raise gr.Error("Không có ảnh nào: hãy tải ảnh lên, nhập thư mục hoặc dán link ảnh."
                       + (f" ({url_note})" if url_note else ""))

    need_all = str(mode).startswith("Tất cả")
    hits, scanned = [], 0   # hits: (điểm, đường dẫn, ảnh đã vẽ hộp, số hộp, nhãn khớp)
    for n, p in enumerate(paths):
        if STOP.is_set():
            gr.Info("Đã dừng - hiển thị kết quả đã quét được.")
            break
        progress(n / len(paths), desc=f"Ảnh {n + 1}/{len(paths)}: {p.name}")
        try:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception as e:
            print("Bỏ qua ảnh lỗi:", p, e)
            continue
        scanned += 1
        k = 1024 / max(im.size)
        disp = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS) if k < 1 else im
        k2 = INFER_SIDE / max(disp.size)
        small = disp.resize((int(disp.width * k2), int(disp.height * k2)), Image.BILINEAR) if k2 < 1 else disp
        dets = infer(small, queries, thr, iou_thr, disp.size)

        best = {}
        for q, sc, _ in dets:
            best[q] = max(best.get(q, 0.0), sc)
        if need_all:
            ok = len(best) == len(queries)
            score = min(best.values()) if ok else 0.0
        else:
            ok = bool(best)
            score = max(best.values()) if ok else 0.0
        if ok:
            hits.append((score, p, draw(disp, dets, labels), len(dets),
                         ", ".join(labels[q] for q in sorted(best))))

    hits.sort(key=lambda x: -x[0])
    if max_show and max_show > 0:
        hits = hits[:int(max_show)]

    out_dir = tempfile.mkdtemp()
    gallery, rows = [], []
    for rank, (score, p, vis, cnt, labs) in enumerate(hits):
        gallery.append((vis, f"{p.name} · {score:.2f}"))
        rows.append([p.name, round(score, 3), cnt, labs, sources.get(p, str(p))])
        shutil.copy(p, os.path.join(out_dir, f"{rank:03d}_{score:.2f}_{p.name}"))
    zip_path = (shutil.make_archive(os.path.join(tempfile.mkdtemp(), "album_matches"), "zip", out_dir)
                if hits else None)

    status = (f"**{len(hits)}** ảnh phù hợp trong **{scanned}** ảnh đã quét."
              if hits else f"Không có ảnh nào khớp trong {scanned} ảnh đã quét. "
                           "Thử hạ ngưỡng tin cậy hoặc đổi mô tả.")
    if url_paths:
        status += f"  \nĐã lấy **{len(url_paths)}** ảnh từ link."
    if url_note:
        status += f"  \n_Lưu ý: {url_note}._"
    return gallery, status, zip_path, rows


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
DEFAULT_PROMPTS = "a person\na bottle\na red backpack"

THEME = gr.themes.Base(
    primary_hue="blue",
    secondary_hue="cyan",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Space Grotesk"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
)

# Bảng màu: ink #0B1020 (nền) · panel #121A2E · line #243053 · text #E8ECF8 · accent #4D7CFF · scan #38E8FF
CSS = """
:root, .dark, body, .gradio-container {
  --ink: #0B1020; --panel: #121A2E; --panel-2: #182240; --line: #243053;
  --text: #E8ECF8; --muted: #8F9BBD; --accent: #4D7CFF; --scan: #38E8FF;

  --body-background-fill: var(--ink);
  --background-fill-primary: var(--panel);
  --background-fill-secondary: var(--panel-2);
  --block-background-fill: var(--panel);
  --panel-background-fill: var(--panel);
  --block-border-color: var(--line);
  --border-color-primary: var(--line);
  --body-text-color: var(--text);
  --body-text-color-subdued: var(--muted);
  --block-title-text-color: var(--text);
  --block-label-text-color: var(--muted);
  --block-label-background-fill: var(--panel-2);
  --input-background-fill: var(--ink);
  --input-background-fill-focus: var(--ink);
  --input-border-color: var(--line);
  --input-border-color-focus: var(--accent);
  --color-accent: var(--accent);
  --slider-color: var(--accent);
  --button-secondary-background-fill: var(--panel-2);
  --button-secondary-text-color: var(--text);
  --table-even-background-fill: var(--panel);
  --table-odd-background-fill: var(--panel-2);
  --table-border-color: var(--line);
}
.gradio-container {
  max-width: 1440px !important;
  background:
    radial-gradient(1100px 380px at 8% -12%, rgba(77, 124, 255, .20), transparent 62%),
    radial-gradient(800px 300px at 100% 0%, rgba(56, 232, 255, .08), transparent 60%),
    var(--ink) !important;
  color: var(--text);
}

/* tiêu đề */
.hero { display: flex; align-items: flex-end; justify-content: space-between;
        gap: 16px; flex-wrap: wrap; padding: 6px 2px 14px; }
.hero h1 { margin: 0; font-size: 1.9rem; font-weight: 600; letter-spacing: -0.02em; color: var(--text); }
.hero p { margin: 6px 0 0; color: var(--muted); max-width: 70ch; line-height: 1.55; font-size: .95rem; }
.hero code { font-family: var(--font-mono); color: var(--scan); background: rgba(56,232,255,.08);
             padding: 1px 6px; border-radius: 4px; }
.chip { font-family: var(--font-mono); font-size: .8rem; color: var(--muted);
        border: 1px solid var(--line); background: var(--panel); border-radius: 999px;
        padding: 6px 12px; display: inline-flex; align-items: center; gap: 8px; white-space: nowrap; }
.chip::before { content: ""; width: 7px; height: 7px; border-radius: 50%;
                background: var(--scan); box-shadow: 0 0 8px var(--scan); }

/* khung ngắm 4 góc quanh vùng ảnh/video/kết quả */
.hud { position: relative; }
.hud::before {
  content: ""; position: absolute; inset: 8px; pointer-events: none; z-index: 6;
  --c: var(--scan); --l: 18px; --t: 2px;
  background:
    linear-gradient(var(--c), var(--c)) 0 0 / var(--l) var(--t) no-repeat,
    linear-gradient(var(--c), var(--c)) 0 0 / var(--t) var(--l) no-repeat,
    linear-gradient(var(--c), var(--c)) 100% 0 / var(--l) var(--t) no-repeat,
    linear-gradient(var(--c), var(--c)) 100% 0 / var(--t) var(--l) no-repeat,
    linear-gradient(var(--c), var(--c)) 0 100% / var(--l) var(--t) no-repeat,
    linear-gradient(var(--c), var(--c)) 0 100% / var(--t) var(--l) no-repeat,
    linear-gradient(var(--c), var(--c)) 100% 100% / var(--l) var(--t) no-repeat,
    linear-gradient(var(--c), var(--c)) 100% 100% / var(--t) var(--l) no-repeat;
}

/* tab */
button[role="tab"] { font-weight: 500; color: var(--muted) !important; border: none !important;
                     border-bottom: 2px solid transparent !important; background: transparent !important; }
button[role="tab"][aria-selected="true"] { color: var(--text) !important; border-bottom-color: var(--accent) !important; }
.tab-nav, .tabs > div:first-child { border-bottom: 1px solid var(--line) !important; }

/* khung thu gọn (có mũi tên) */
.fold { border: 1px solid var(--line) !important; background: var(--panel) !important; border-radius: 8px !important; }
.fold > .label-wrap, .fold .label-wrap { padding: 11px 14px; font-weight: 600; color: var(--text); }
.fold .label-wrap .icon, .fold .label-wrap svg { color: var(--scan); }
.fold .label-wrap:hover { background: var(--panel-2); border-radius: 8px; }

/* ô nhập, thanh trượt */
textarea, input[type="number"], input[type="text"] { font-family: var(--font-mono) !important; font-size: .9rem !important; }
textarea:focus, input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(77,124,255,.22) !important; }
input[type="range"] { accent-color: var(--accent); }
span.info, .block .info { color: var(--muted) !important; }

/* nút */
button.primary { background: linear-gradient(135deg, #4D7CFF, #3A5BFF) !important; border: none !important;
                 color: #fff !important; font-weight: 600 !important; letter-spacing: .01em;
                 box-shadow: 0 6px 20px -8px rgba(77,124,255,.8); transition: transform .12s, box-shadow .12s; }
button.primary:hover { transform: translateY(-1px); box-shadow: 0 10px 24px -8px rgba(77,124,255,.95); }
button.stop { background: transparent !important; border: 1px solid #F0556E !important; color: #FF8CA0 !important;
              font-weight: 600 !important; }
button.stop:hover { background: rgba(240,85,110,.12) !important; }
button:focus-visible, [role="tab"]:focus-visible { outline: 2px solid var(--scan) !important; outline-offset: 2px; }

/* gallery & bảng */
.thumbnail-item, .grid-wrap img { border-radius: 6px; }
table { font-family: var(--font-mono); font-size: .85rem; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

HEADER = f"""
<div class="hero">
  <div>
    <h1>Tìm vật thể bằng mô tả</h1>
    <p>Nhập mô tả <b>tiếng Anh</b>, mỗi dòng một mô tả. Dùng <code>mô tả=nhãn</code> để đặt tên hiển thị,
       ví dụ <code>a person wearing a helmet=helmet</code>.</p>
  </div>
  <div class="chip">{device.upper()} · {MODEL_ID.split('/')[-1]}</div>
</div>
"""

# Gradio >= 6: theme/css truyền vào launch(); Gradio 4-5: truyền vào Blocks()
GR6 = int(gr.__version__.split(".")[0]) >= 6
STYLE = {"theme": THEME, "css": CSS}

with gr.Blocks(title="Open-Vocabulary Object Detection", **({} if GR6 else STYLE)) as demo:
    gr.HTML(HEADER)

    # ============================================================ Tab 1: phát hiện vật thể
    with gr.Tab("Phát hiện vật thể"):
        with gr.Tabs():
            # ------------------------------------------------------------ Ảnh
            with gr.Tab("Ảnh"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        img = gr.Image(type="pil", label="Ảnh đầu vào", elem_classes=["hud"])
                        p1 = gr.Textbox(lines=4, label="Mô tả cần tìm", value=DEFAULT_PROMPTS)
                        with gr.Accordion("Ngưỡng phát hiện", open=True, elem_classes=["fold"]):
                            t1 = gr.Slider(0.01, 0.9, value=0.15, step=0.01, label="Ngưỡng tin cậy",
                                           info="Cao = ít kết quả nhưng chắc hơn")
                            i1 = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng NMS",
                                           info="Thấp = loại các hộp chồng nhau mạnh hơn")
                        with gr.Row():
                            b1 = gr.Button("Phát hiện", variant="primary", scale=3)
                            s1 = gr.Button("Dừng", variant="stop", scale=1)
                    with gr.Column(scale=5):
                        o1 = gr.Image(label="Kết quả", elem_classes=["hud"])
                        tb1 = gr.Dataframe(headers=["nhãn", "điểm", "x1", "y1", "x2", "y2"],
                                           label="Danh sách phát hiện")
                ev1 = b1.click(detect_image, [img, p1, t1, i1], [o1, tb1])
                s1.click(None, None, None, cancels=[ev1])

            # ------------------------------------------------------------ Video
            with gr.Tab("Video → cắt vật thể"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        vid = gr.Video(label="Video đầu vào", elem_id="vid_in", elem_classes=["hud"])
                        p2 = gr.Textbox(lines=4, label="Mô tả cần tìm", value=DEFAULT_PROMPTS)
                        with gr.Accordion("Ngưỡng phát hiện", open=True, elem_classes=["fold"]):
                            t2 = gr.Slider(0.01, 0.9, value=0.2, step=0.01, label="Ngưỡng tin cậy",
                                           info="Cao = ít kết quả nhưng chắc hơn")
                            i2 = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng NMS",
                                           info="Thấp = loại các hộp chồng nhau mạnh hơn")
                        with gr.Accordion("Lấy mẫu khung hình", open=False, elem_classes=["fold"]):
                            sk = gr.Slider(1, 30, value=8 if device == "cuda" else 15, step=1,
                                           label="Lấy mẫu mỗi N khung",
                                           info="Lớn = nhanh hơn · nhỏ = nhiều khung để chọn ảnh nét")
                            ms = gr.Slider(0, 60, value=10, step=1, label="Chỉ xử lý N giây đầu",
                                           info="0 = toàn bộ video")
                            tk = gr.Slider(1, 100, value=20, step=1, label="Số ảnh tối đa mỗi nhãn")
                        with gr.Accordion("Chất lượng ảnh cắt", open=False, elem_classes=["fold"]):
                            pd = gr.Slider(0, 0.5, value=0.05, step=0.01, label="Nới viền crop",
                                           info="Tỉ lệ theo kích thước hộp")
                            ml = gr.Slider(0, 300, value=48, step=8, label="Bỏ vật thể nhỏ hơn (px)",
                                           info="Tính theo cạnh ngắn của hộp")
                            sp = gr.Slider(0, 300, value=40, step=5, label="Độ nét tối thiểu",
                                           info="0 = không lọc · ảnh mờ thường dưới 30")
                            up = gr.Slider(0, 1024, value=256, step=32, label="Phóng to crop nhỏ (px)",
                                           info="Cạnh ngắn tối thiểu của ảnh lưu · 0 = giữ nguyên")
                        with gr.Row():
                            b2 = gr.Button("Cắt vật thể", variant="primary", scale=3)
                            s2 = gr.Button("Dừng", variant="stop", scale=1)
                    with gr.Column(scale=5):
                        gal = gr.Gallery(label="Vật thể đã cắt · bấm vào ảnh để tua video tới đoạn đó",
                                         columns=4, height=520, elem_classes=["hud"])
                        zf = gr.File(label="Tải tất cả (.zip)")
                        tb2 = gr.Dataframe(headers=["nhãn", "tổng phát hiện", "số ảnh giữ lại"],
                                           label="Thống kê")
                times_state = gr.State([])
                seek = gr.Textbox(visible=False)
                b2.click(detect_video_crops, [vid, p2, t2, i2, sk, ms, tk, pd, ml, sp, up],
                         [gal, zf, tb2, times_state])
                s2.click(request_stop, None, None)
                gal.select(pick_time, times_state, seek).then(None, seek, None, js=SEEK_JS)

    # ============================================================ Tab 2: album
    with gr.Tab("Tìm trong album ảnh"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=4):
                alb_files = gr.File(label="Album ảnh (chọn nhiều ảnh)", file_count="multiple",
                                    file_types=["image"], elem_classes=["hud"])
                alb_dir = gr.Textbox(label="Hoặc đường dẫn thư mục trên máy",
                                     placeholder=r"D:\Anh\Du_lich_2024",
                                     info="Quét cả thư mục con · dùng chung được với ảnh tải lên và link")
                alb_urls = gr.Textbox(lines=3, label="Hoặc dán link ảnh / link trang web",
                                      placeholder="https://example.com/anh1.jpg\nhttps://example.com/album",
                                      info="Mỗi dòng một link · link trang web sẽ tự lấy các ảnh trong trang")
                p3 = gr.Textbox(lines=3, label="Mô tả cần tìm", value="a dog\na red car")
                with gr.Accordion("Ngưỡng phát hiện", open=True, elem_classes=["fold"]):
                    t3 = gr.Slider(0.01, 0.9, value=0.2, step=0.01, label="Ngưỡng tin cậy",
                                   info="Cao = ít ảnh nhưng khớp chắc hơn")
                    i3 = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng NMS",
                                   info="Thấp = loại các hộp chồng nhau mạnh hơn")
                with gr.Accordion("Cách khớp & hiển thị", open=False, elem_classes=["fold"]):
                    md3 = gr.Radio(["Bất kỳ mô tả", "Tất cả mô tả"], value="Bất kỳ mô tả",
                                   label="Ảnh được chọn khi chứa",
                                   info="Bất kỳ: có ít nhất 1 mô tả · Tất cả: có đủ mọi mô tả")
                    mx3 = gr.Slider(0, 500, value=100, step=10, label="Số ảnh tối đa hiển thị",
                                    info="0 = hiển thị tất cả ảnh khớp")
                with gr.Row():
                    b3 = gr.Button("Tìm ảnh", variant="primary", scale=3)
                    s3 = gr.Button("Dừng", variant="stop", scale=1)
            with gr.Column(scale=5):
                st3 = gr.Markdown("Tải album lên và nhập mô tả, kết quả sắp xếp từ khớp nhất tới ít khớp.")
                gal3 = gr.Gallery(label="Ảnh phù hợp · bấm vào ảnh để xem lớn", columns=4,
                                  height=560, elem_classes=["hud"])
                zf3 = gr.File(label="Tải ảnh gốc đã chọn (.zip)")
                tb3 = gr.Dataframe(headers=["tên file", "điểm", "số hộp", "nhãn khớp", "đường dẫn / link"],
                                   label="Danh sách")
        b3.click(search_album, [alb_files, alb_dir, alb_urls, p3, t3, i3, md3, mx3], [gal3, st3, zf3, tb3])
        s3.click(request_stop, None, None)


if __name__ == "__main__":
    demo.launch(**(STYLE if GR6 else {}))