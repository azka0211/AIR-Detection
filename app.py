
"""
APLIKASI DETEKSI OBJEK APD
Perbandingan YOLO11 vs Faster R-CNN
Jalankan: streamlit run app.py
"""

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image


# ============================================================
# 1. KONFIGURASI
# ============================================================

CLASS_NAMES = ["Bird", "Drone", "aircraft"]

IMG_SIZE = 512

YOLO_WEIGHTS = "Model/Yolo/best.pt"
FRCNN_WEIGHTS = "Model/Fcrnn/best.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PALETTE = [
    (255, 99, 71),
    (50, 168, 82),
    (65, 105, 225),
    (255, 193, 7),
    (156, 39, 176),
    (0, 188, 212)
]

st.set_page_config(
    page_title="Deteksi Objek AIR",
    page_icon="🔍",
    layout="wide"
)


# ============================================================
# 2. MODEL A - YOLO11
# ============================================================

class YoloDetector:

    name = "Model A - YOLO11"

    def __init__(self, weights):

        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.names = self.model.names

    def predict(self, img_rgb, conf):

        res = self.model.predict(
            img_rgb,
            conf=conf,
            imgsz=IMG_SIZE,
            device=DEVICE,
            verbose=False
        )[0]

        dets = []

        for box, c, s in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
            res.boxes.conf.cpu().numpy()
        ):

            dets.append({
                "box": box,
                "label": self.names[int(c)],
                "cid": int(c),
                "score": float(s)
            })

        return dets


# ============================================================
# 3. MODEL B - FASTER R-CNN
# SESUAI ARSITEKTUR NOTEBOOK TRAINING
# ============================================================

class FrcnnDetector:

    name = "Model B - Faster R-CNN ResNet50 FPN V2"

    def __init__(self, weights):

        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        # Membuat arsitektur sama dengan notebook training
        model = fasterrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None,
            min_size=800,
            max_size=1333
        )

        # Menyesuaikan jumlah kelas termasuk background
        in_features = model.roi_heads.box_predictor.cls_score.in_features

        model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features,
            len(CLASS_NAMES) + 1
        )

        # Memuat file model
        checkpoint = torch.load(
            weights,
            map_location=DEVICE,
            weights_only=False
        )

        # Mendukung best.pt dan ckpt.pt
        if isinstance(checkpoint, dict) and "model" in checkpoint:

            state_dict = checkpoint["model"]

        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

            state_dict = checkpoint["model_state_dict"]

        else:

            state_dict = checkpoint

        # Memuat bobot hasil training
        model.load_state_dict(state_dict, strict=True)

        self.model = model.to(DEVICE).eval()

    @torch.no_grad()
    def predict(self, img_rgb, conf):

        tensor = torch.from_numpy(
            np.ascontiguousarray(img_rgb)
        ).permute(2, 0, 1).float() / 255.0

        out = self.model([
            tensor.to(DEVICE)
        ])[0]

        dets = []

        for box, lab, score in zip(
            out["boxes"].cpu().numpy(),
            out["labels"].cpu().numpy(),
            out["scores"].cpu().numpy()
        ):

            if score < conf:
                continue

            if lab < 1 or lab > len(CLASS_NAMES):
                continue

            dets.append({
                "box": box,
                "label": CLASS_NAMES[int(lab) - 1],
                "cid": int(lab) - 1,
                "score": float(score)
            })

        return dets


# ============================================================
# 4. MEMUAT MODEL
# ============================================================

@st.cache_resource(show_spinner="Sedang memuat model...")

def load_detector(kind):

    if kind == "A":

        if not Path(YOLO_WEIGHTS).exists():

            st.error(
                f"File YOLO tidak ditemukan: {YOLO_WEIGHTS}"
            )

            st.stop()

        return YoloDetector(YOLO_WEIGHTS)

    if not Path(FRCNN_WEIGHTS).exists():

        st.error(
            f"File Faster R-CNN tidak ditemukan: {FRCNN_WEIGHTS}"
        )

        st.stop()

    return FrcnnDetector(FRCNN_WEIGHTS)


# ============================================================
# 5. MENGGAMBAR BOUNDING BOX
# ============================================================

def draw_detections(img_rgb, dets):

    out = img_rgb.copy()

    thick = max(2, round(max(out.shape[:2]) / 400))
    scale = max(0.5, max(out.shape[:2]) / 1200)

    for d in dets:

        x1, y1, x2, y2 = map(int, d["box"])

        color = PALETTE[
            d["cid"] % len(PALETTE)
        ]

        cv2.rectangle(
            out,
            (x1, y1),
            (x2, y2),
            color,
            thick
        )

        text = f'{d["label"]} {d["score"]:.2f}'

        (tw, th), bl = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            thick
        )

        y_top = max(y1 - th - bl - 4, 0)

        cv2.rectangle(
            out,
            (x1, y_top),
            (x1 + tw + 6, y_top + th + bl + 4),
            color,
            -1
        )

        cv2.putText(
            out,
            text,
            (x1 + 3, y_top + th + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            max(1, thick - 1),
            cv2.LINE_AA
        )

    return out


# ============================================================
# 6. MENGHITUNG JUMLAH OBJEK
# ============================================================

def count_per_class(dets):

    counts = {
        name: 0 for name in CLASS_NAMES
    }

    for d in dets:

        counts[d["label"]] += 1

    return pd.DataFrame({
        "Class": list(counts.keys()),
        "Jumlah": list(counts.values())
    })


# ============================================================
# 7. KONVERSI GAMBAR KE PNG
# ============================================================

def to_png_bytes(img_rgb):

    buf = io.BytesIO()

    Image.fromarray(img_rgb).save(
        buf,
        format="PNG"
    )

    return buf.getvalue()


# ============================================================
# 8. MENAMPILKAN HASIL DETEKSI
# ============================================================

def run_and_show(detector, pil_img, conf, tag):

    img_rgb = np.array(
        pil_img.convert("RGB")
    )

    # Mengukur waktu inferensi
    if DEVICE == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()

    dets = detector.predict(
        img_rgb,
        conf
    )

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    ms = (
        time.perf_counter() - t0
    ) * 1000

    result = draw_detections(
        img_rgb,
        dets
    )

    col_img, col_info = st.columns([3, 1])

    with col_img:

        st.image(
            result,
            caption=f"Hasil Deteksi - {detector.name}",
            use_container_width=True
        )

    with col_info:

        st.metric(
            "Total Objek",
            len(dets)
        )

        st.metric(
            "Waktu Inferensi",
            f"{ms:.1f} ms"
        )

        st.metric(
            "FPS",
            f"{1000 / ms:.2f}" if ms > 0 else "-"
        )

        st.caption(
            f"Perangkat: {DEVICE.upper()}"
        )

        st.markdown("### Jumlah per Class")

        df = count_per_class(dets)

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "⬇️ Unduh Hasil PNG",
            to_png_bytes(result),
            file_name=f"hasil_{tag}.png",
            mime="image/png"
        )


# ============================================================
# 9. SIDEBAR PENGATURAN
# ============================================================

st.sidebar.title("⚙️ Pengaturan")

model_choice = st.sidebar.radio(
    "Pilih Model",
    [
        "Model A - YOLO11",
        "Model B - Faster R-CNN"
    ]
)

conf = st.sidebar.slider(
    "Confidence Threshold",
    0.05,
    0.95,
    0.25,
    0.05
)

source = st.sidebar.radio(
    "Sumber Gambar",
    [
        "Upload Gambar",
        "Webcam (Ambil Foto)",
        "Webcam Real-Time"
    ]
)


# ============================================================
# 10. MEMUAT MODEL TERPILIH
# ============================================================

detector = load_detector(
    "A" if model_choice.startswith("Model A") else "B"
)


# ============================================================
# 11. TAMPILAN UTAMA
# ============================================================

st.title("🔍 SISTEM DETEKSI OBJEK")

st.subheader(
    "Perbandingan YOLO11 vs Faster R-CNN"
)

st.write(
    """
    Aplikasi ini digunakan untuk mendeteksi 
    benda terbang menggunakan metode
    Deep Learning Object Detection.
    """
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Jumlah Kelas", "3")

with col2:
    st.metric("Model", "2")

with col3:
    st.metric("Perangkat", DEVICE.upper())

st.info(
    f"Model Aktif: {detector.name} | "
    f"Threshold: {conf:.2f}"
)


# ============================================================
# 12. UPLOAD GAMBAR
# ============================================================

if source == "Upload Gambar":

    file = st.file_uploader(
        "Upload atau Drag and Drop Gambar",
        type=["jpg", "jpeg", "png"]
    )

    if file is not None:

        image = Image.open(file)

        run_and_show(
            detector,
            image,
            conf,
            Path(file.name).stem
        )


# ============================================================
# 13. WEBCAM AMBIL FOTO
# ============================================================

elif source == "Webcam (Ambil Foto)":

    shot = st.camera_input(
        "Ambil Foto Menggunakan Webcam"
    )

    if shot is not None:

        run_and_show(
            detector,
            Image.open(shot),
            conf,
            "webcam"
        )


# ============================================================
# 14. WEBCAM REAL-TIME
# ============================================================

else:

    try:

        import av

        from streamlit_webrtc import (
            RTCConfiguration,
            webrtc_streamer
        )

    except ImportError:

        st.error(
            "Install library terlebih dahulu:"
            " pip install streamlit-webrtc av"
        )

        st.stop()

    class Processor:

        def __init__(self):

            self.detector = detector
            self.conf = conf

        def recv(self, frame):

            img = frame.to_ndarray(
                format="rgb24"
            )

            dets = self.detector.predict(
                img,
                self.conf
            )

            result = draw_detections(
                img,
                dets
            )

            return av.VideoFrame.from_ndarray(
                result,
                format="rgb24"
            )

    st.info(
        "Tekan START untuk memulai deteksi webcam real-time."
    )

    ctx = webrtc_streamer(
        key=f"realtime-{model_choice}",

        video_processor_factory=Processor,

        rtc_configuration=RTCConfiguration({
            "iceServers": [
                {
                    "urls": [
                        "stun:stun.l.google.com:19302"
                    ]
                }
            ]
        }),

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        async_processing=True
    )

    if ctx.video_processor:

        ctx.video_processor.conf = conf


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.caption(
    "Sistem Deteksi Objek | YOLO11 vs Faster R-CNN"
)
