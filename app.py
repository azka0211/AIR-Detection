"""
APLIKASI DETEKSI OBJEK + KENDALI RELAY ESP32
Perbandingan YOLO11 vs Faster R-CNN
Jalankan: streamlit run app.py

Pemetaan label -> relay (urutan CLASS_NAMES):
    Bird   -> Relay 1
    Drone -> Relay 2
    Aircraft   -> Relay 3

Format perintah ke ESP32 (via pyserial): 3 karakter, 1 = ON, 0 = OFF
    contoh "101" -> Relay 1 dan 3 ON, Relay 2 OFF
"""

import io
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import serial
import serial.tools.list_ports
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

# --- Konfigurasi relay / serial ---
BAUDRATE = 115200
JUMLAH_RELAY = len(CLASS_NAMES)   # 3 relay: indeks relay = indeks class

PALETTE = [
    (255, 99, 71),
    (50, 168, 82),
    (65, 105, 225),
    (255, 193, 7),
    (156, 39, 176),
    (0, 188, 212)
]

st.set_page_config(
    page_title="Deteksi Objek APD",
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
# 5. KONTROLER RELAY (PYSERIAL -> ESP32)
# ============================================================

class RelayController:
    """
    Mengelola koneksi serial ke ESP32 dan status 3 relay.

    - Anti-spam   : perintah HANYA dikirim jika berbeda dari perintah
                    terakhir yang sudah terkirim.
    - Jeda mati   : relay baru dimatikan jika labelnya tidak terdeteksi
                    selama `hold_s` detik (bukan langsung saat 1 frame kosong).
    - Aman thread : dipakai oleh thread webcam real-time dan thread Streamlit.
    """

    def __init__(self):

        self.lock = threading.RLock()

        self.ser = None
        self.port = None
        self.error = ""

        self.state = [False] * JUMLAH_RELAY
        self.last_seen = [-1e9] * JUMLAH_RELAY

        self.last_sent = None
        self.last_ack = ""
        self.latency_ms = None
        self.send_count = 0

    # ---------- koneksi ----------

    @property
    def connected(self):

        return self.ser is not None and self.ser.is_open

    def connect(self, port):

        with self.lock:

            self.disconnect(send_off=False)

            try:

                self.ser = serial.Serial(
                    port,
                    BAUDRATE,
                    timeout=0.1,
                    write_timeout=1
                )

                self.port = port

                # ESP32 reset otomatis saat port dibuka, tunggu sampai siap
                time.sleep(2)

                self.ser.reset_input_buffer()

                self.error = ""
                self.last_sent = None

                # Mulai dari kondisi semua relay mati
                self.state = [False] * JUMLAH_RELAY
                self.last_seen = [-1e9] * JUMLAH_RELAY
                self._send(self._command())

                return self.connected

            except (serial.SerialException, OSError) as e:

                self.ser = None
                self.port = None
                self.error = self._friendly_error(port, e)

                return False

    def disconnect(self, send_off=True):

        with self.lock:

            if self.connected and send_off:

                try:
                    self.state = [False] * JUMLAH_RELAY
                    self.last_seen = [-1e9] * JUMLAH_RELAY
                    self._send(self._command())
                except Exception:
                    pass

            if self.ser is not None:

                try:
                    self.ser.close()
                except Exception:
                    pass

            self.ser = None
            self.last_sent = None

    @staticmethod
    def _friendly_error(port, e):

        msg = str(e).lower()

        if "permission" in msg or "access is denied" in msg or "busy" in msg:

            return (
                f"Port {port} sedang dipakai program lain "
                "(mis. Serial Monitor Arduino IDE). Tutup dulu, lalu coba lagi."
            )

        if (
            "could not open" in msg
            or "no such file" in msg
            or "cannot find" in msg
            or "filenotfound" in msg
        ):

            return (
                f"Port {port} tidak ditemukan. Periksa kabel USB ESP32 "
                "dan pilih port yang benar."
            )

        return f"Gagal membuka port {port}: {e}"

    # ---------- logika relay ----------

    def _command(self):

        return "".join("1" if s else "0" for s in self.state)

    def update(self, detected_ids, hold_s):
        """
        detected_ids : himpunan indeks relay (0..2) yang labelnya terdeteksi
        hold_s       : jeda detik sebelum relay dimatikan (0 = langsung)
        """

        now = time.monotonic()

        with self.lock:

            for i in range(JUMLAH_RELAY):

                if i in detected_ids:
                    self.last_seen[i] = now

                self.state[i] = (
                    i in detected_ids
                    or (hold_s > 0 and (now - self.last_seen[i]) < hold_s)
                )

            self._send(self._command())

    def _send(self, cmd):

        # Tidak terhubung -> tidak ada yang dikirim
        if not self.connected:
            return False

        # ANTI-SPAM: jangan kirim data yang sama berulang-ulang
        if cmd == self.last_sent:
            return True

        try:

            t0 = time.perf_counter()

            self.ser.write((cmd + "\n").encode())
            self.ser.flush()

            # Tunggu ACK dari ESP32 (maks 0.3 detik) untuk ukur latensi
            ack = ""
            deadline = time.perf_counter() + 0.3

            while time.perf_counter() < deadline:

                line = self.ser.readline().decode(errors="ignore").strip()

                if line.startswith("ACK") or line.startswith("ERR"):
                    ack = line
                    break

            self.latency_ms = (time.perf_counter() - t0) * 1000
            self.last_ack = ack or "(tidak ada balasan)"
            self.last_sent = cmd
            self.send_count += 1
            self.error = ""

            return True

        except (serial.SerialException, OSError) as e:

            # Kabel dicabut / ESP mati di tengah jalan
            self.error = (
                "Koneksi ke ESP32 terputus. Periksa kabel USB, "
                f"lalu hubungkan ulang. ({e})"
            )

            try:
                self.ser.close()
            except Exception:
                pass

            self.ser = None
            self.last_sent = None

            return False

    def snapshot(self):

        with self.lock:

            return {
                "connected": self.connected,
                "port": self.port,
                "error": self.error,
                "state": list(self.state),
                "last_sent": self.last_sent,
                "last_ack": self.last_ack,
                "latency_ms": self.latency_ms,
                "send_count": self.send_count,
            }


@st.cache_resource
def get_relay():

    return RelayController()


relay = get_relay()


def detected_relay_ids(dets):
    """Ubah daftar deteksi menjadi himpunan indeks relay (Bird=0, Drone=1, aircraft=2)."""

    return {
        CLASS_NAMES.index(d["label"])
        for d in dets
        if d["label"] in CLASS_NAMES
    }


def render_relay_status():
    """Menampilkan status koneksi dan status ON/OFF tiap relay."""

    s = relay.snapshot()

    if s["connected"]:
        st.success(f"ESP32 terhubung ({s['port']})")
    else:
        st.warning(
            "ESP32 belum terhubung - relay tidak dikendalikan. "
            "Hubungkan dari sidebar."
        )

    if s["error"]:
        st.error(s["error"])

    cols = st.columns(JUMLAH_RELAY)

    for i, col in enumerate(cols):

        with col:

            st.metric(
                f"Relay {i + 1} ({CLASS_NAMES[i]})",
                "🟢 ON" if s["state"][i] else "⚫ OFF"
            )

    lat = (
        f"{s['latency_ms']:.1f} ms"
        if s["latency_ms"] is not None
        else "-"
    )

    st.caption(
        f"Perintah terakhir: {s['last_sent'] or '-'} | "
        f"Balasan ESP32: {s['last_ack'] or '-'} | "
        f"Latensi kirim sampai ACK: {lat} | "
        f"Total perintah terkirim: {s['send_count']}"
    )


# ============================================================
# 6. MENGGAMBAR BOUNDING BOX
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
# 7. MENGHITUNG JUMLAH OBJEK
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
# 8. KONVERSI GAMBAR KE PNG
# ============================================================

def to_png_bytes(img_rgb):

    buf = io.BytesIO()

    Image.fromarray(img_rgb).save(
        buf,
        format="PNG"
    )

    return buf.getvalue()


# ============================================================
# 9. MENAMPILKAN HASIL DETEKSI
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

    # Kirim perintah relay (gambar diam -> tanpa jeda, langsung sesuai deteksi)
    if relay_enabled:
        relay.update(detected_relay_ids(dets), 0)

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

    if relay_enabled:

        st.markdown("### Status Relay")

        render_relay_status()


# ============================================================
# 10. SIDEBAR PENGATURAN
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

# ---------- Pengaturan relay ----------

st.sidebar.divider()
st.sidebar.subheader("🔌 Kontrol Relay ESP32")

relay_enabled = st.sidebar.checkbox(
    "Aktifkan kontrol relay",
    value=True
)

hold_s = st.sidebar.slider(
    "Jeda mati relay (detik)",
    0.0,
    10.0,
    2.0,
    0.5,
    help="Relay baru mati setelah labelnya tidak terdeteksi selama jeda ini "
         "(berlaku untuk webcam real-time)."
)

ports = [p.device for p in serial.tools.list_ports.comports()]

port_choice = st.sidebar.selectbox(
    "Port Serial",
    ports if ports else ["(tidak ada port terdeteksi)"]
)

port_manual = st.sidebar.text_input(
    "Atau ketik manual",
    placeholder="mis. COM3 atau /dev/ttyUSB0"
)

port_final = port_manual.strip() or (port_choice if ports else "")

btn1, btn2 = st.sidebar.columns(2)

if btn1.button("Hubungkan", use_container_width=True):

    if not port_final:

        st.sidebar.error(
            "Tidak ada port serial. Colok ESP32 ke USB atau ketik port manual."
        )

    else:

        with st.sidebar:

            with st.spinner("Menghubungkan ke ESP32..."):

                relay.connect(port_final)

if btn2.button("Putuskan", use_container_width=True):

    relay.disconnect(send_off=True)

_snap = relay.snapshot()

if _snap["connected"]:
    st.sidebar.success(f"Terhubung: {_snap['port']}")
else:
    st.sidebar.info("Belum terhubung")

if _snap["error"]:
    st.sidebar.error(_snap["error"])


# ============================================================
# 11. MEMUAT MODEL TERPILIH
# ============================================================

detector = load_detector(
    "A" if model_choice.startswith("Model A") else "B"
)


# ============================================================
# 12. TAMPILAN UTAMA
# ============================================================

st.title("🔍 SISTEM DETEKSI OBJEK UDARA")

st.subheader(
    "Perbandingan YOLO11 vs Faster R-CNN + Kendali Relay ESP32"
)

st.write(
    """
    Aplikasi ini digunakan untuk mendeteksi BENDA
    UDARA menggunakan metode
    Deep Learning Object Detection. Hasil deteksi dikirim ke
    ESP32 untuk menyalakan relay: Bird = Relay 1,
    Drone = Relay 2, aircraft = Relay 3.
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
# 13. UPLOAD GAMBAR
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

    else:

        # Tidak ada gambar = tidak ada objek -> semua relay OFF
        if relay_enabled:

            relay.update(set(), 0)

            st.markdown("### Status Relay")

            render_relay_status()


# ============================================================
# 14. WEBCAM AMBIL FOTO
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

    else:

        if relay_enabled:

            relay.update(set(), 0)

            st.markdown("### Status Relay")

            render_relay_status()


# ============================================================
# 15. WEBCAM REAL-TIME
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
            self.relay_on = relay_enabled
            self.hold = hold_s

        def recv(self, frame):

            img = frame.to_ndarray(
                format="rgb24"
            )

            dets = self.detector.predict(
                img,
                self.conf
            )

            # Update relay (anti-spam & jeda mati ditangani RelayController)
            if self.relay_on:

                relay.update(
                    detected_relay_ids(dets),
                    self.hold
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

    if relay_enabled:
        st.markdown("### Status Relay")

    status_box = st.empty()

    # Selama stream berjalan, perbarui parameter dan tampilkan status relay
    while ctx.state.playing:

        if ctx.video_processor:

            ctx.video_processor.conf = conf
            ctx.video_processor.relay_on = relay_enabled
            ctx.video_processor.hold = hold_s

        if relay_enabled:

            with status_box.container():
                render_relay_status()

        time.sleep(0.3)

    # Stream berhenti / belum dimulai -> semua relay OFF
    if relay_enabled:

        relay.update(set(), 0)

        with status_box.container():
            render_relay_status()


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()

st.caption(
    "Sistem Deteksi Objek Udara | YOLO11 vs Faster R-CNN | Kendali Relay ESP32"
)