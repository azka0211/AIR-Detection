# Deteksi Objek: Bird, Aircraft, Drone

Aplikasi inference Streamlit untuk membandingkan dua model:
- **Model A**: YOLO (Ultralytics)
- **Model B**: Faster R-CNN (torchvision, ResNet50-FPN)

## Struktur
```
project-deteksi/
├── app.py
├── requirements.txt
├── Model/
│   ├── yolo_best.pt
│   └── frcnn_best.pth
└── README.md
```

## Cara menjalankan
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Catatan
- Letakkan bobot terbaik di folder `Model/`.
- Urutan `CLASS_NAMES` di `app.py` harus sama dengan urutan class saat training Faster R-CNN.
- Webcam real-time memakai `streamlit-webrtc` (opsional).

## Fitur
- Upload / drag and drop (jpg, jpeg, png)
- Webcam: ambil foto dan real-time
- Bounding box, nama class, confidence score
- Jumlah objek per class
- Slider confidence threshold
- Pilihan model di sidebar
- Waktu inferensi dan tombol unduh hasil