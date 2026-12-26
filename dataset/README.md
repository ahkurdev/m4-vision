# Dataset & Model Custom Guide

Project ini memakai model **YOLOv8n / YOLO11n** yang dilatih di **dataset Microsoft COCO 2017 (80 kelas objek umum)** dengan label Inggris dan Bahasa Indonesia di [`coco_classes.json`](./coco_classes.json).

## 1. Download Dataset Contoh (COCO128)
Untuk keperluan demo tugas, validasi, atau uji coba akurasi:
```powershell
.\scripts\download_model.ps1 -IncludeDataset
```
Script tersebut akan mengunduh:
- `models/yolov8n.onnx` (model pretrained COCO 80 kelas, siap inferensi langsung di Rust)
- `dataset/coco128/` (128 gambar + anotasi format YOLO dari COCO 2017)

## 2. Pakai Dataset Custom (misal dari Roboflow / Kaggle)
1. Siapkan dataset dalam format **YOLOv8** (`images/train`, `images/val`, `labels/train`, `labels/val`, dan `data.yaml`).
2. Anda bisa memakai template di [`custom_template.yaml`](./custom_template.yaml).
3. Training model (disarankan pakai Google Colab GPU jika laptop tidak ada GPU NVIDIA, atau Python 3.11/3.12 lokal):
   ```bash
   pip install ultralytics
   yolo detect train data=data.yaml model=yolo11n.pt epochs=50 imgsz=640
   yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640 simplify=True
   ```
4. Salin `best.onnx` ke `models/yolov8n.onnx` (atau ubah path via `--model models/best.onnx`).
5. Perbarui file `dataset/coco_classes.json` sesuai nama kelas dataset custom Anda (atau pass `--classes dataset/custom_classes.json`).

## 3. Script Export ONNX
Gunakan [`../scripts/export_onnx.py`](../scripts/export_onnx.py) untuk mengekspor file `.pt` Ultralytics ke `.onnx`.
