# Models Directory

Letakkan file model YOLO format ONNX (`.onnx`) di folder ini.
Default yang dicari server: `models/yolov8n.onnx` (input `[1, 3, 640, 640]`, output `[1, 4+num_classes, num_anchors]`).

Mendukung:
- **YOLOv8** (`yolov8n.onnx`, `yolov8s.onnx`, dll.)
- **YOLO11** (`yolo11n.onnx`, `yolo11s.onnx`, dll.)
- **Custom YOLO** hasil training sendiri selama output shape berformat `[1, 4+C, N]` atau `[1, N, 4+C]`.

Untuk mengunduh model otomatis:
```powershell
.\scripts\download_model.ps1 -Model yolov8n
```
Atau ganti model saat menjalankan server:
```powershell
cargo run --release -- --model models\yolo11n.onnx
```
