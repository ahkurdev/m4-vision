# M4 Vision: Deteksi Objek BMW M4 (Rust + YOLOv8 + CLIP)

Aplikasi web deteksi objek satu kelas khusus **BMW M4** berbasis **Rust** (`axum`, `ort`, `image`, `tokio`) dengan akselerasi **DirectML GPU** — **100% upload gambar (tanpa kamera)**.

## Cara Kerja (2-Stage Pipeline Rust)
1. **Stage 1 — Lokalisasi Mobil (`models/yolov8s.onnx`)**: mendeteksi bounding box setiap mobil di gambar yang diunggah (dengan fallback full-frame jika foto adalah close-up BMW M4).
2. **Stage 2 — Verifikasi BMW M4 (`models/clip_vision.onnx` + `models/bmw_m4_index.json`)**: mengekstrak embedding visual 512-dim CLIP ViT-B/32 dari mobil yang terdeteksi dan membandingkannya terhadap **100 foto referensi BMW M4** (`dataset/bmw_m4/`) dan **27 foto mobil pembanding negatif** (`dataset/other_cars/`, termasuk Mercedes-AMG C63, Audi RS5, Ford Mustang, Nissan GT-R, dan BMW M3 G80).

## Dataset & Hasil Evaluasi Nyata (Leave-One-Out)
- **Foto BMW M4:** **100 foto** (G82, F82, G83, Competition, CSL, GTS) di `dataset/bmw_m4/` + `metadata.json`.
- **Mobil Pembanding:** **27 foto** non-BMW-M4 di `dataset/other_cars/` + `metadata.json`.
- **Akurasi LOO (127 foto):** **91.3%** (`116/127`)
- **Recall BMW M4:** **90.0%**
- **Penolakan Mobil Lain:** **96.3%** (threshold margin terkalibrasi otomatis: `0.036`)

## Fitur UI & UX
- **Upload Gambar Saja (Tanpa Kamera):** drag & drop, klik pilih file, tempel clipboard (`Ctrl+V`), dan unggah banyak gambar sekaligus (batch filmstrip).
- **Verdict Inspector:** status jelas (`BMW M4 Terdeteksi` / `Bukan BMW M4` / `Tidak Ada Mobil`), meteran keyakinan, perbandingan kemiripan Top-5, margin skor, waktu inferensi YOLO & CLIP, serta **3 foto referensi BMW M4 paling mirip**.
- **Tab Dataset:** telusuri & cari seluruh 100 foto BMW M4 + 27 mobil lain, klik foto apa saja untuk langsung diuji, tambah foto BMW M4 baru, dan **Bangun Ulang Index** langsung dari web.
- **Tab Riwayat:** filter (`Semua` / `BMW M4` / `Bukan BMW M4`), modal pratinjau, unduh JPG ber-anotasi, hapus, dan ekspor CSV.

## Cara Menjalankan
Double-click **`run.bat`** (atau jalankan `.\target\release\rust-vision-detect.exe`), lalu buka **`http://127.0.0.1:8080`**.
