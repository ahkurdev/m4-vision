# Dataset dari `training.iso`

Diekstrak dari `C:\Allan\CODE\GITHUB\CV\training.iso` (paket latihan OpenCV Haar Cascade 2016 untuk deteksi **hidung** / `nose.xml`). File biner lama (`.dll` / `.exe` OpenCV 0.97 & 2.4.9) sengaja tidak ikut disalin.

## Isi Folder
- `positives/` : **200 gambar `.bmp`** portrait wajah orang frontal (asalnya `samples/positives/rawdata/`).
  - Di arsip asli belum ada file anotasi bounding box `info.txt` untuk hidung.
  - Di **RustVision**, gambar ini dipakai sebagai **data uji / validasi deteksi kelas `orang` (`person`)** serta sumber gambar untuk tab **Dataset & Uji**.
- `negatives/` : **3.019 gambar `.jpg`** latar belakang outdoor/bangunan hitam-putih + `negatives.txt` (asalnya `samples/negatives/`).
  - Dipakai untuk **uji false-positive (negative background test)** dan sebagai sampel **hard negative** saat fine-tuning model YOLO custom.

> **Catatan:** Di dalam `training.iso` tidak terdapat foto mouse, ponsel, maupun remote. Untuk meningkatkan akurasi objek seperti mouse putih yang dipegang vertikal, gunakan tab **Dataset & Uji -> Simpan Sampel Custom** untuk mengumpulkan foto langsung dari webcam, lalu fine-tune model YOLO dan ekspor ke `.onnx`.
