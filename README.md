# 🍱 Calory — Food Detection & Calorie Estimation

Upload foto makanan → deteksi setiap item dengan YOLOv8 → estimasi total kalori.
Dilengkapi **reference mode** untuk estimasi gramasi proporsional.

> Demo Streamlit: _(diisi setelah deploy)_

---

## Ringkasan

Aplikasi mendeteksi item makanan pada foto lalu menghitung kalori.
**Default mode:** 1 deteksi = 1 porsi standar. **Reference mode:** user memasukkan
gramasi satu item sebagai acuan, gramasi item lain diestimasi proporsional dari
rasio luas bounding box dikoreksi densitas.

## Tech Stack

| Layer | Pilihan |
|-------|---------|
| Detection | Ultralytics YOLOv8n (transfer learning dari COCO) |
| Training | AMD Radeon 8060S (gfx1151) via **ROCm** |
| Inference (app) | **ONNX Runtime** — DirectML (AMD GPU) lokal / CPU di cloud |
| App | Streamlit + Plotly |
| Image | OpenCV (headless) + Pillow + NumPy |

## Temuan Dataset

Dari **13 kelas**, **12 punya data latih** (1595 anotasi); hanya `food-z7P4`
(1 anotasi) yang merupakan kelas placeholder Roboflow → di-exclude. **Gap evaluasi:**
4 kelas (Ayam Goreng, Nasi, Sayur Bayam, Sayur Sop) hanya ada di split train —
dilatih tapi tak terukur di valid/test. Analisis penuh ada di
[`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb).

## Alur Proyek (notebooks)

1. [`01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) — eksplorasi data, distribusi kelas, ukuran bbox.
2. [`02_training.ipynb`](notebooks/02_training.ipynb) — training YOLOv8n di GPU AMD.
3. [`03_evaluation.ipynb`](notebooks/03_evaluation.ipynb) — metrik per-kelas, confusion matrix, contoh prediksi.
4. [`04_calorie_logic.ipynb`](notebooks/04_calorie_logic.ipynb) — logika kalori & fitur aplikasi.

## Struktur

```
src/         config, calorie_estimator (default+reference), detector (ONNX), density_table, visualization, tests
app/         streamlit_app.py
notebooks/   01_data_exploration .. 04_calorie_logic
models/      best.pt, best.onnx
```

## Cara Menjalankan

### 1. Environment aplikasi
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt   # lokal (AMD GPU via DirectML)
```

### 2. Training
Jalankan `notebooks/02_training.ipynb` (environment ROCm).
Output: `models/best.pt` + `models/best.onnx`.

### 3. Jalankan aplikasi
```powershell
streamlit run app/streamlit_app.py
```

### 4. Unit test logika kalori
```powershell
python -m src.test_calorie_estimator   # 8/8 pass
```

## Logika Kalori

**Default:** per-100g → kalori per 100g; per-butir (telur) → kalori per butir × jumlah.

**Reference:** untuk item per-100g,
```
gram_i = gram_ref × (area_i / area_ref) × (ρ_i·t_i) / (ρ_ref·t_ref)
```
`ρ` = densitas, `t` = thickness factor ([`src/density_table.py`](src/density_table.py)).
Item per-butir tidak diskalakan.

## Augmentasi

Hanya augmentasi **non-geometris** yang dipakai: HSV (warna) + random erasing.
Augmentasi geometris (flip/rotate/scale/mosaic/translate/shear/perspective/mixup)
dimatikan eksplisit — default YOLO menyalakannya, jadi harus di-override.

## Catatan Inference (ONNX + DirectML)

Aplikasi memuat model `.onnx` dan menjalankannya dengan ONNX Runtime. Provider
dipilih otomatis: **DirectML** (GPU AMD) bila tersedia, **CPU** bila tidak (mis.
Streamlit Cloud) — tanpa perubahan kode.

**Resolusi inference = 1280** (training di 640). Foto dunia nyata sering memuat
beberapa hidangan dalam satu frame lebar; di 640 tiap hidangan ter-downscale
terlalu kecil sehingga hanya 1 yang terdeteksi. Karena YOLO fully-convolutional,
inference di 1280 valid dan memulihkan deteksi hidangan-hidangan kecil tersebut
(mis. foto nasi campur: 640 → hanya kangkung; 1280 → kangkung + nasi + telur +
ayam). ONNX di-export agar cocok dengan ukuran ini.

## Limitasi

- Reference mode = heuristik luas bbox, bukan volume/mask sejati.
- Densitas adalah konstanta perkiraan; akurasi tergantung cara penyajian.
- Set evaluasi kecil → metrik per-kelas bervariasi; beberapa kelas tak terukur (gap evaluasi).
