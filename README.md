# 📈 MLOps-USD-IDR-Exchange-Rate-Prediction
### Sistem Prediksi Kurs USD/IDR Berbasis Machine Learning dengan Strategi Continual Learning dan Monitoring MLOps

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/TOBIANDA/MLOps-USD-IDR-Exchange-Rate-Prediction)
![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Framework](https://img.shields.io/badge/Framework-FastAPI%20%7C%20MLflow%20%7C%20Scikit--Learn-green.svg)
![Observability](https://img.shields.io/badge/Observability-Prometheus%20%7C%20Grafana-E6522C.svg)
![Branching Strategy](https://img.shields.io/badge/Branching-GitHub%20Flow-orange.svg)
![Cookiecutter](https://img.shields.io/badge/Structure-Cookiecutter%20Data%20Science-blueviolet.svg)

---

## 📌 1. Deskripsi Proyek
Repositori ini berisi fondasi teknis dan implementasi pipeline **Machine Learning Operations (MLOps)** end-to-end untuk peramalan deret waktu (*time-series forecasting*) nilai tukar mata uang **USD/IDR** menggunakan data resmi **Bank Indonesia Web Service** (475 hari bursa historis asli).

Proyek ini dibangun untuk memenuhi rangkaian penugasan **Lembar Kerja 01 hingga Lembar Kerja 11 (LK-01 – LK-11)** pada mata kuliah **MLOps TIF-B 2026**, Fakultas Ilmu Komputer, Universitas Brawijaya.

### 👤 Identitas Pengembang
- **Nama**: Tobias Andra Valentino
- **NIM**: 245150200111076
- **Kelas**: MLOps TIF-B 2026
- **Dosen Pengampu**: Rizal Setya Perdana, S.Kom., M.Kom., Ph.D. (Email Kolaborator: `rizalespe@gmail.com`)

---

## 🚀 2. Panduan 1-Klik GitHub Codespaces (Reproducible Environment)

Proyek ini telah dikonfigurasi secara lengkap menggunakan **GitHub Codespaces** (`.devcontainer/devcontainer.json`). Lingkungan komputasi awan ini memastikan bahwa seluruh dependensi, ekstensi VS Code, dan konfigurasi port terinstalasi otomatis secara instan tanpa galat ketergantungan (*dependency error*).

### Cara Menjalankan di Codespaces:
1. Klik tombol **Open in GitHub Codespaces** di atas, atau klik tombol hijau **Code** > **Codespaces** > **Create codespace on main**.
2. Lingkungan virtual berbasis kontainer Debian Linux dengan **Python 3.11** akan otomatis terbangun.
3. Seluruh dependensi pada `requirements.txt` akan diinstalasi otomatis melalui skrip `postCreateCommand`.
4. Port `8000` (FastAPI REST API) dan `8888` (Jupyter Lab) secara otomatis di-forward.

---

## 📂 3. Struktur Direktori (Standar Cookiecutter Data Science)

Struktur repositori ini mengikuti konvensi industri Data Science dan MLOps terbaik:

```text
MLOps-USD-IDR-Exchange-Rate-Prediction/
├── .devcontainer/                         # Konfigurasi standardisasi GitHub Codespaces
│   └── devcontainer.json                  # Definisi container & ekstensi VS Code
├── .github/workflows/                     # [LK-08] Pipeline CI/CD otomatis "Code as a Trigger"
│   └── mlops-automation.yaml              # 4 tahap: Pytest -> DVC/Train -> Eval Gate -> Staging
├── config/                                # Konfigurasi parameter pipeline & model
│   └── config.yaml                        # Hyperparameters, paths, dan settings
├── data/                                  # Data storage terstruktur (475 hari bursa asli BI)
│   ├── raw/                               # Data mentah kurs BI + pointer DVC (.dvc)
│   │   ├── usd_idr_raw.csv.dvc            # Pointer MD5 DVC (843ba914fd623a74280ecdd5513d4a27)
│   │   └── ingestion_manifest_*.json      # Manifest metadata tiap eksekusi penarikan
│   ├── processed/                         # Data bersih & fitur siap latih
│   │   ├── usd_idr_cleaned.csv            # Hasil prapemrosesan & validasi sanitasi perbankan
│   │   ├── usd_idr_features.csv           # Matriks fitur bebas lookahead bias
│   │   └── preprocessing_report.json      # Laporan audit pembersihan & missing values
│   ├── sample_serving_payload.json        # [LK-10] Payload uji asli BI tanggal 2026-11-20
│   └── exchange_rates.db                  # SQLite database telemetri historis kurs (475 baris)
├── docs/                                  # Dokumentasi teknis, diagram, & screenshot asli OS/Web
├── grafana/                               # [LK-11] Auto-provisioning datasource & dashboard Grafana
│   ├── provisioning/                      # Datasource Prometheus & provider dashboard YAML
│   └── dashboards/                        # mlops_usd_idr_observability.json (13 panel)
├── models/                                # Serialisasi artefak model & laporan evaluasi
│   ├── model_champion.pkl                 # Model DeltaForecastRegressor (Huber GBR) terlatih
│   ├── best_model_metadata.json           # Metadata performa kandidat terbaik
│   └── evaluation_gate_report.json        # Laporan validasi ambang batas LK-01
├── nginx/                                 # [LK-10] Konfigurasi reverse proxy & load balancer
│   └── nginx.conf                         # DNS resolver dinamis 127.0.0.11 + X-Upstream-Addr
├── notebooks/                             # Eksplorasi interaktif & eksperimen awal
│   └── 01_initial_eda.ipynb               # Analisis EDA, autokorelasi, & Random Walk baseline
├── src/                                   # Source code modular produksi
│   ├── ingest_data.py                     # [LK-04] Skrip pengumpul data dinamis otomatis (BI)
│   ├── preprocess.py                      # [LK-04] Skrip prapemrosesan & sanitasi finansial
│   ├── train.py / train_v2.py             # [LK-06/07] Eksperimen MLflow & tuning model
│   ├── evaluate_model.py                  # [LK-08] Gerbang evaluasi otomatis terhadap LK-01
│   ├── register_staging.py                # [LK-08] Registrasi otomatis model ke stage Staging
│   ├── bootstrap_docker_registry.py       # [LK-09] Bootstrap Registry pada MLflow Docker
│   ├── prepare_production_registry.py     # [LK-10] Persiapan model Production self-contained
│   ├── models/                            # Wrapper DeltaForecastRegressor & trainer
│   │   ├── delta_wrapper.py               # Pembungkus peramalan perubahan kurs (delta_y)
│   │   └── trainer.py                     # Pelatihan & evaluasi benchmark
│   ├── api/                               # REST API serving microservice (FastAPI + /metrics)
│   │   └── app.py                         # Integrasi MLflow Registry, /predict/h1, /metrics
│   └── monitoring/                        # [LK-11] Eksposur metrik Prometheus & simulasi beban
│       ├── mlflow_metrics_app.py          # Pembungkus MLflow PyFunc + /metrics (CPU/RAM/Drift)
│       └── simulate_workload.py           # Replay historis 120 hari asli BI lintas 3 replika
├── tests/                                 # Pengujian otomatis (Pytest, 100% pass)
│   ├── test_api.py                        # Validasi endpoint FastAPI
│   ├── test_ci_pipeline.py                # Validasi gerbang evaluasi LK-01
│   ├── test_etl.py / test_ingestion.py    # Validasi ETL & integritas SQLite
│   ├── test_features.py                   # Validasi zero lookahead bias pada fitur
│   ├── test_ingest_and_preprocess.py      # Validasi ingesti non-destruktif & prapemrosesan
│   ├── test_models.py                     # Validasi serialisasi dan performa model
│   └── test_monitoring.py                 # [LK-11] Validasi exporter /metrics & drift z-score
├── Dockerfile / Dockerfile.mlflow         # [LK-09] Definisi image FastAPI & MLflow Server
├── Dockerfile.mlflow-model-monitored      # [LK-11] Image MLflow Model dengan exporter /metrics
├── docker-compose.yaml                    # [LK-09/10/11] Orkestrasi 8 kontainer + 3 replika
├── prometheus.yml                         # [LK-11] Konfigurasi scraper dns_sd_configs 5 detik
├── train.py                               # Entry-point pelatihan pipeline otomatis CI/CD
├── dvc.yaml                               # Spesifikasi DAG pipeline DVC
├── requirements.txt / requirements-docker.txt
└── README.md                              # Dokumentasi utama proyek
```

---

## 🌿 4. Strategi Pengelolaan Kode (GitHub Flow)

Proyek ini menerapkan alur kerja **GitHub Flow** secara disiplin:

```mermaid
gitGraph
    commit id: "Initial Project & Codespaces Setup"
    branch feat/initial-eda
    checkout feat/initial-eda
    commit id: "Add BI Data Ingestion Pipeline"
    commit id: "Add 01_initial_eda.ipynb & Lag Features"
    commit id: "Add Automated Unit Tests (100% Pass)"
    checkout main
    merge feat/initial-eda id: "Merge PR #1: Initial EDA & Feature Pipeline"
    commit id: "Release v1.0.0 Production Baseline"
    branch experiment/data-ingestion
    checkout experiment/data-ingestion
    commit id: "feat(ingest): add automated ingest_data.py & preprocess.py"
    commit id: "test(ingest): add test_ingest_and_preprocess (100% pass)"
```

1. **Branch `main`**: Branch utama yang selalu siap rilis (*production-ready*) dan terproteksi.
2. **Branch Fitur (`feat/initial-eda`)**: Branch pengerjaan awal untuk analisis eksplorasi data dan baseline pipeline.
3. **Branch Eksperimen (`experiment/data-ingestion`)**: Branch khusus untuk implementasi skrip pengumpul data dinamis (`ingest_data.py`), simulasi periodik non-destruktif, dan automasi prapemrosesan (`preprocess.py`).

---

## 🔄 5. Panduan Pengumpulan Data Dinamis & Prapemrosesan (Continual Learning)

Sistem ini didesain untuk mendukung paradigma **Continual Learning**, di mana model Machine Learning dapat diperbarui secara berkala seiring masuknya data pasar valas harian terbaru tanpa merusak riwayat masa lalu.

### A. Penarikan Data Dinamis Otomatis (`src/ingest_data.py`)
Skrip `src/ingest_data.py` mengambil data kurs transaksi resmi dari endpoint SOAP/XML Bank Indonesia (`getSubKursLokal3`) menggunakan library `requests`.

#### Fitur Utama Ingestion:
1. **Simulasi Periodik Non-Destruktif**:
   Setiap kali skrip dijalankan, data disimpan dengan penamaan berbasis cap waktu (*timestamp*), contoh: `data/raw/usd_idr_raw_20260928_162155.csv`. Data historis lama **tidak akan pernah tertimpa atau hilang secara destruktif**.
2. **Kanonikal & Latest Pointer**:
   Selain file bertanda waktu, skrip otomatis memperbarui `usd_idr_raw_latest.csv` dan `usd_idr_raw.csv` agar pipeline hilir selalu mendapatkan dataset termutakhir secara konsisten.
3. **Sinkronisasi Idempoten ke SQLite**:
   Data yang ditarik otomatis disinkronkan ke `data/exchange_rates.db` menggunakan klausul `INSERT OR IGNORE`. Jika skrip dijalankan 100 kali sehari sekalipun, basis data lokal dijamin bebas dari duplikasi baris.
4. **Dukungan Multi-Format**:
   Mendukung ekspor langsung dalam format **CSV** maupun **JSON**.

#### Cara Menjalankan Skrip Ingestion:
```bash
# 1. Penarikan default (30 hari bursa terakhir, format CSV)
python src/ingest_data.py

# 2. Penarikan kustom rentang hari lebih panjang (misal 180 hari)
python src/ingest_data.py --days 180

# 3. Penarikan multi-format (menghasilkan CSV dan JSON sekaligus)
python src/ingest_data.py --days 30 --format all

# 4. Alternatif eksekusi melalui folder src/data
python src/data/ingest_data.py --days 30
```

---

### B. Automasi Prapemrosesan Data (`src/preprocess.py`)
Skrip `src/preprocess.py` bertugas menginspeksi, memvalidasi kualitas, dan membersihkan data mentah dari `data/raw/` sebelum dimasukkan ke dalam tahap ekstraksi fitur.

#### Tahapan Prapemrosesan yang Diterapkan:
1. **Pemeriksaan & Penanganan Nilai Kosong (*Missing Values*)**:
   Mendeteksi nilai `NaN` atau `Null` pada seluruh atribut finansial dan menghapus baris yang tidak lengkap secara deterministik.
2. **Pembersihan & Standardisasi Tipe Data**:
   Mengonversi `beli`, `jual`, `tengah`, dan `spread` ke numerik desimal murni (`float64`) serta menghapus pemisah ribuan koma/spasi.
3. **Pengurutan Kronologis & Deduplikasi**:
   Menyeragamkan format tanggal ke standar ISO `YYYY-MM-DD`, membuang tanggal ganda (`drop_duplicates`), dan mengurutkan baris secara strictly ascending (masa lalu $\rightarrow$ masa kini).
4. **Validasi Aturan Sanitasi Finansial (*Domain Sanity Checks*)**:
   - Nilai kurs wajib bernilai positif: $\text{beli} > 0$ dan $\text{jual} > 0$.
   - Harga jual pasar valas wajib lebih tinggi atau sama dengan harga beli: $\text{beli} \le \text{jual}$.
   - Kurs tengah dihitung ulang secara presisi: $\text{tengah} = \frac{\text{beli} + \text{jual}}{2}$.
   - Selisih spread wajib positif: $\text{spread} = \text{jual} - \text{beli} > 0$.
5. **Generasi Laporan Audit Integritas Data**:
   Menyimpan metrik ringkasan (jumlah baris awal vs akhir, volatilitas return harian, rentang tanggal) ke `data/processed/preprocessing_report.json`.

#### Cara Menjalankan Skrip Prapemrosesan:
```bash
# 1. Prapemrosesan otomatis (otomatis mendeteksi file raw terbaru di data/raw/)
python src/preprocess.py

# 2. Prapemrosesan file raw tertentu
python src/preprocess.py --input data/raw/usd_idr_raw_latest.csv --output-file usd_idr_cleaned.csv

# 3. Alternatif eksekusi melalui folder src/data
python src/data/preprocess.py
```

---

## 🗄️ 6. Data Version Control (DVC) & Manajemen Silsilah Data (Continual Learning)

Repositori ini telah terintegrasi secara penuh dengan **[Data Version Control (DVC)](https://dvc.org/)** untuk mengatasi keterbatasan Git dalam menangani berkas data tabular/biner berukuran besar (*mitigasi Git repository bloat*).

### A. Prinsip Pemisahan Metadata vs. Payload Fisik
1. **Berkas Penunjuk Ringan (`.dvc`)**:
   Git hanya melacak berkas teks metadata mikro (`data/raw/usd_idr_raw.csv.dvc`) berukuran ~100 byte yang memuat nilai *hash cryptographic digest* (MD5) dan ukuran berkas.
2. **Isolasi Berkas Fisik (`.gitignore`)**:
   Berkas fisik `data/raw/usd_idr_raw.csv` secara otomatis diabaikan oleh Git melalui `data/raw/.gitignore` sehingga riwayat commit Git tetap ramping dan cepat.
3. **Penyimpanan Objek Eksternal (*Content-Addressable Storage / CAS*)**:
   Muatan data fisik disimpan ke dalam remote storage terisolasi (`C:/Users/kuahs/dvc_remote_storage/mlops_usd_idr`) berbasis struktur hash `md5/{prefix}/{hash}` (simulasi *object storage* seperti AWS S3, GCP Cloud Storage, atau MinIO).

---

### B. Alur Penambahan Versi Data (Continual Learning Workflow)

Setiap kali data transaksi valas baru ditarik dari Bank Indonesia, ikuti alur berikut untuk merekam versi data baru secara deterministik:

```mermaid
flowchart LR
    A[Bank Indonesia API] -->|ingest_data.py| B[usd_idr_raw.csv]
    B -->|dvc status| C{Data Berubah?}
    C -->|Ya| D[dvc add usd_idr_raw.csv]
    D -->|Update Hash| E[.dvc Pointer File]
    D -->|Cache & Deduplikasi| F[DVC Remote Storage]
    E -->|git commit & tag| G[Git Repository]
```

1. **Jalankan Skrip Ingesti untuk Menarik Data Tambahan**:
   ```bash
   python src/ingest_data.py --days 30 --format csv --table
   ```
2. **Periksa Deteksi Modifikasi Data**:
   ```bash
   dvc status
   # Output: data\raw\usd_idr_raw.csv.dvc: changed outs (modified: data\raw\usd_idr_raw.csv)
   ```
3. **Catat Versi Data Baru ke DVC**:
   ```bash
   dvc add data/raw/usd_idr_raw.csv
   ```
4. **Unggah Salinan Data ke Remote Storage**:
   ```bash
   dvc push
   ```
5. **Commit Berkas Pointer ke Git & Buat Release Tag**:
   ```bash
   git add data/raw/usd_idr_raw.csv.dvc
   git commit -m "feat(data): update USD/IDR raw dataset to v2 (continual learning batch)"
   git tag -a v2.0-dataset -m "Updated USD/IDR dataset v2 (22 trading days)"
   ```

---

### C. Ringkasan Silsilah Dataset (Data Lineage Table)

| Versi Dataset | Git Tag | Jumlah Baris | Rentang Tanggal Observasi | Ukuran Berkas | Hash MD5 | Keterangan Status |
|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **v1.0** | `v1.0-dataset` | 10 baris | 15 Sep – 28 Sep 2026 | 549 bytes | `e1330ecab9886b29f29f090eff2716c6` | *Baseline Ingestion* (LK-04) |
| **v2.0** | `v2.0-dataset` | 22 baris | 14 Sep – 13 Okt 2026 | 1.156 bytes | `79fc5c4addfe529143a6fffbce5322ac` | *Continual Learning Delta Batch* (LK-05) |
| **v3.0** | `v3.0-bi-real-475d` | **475 baris** | **22 Nov 2024 – 20 Nov 2026** | **23.116 bytes** | `843ba914fd623a74280ecdd5513d4a27` | *Genuine Bank Indonesia Historical Window (2 Tahun Bursa Asli)* |

---

### D. Audit Perbedaan & Demonstrasi Time-Travel Dataset

DVC memungkinkan audit silsilah data (*data lineage audit*) dan kemampuan berpindah waktu antar versi data (*dataset time-travel*):

* **Melihat perbedaan hash metadata antara dua versi**:
  ```bash
  dvc diff v1.0-dataset v2.0-dataset --show-hash
  # Output: Modified: e1330eca..79fc5c4a  data\raw\usd_idr_raw.csv
  ```

* **Melihat perbedaan ringkas format Markdown**:
  ```bash
  dvc diff v1.0-dataset v2.0-dataset --md
  ```

* **Time-Travel: Mengembalikan data ke Versi v1.0**:
  ```bash
  git checkout v1.0-dataset
  dvc checkout
  # File data/raw/usd_idr_raw.csv otomatis kembali ke 10 baris (549 bytes)
  ```

* **Kembali ke Versi Mutakhir v2.0**:
  ```bash
  git checkout feat/dvc-data-versioning
  dvc checkout
  # File data/raw/usd_idr_raw.csv otomatis kembali ke 22 baris (1.156 bytes)
  ```

---

## 💻 7. Panduan Menjalankan Proyek Secara Lengkap

### 1. Kloning Repositori
```bash
git clone https://github.com/TOBIANDA/MLOps-USD-IDR-Exchange-Rate-Prediction.git
cd MLOps-USD-IDR-Exchange-Rate-Prediction
```

### 2. Buat Virtual Environment & Install Dependensi
```bash
python -m venv .venv
# Aktifkan environment (Windows)
.venv\Scripts\activate
# Aktifkan environment (Linux/macOS)
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Tarik Data dari DVC Remote Storage
```bash
# Sinkronkan data aktual dari remote storage tanpa mengunduh dari Git
dvc pull
```

### 4. Eksekusi Pipeline Pengumpulan & Prapemrosesan Data
```bash
# Tarik data dinamis terbaru dari Bank Indonesia
python src/ingest_data.py --days 30 --format all

# Bersihkan dan validasi data mentah
python src/preprocess.py
```

### 5. Jalankan Pengujian Otomatis (Unit Testing 100% Pass)
```bash
python -m pytest tests/ -v
```

### 6. Pelatihan Model & Evaluasi Benchmark
```bash
python -m src.models.trainer
```

### 7. Jalankan FastAPI Serving Server
```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```
Akses dokumentasi interaktif Swagger UI di browser: `http://127.0.0.1:8000/docs`.

---

## 📊 8. Metrik Evaluasi & Benchmark Random Walk

Sesuai *Efficient Market Hypothesis* (EMH), model Machine Learning wajib dievaluasi terhadap standar industri finansial:
- **Baseline 1 (Naive Random Walk)**: $y_{t+1} = y_t$ (`MAE = 34.94 IDR`, `RMSE = 43.24 IDR` pada 30 hari uji OOS)
- **Baseline 2 (Rolling 7-Day Moving Average)**: $y_{t+1} = \frac{1}{7} \sum_{i=0}^6 y_{t-i}$ (`RMSE = 83.74 IDR`)
- **Production ML Model (Champion v2)**: `DeltaForecastRegressor` (`src/models/delta_wrapper.py`) membungkus `GradientBoostingRegressor` (`loss="huber"`, `n_estimators=30`, `learning_rate=0.05`, `max_depth=2`, `min_samples_leaf=15`) yang mengungguli kedua baseline dengan `MAE = 32.65 IDR` (< batas LK-01 `75 IDR`), `RMSE = 40.22 IDR`, `MAPE = 0.180%` (< `0.5%`), dan `Directional Accuracy = 66.7%` (> `60%`).

---

## 🏆 9. Model Registry, Versioning, dan Status Model Produksi (LK-07 / Terkini)

Seluruh artefak model peramalan kurs USD/IDR dikelola siklus hidupnya secara tersentralisasi menggunakan **MLflow Model Registry** dengan pelacakan silsilah data historis asli Bank Indonesia (**475 hari bursa**) terikat **DVC**:

- **Model Registry Entity**: `USD_IDR_Exchange_Rate_Regressor`
- **Versi Aktif Digunakan untuk Inferensi**: **Versi 2 (v2)**
- **Status Stage**: **`Production`**
- **Model Aliases**: **`@production`**, **`@champion`**
- **Arsitektur Model**: `DeltaForecastRegressor` (`src/models/delta_wrapper.py`) membungkus `GradientBoostingRegressor` (`loss="huber"`, `n_estimators=30`, `learning_rate=0.05`, `max_depth=2`, `subsample=0.8`, `min_samples_leaf=15`) untuk peramalan perubahan kurs harian yang stasioner dan bebas *lookahead bias*
- **Dataset Pelatihan & Uji**: **475 hari bursa asli BI** (`2024-11-22` s.d. `2026-11-20`), 470 sampel berlabel (**440 hari latih**, **30 hari uji out-of-sample**: `2026-10-09` s.d. `2026-11-19`)
- **DVC Training Data Pointer**: `data/raw/usd_idr_raw.csv.dvc` (MD5: `843ba914fd623a74280ecdd5513d4a27`, `23.116 bytes`, `475 rows`)

### 💡 Alasan Pemilihan Model Versi 2 sebagai Model Produksi Aktif:
1. **Mengungguli Baseline Versi 1 & Naive Random Walk pada Data Historis Asli BI**: Test RMSE pada 30 hari bursa pengujian turun dari **41.06 IDR** (Versi 1) menjadi **40.22 IDR** (Versi 2), mengungguli benchmark *Naive Random Walk* (**43.24 IDR**) dan *Moving Average 7 Hari* (**83.74 IDR**), dengan Test MAE **32.65 IDR** (< Naive **34.94 IDR** < batas LK-01 **75 IDR**), Test MAPE **0.180%** (< **0.5%**), dan $R^2 = 0.8699$.
2. **Stasioneritas & Validasi Silang 5-Fold TimeSeriesSplit**: Pembungkusan *delta forecasting* mencegah kegagalan ekstrapolasi model pohon pada tren kurs USD/IDR Rp15.927 – Rp18.360, sementara *Huber loss* menjaga ketahanan terhadap guncangan fluktuasi valas ekstrem.
3. **Peningkatan Directional Accuracy**: Ketepatan prediksi arah pergerakan harian kurs meningkat dari **63.3%** (Versi 1) menjadi **66.7%** (Versi 2), melampaui syarat minimal LK-01 (> 60%).

### Status Siklus Hidup Versi Model:
| Nomor Versi | Status Stage | Model Aliases | Algoritma & Parameter Kunci | 5-Fold CV RMSE | Test RMSE (30d) | Test MAE (30d) | DirAcc | Keterangan Operasional |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Versi 2** | **Production** | `@production`, `@champion` | DeltaGradientBoosting (`loss=huber, depth=2, n_est=30, lr=0.05, leaf=15`) | 53.57 IDR | **40.22 IDR** | **32.65 IDR** | **66.7%** | **Aktif melayani inferensi produksi** |
| **Versi 1** | **Archived** | `@archived` | DeltaGradientBoosting (`loss=huber, depth=2, n_est=20, lr=0.03, leaf=15`) | **52.75 IDR** | 41.06 IDR | 33.33 IDR | 63.3% | Diarsipkan resmi (superseded) |

---

## 🤖 10. Otomatisasi Pipeline MLOps Berbasis "Code as a Trigger" (LK-08)

Setiap perubahan kode (`push` ke branch `main` atau `pull_request`) secara otomatis memicu pipeline CI/CD 4 tahap pada GitHub Actions melalui berkas konfigurasi [`.github/workflows/mlops-automation.yaml`](.github/workflows/mlops-automation.yaml):

1. **Stage 1 — Automated Testing (`pytest tests/ -v`)**: Memverifikasi seluruh modul ingesti, prapemrosesan, fitur bebas kebocoran masa depan, API serving (`GET /predict`, `POST /predict`, `GET /predict/h1`), gerbang evaluasi, exporter Prometheus/PSI, serta validitas sintaks YAML/JSON infrastruktur (**27/27 lulus**).
2. **Stage 2 — Automated Training (`train.py`)**: Menarik/menghidrasi dataset historis asli Bank Indonesia **475 hari bursa** yang terlacak DVC (`data/raw/usd_idr_raw.csv.dvc`, MD5 `843ba914fd623a74280ecdd5513d4a27`) dan melatih 4 kandidat model dengan pelacakan MLflow (termasuk tag `dataset_version` dan dukungan GitHub Secrets `MLFLOW_TRACKING_URI` dengan fallback lokal `sqlite:///mlflow.db` sehingga tidak ada kredensial yang di-*hardcode*).
3. **Stage 3 — Model Evaluation & Validation (`src/evaluate_model.py`)**: Memvalidasi kandidat model terhadap seluruh ambang batas **LK-01 Subbab 5.1** (`MAE < Rp75`, `MAPE < 0,5%`, `Directional Accuracy > 60%`) dan wajib mengungguli baseline *Naive Random Walk* (`MAE < 34.94 IDR`).
4. **Stage 4 — Auto-Registry Update (`src/register_staging.py`)**: Apabila seluruh pemeriksaan lulus (`gate_status == PASSED`), model otomatis didaftarkan ke **MLflow Model Registry** dengan status **`Staging`** dan alias **`@staging`** disertai metadata commit Git SHA dan hash DVC. Run terverifikasi pada commit simulasi hyperparameter `7a90ed9`: [GitHub Actions Run #45017403016](https://github.com/TOBIANDA/MLOps-USD-IDR-Exchange-Rate-Prediction/actions/runs/45017403016) (**Success**, 4m 57s).

---

## 🐳 11. Orkestrasi Layanan ML Terintegrasi Menggunakan Docker Compose (LK-09)

Sistem inferensi produksi dan MLflow Tracking Server telah dikontainerisasi dan diorkestrasi agar berjalan bersamaan dalam satu *custom bridge network* (`mlops-bridge-network`) dengan penyimpanan persisten.

### Arsitektur Layanan (`docker-compose.yaml`)
| Layanan | Nama Kontainer | Port | Jaringan | Penyimpanan Persisten (Volumes) | Ketergantungan (`depends_on`) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`mlflow-server`** | `mlops-mlflow-server` | `5000:5000` | `mlops-bridge-network` | `mlops-mlflow-db` (`/mlflow/db`), `mlops-mlflow-artifacts` (`/mlflow/artifacts`) | — (Memiliki `healthcheck` HTTP `/health`) |
| **`api-service`** | `mlops-api-service` | `8000:8000` | `mlops-bridge-network` | `mlops-api-data` (`/app/data_persist`), `./data/exchange_rates.db:ro` | Menunggu `mlflow-server` berstatus `service_healthy` |

### Cara Menjalankan Seluruh Sistem dengan Satu Perintah Docker Compose
1. **Bangun image dan jalankan seluruh kontainer di latar belakang**:
   ```bash
   docker compose up -d --build
   ```
2. **Periksa status kesehatan kontainer**:
   ```bash
   docker compose ps
   ```
3. *(Saat inisiasi volume pertama kali)* **Daftarkan Model Registry Version 1 & Version 2 ke server MLflow terkontainerisasi dan muat ulang API**:
   ```bash
   docker compose exec api-service python src/bootstrap_docker_registry.py
   curl -X POST http://localhost:8000/model/reload
   ```
4. **Verifikasi komunikasi antar-kontainer & endpoint layanan**:
   ```bash
   # Cek health & koneksi DNS internal http://mlflow-server:5000 (475 baris data BI s.d. 2026-11-20)
   curl http://localhost:8000/health

   # Cek metadata Model Registry langsung dari mlflow-server via api-service
   curl http://localhost:8000/model/registry

   # Uji inferensi prediksi H+1 USD/IDR dari model Production di MLflow Registry (mis. Rp18.368,61)
   curl http://localhost:8000/predict/h1
   ```
   - **MLflow Tracking & Model Registry UI**: `http://localhost:5000`
   - **FastAPI Interactive Swagger UI**: `http://localhost:8000/docs`
5. **Menghentikan layanan tanpa menghapus data persisten (volume tetap aman)**:
   ```bash
   docker compose down
   ```

---

## 🚀 12. Model Serving MLflow Models & Horizontal Scaling 3 Replika (LK-10)

Model `USD_IDR_Exchange_Rate_Regressor` **Versi 2** (status **`Production`**, alias `@production` & `@champion`, berbekal modul bundel `src/` melalui `code_paths`) dikemas menjadi REST API standar MLflow (`mlflow.pyfunc.scoring_server`) dan diskalakan secara horizontal menggunakan **3 replika** di belakang reverse proxy **Nginx** (`nginx-lb`).

### A. Registrasi Status Production & Uji Serving Lokal
1. **Pastikan model berstatus `Production` terdaftar beserta *code bundle* `src/`**:
   ```bash
   python src/prepare_production_registry.py
   ```
2. **Jalankan server model lokal di port `5001`**:
   ```bash
   MLFLOW_TRACKING_URI=sqlite:///mlflow.db mlflow models serve -m "models:/USD_IDR_Exchange_Rate_Regressor/Production" -p 5001 --host 127.0.0.1 --env-manager local
   ```
3. **Uji endpoint `/ping` dan `/invocations`** (menggunakan fitur asli BI tanggal `2026-11-20` pada `data/sample_serving_payload.json`):
   ```bash
   curl -i http://127.0.0.1:5001/ping
   curl -X POST http://127.0.0.1:5001/invocations \
     -H "Content-Type: application/json" \
     --data-binary "@data/sample_serving_payload.json"
   # Output: {"predictions": [18368.608976929823]}
   ```

### B. Kontainerisasi Model dengan `mlflow models build-docker`
Bangun citra Docker mandiri (`usd-idr-mlflow-model:v2`) yang membungkus artefak MLflow Model Registry `Production` lengkap dengan dependensi *inference server* (`uvicorn` + `nginx` internal):
```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db mlflow models build-docker \
  --model-uri "models:/USD_IDR_Exchange_Rate_Regressor/Production" \
  --name "usd-idr-mlflow-model:v2" \
  --env-manager local
```

### C. Akses Endpoint Horizontal Scaling (3 Replika) & Scaling Dinamis
Berkas `docker-compose.yaml` mendefinisikan layanan `mlflow-model-api` (`deploy.replicas: 3`, port internal `8080`) di belakang `nginx-lb` (`0.0.0.0:8080->8080/tcp`) dalam jaringan `mlops-bridge-network`:
1. **Nyalakan seluruh stack beserta 3 replika MLflow Model Serving & Load Balancer**:
   ```bash
   docker compose up -d
   docker compose ps
   ```
2. **Akses endpoint prediksi MLflow ter-load-balance** (perhatikan header `X-Upstream-Addr` untuk melihat distribusi ke IP masing-masing replika):
   ```bash
   curl -i http://localhost:8080/ping
   curl -i -X POST http://localhost:8080/invocations \
     -H "Content-Type: application/json" \
     --data-binary "@data/sample_serving_payload.json"
   ```
   *Verifikasi lintas 3 replika*: jalankan `python src/monitoring/simulate_workload.py --duration 15 --window-days 30` (atau kirim 6 permintaan beruntun dengan `curl -i -H "Connection: close"`) untuk memverifikasi seluruh permintaan mengembalikan `HTTP 200` dengan distribusi header `X-Upstream-Addr` ke 3 alamat replika berbeda.
   > **Catatan Clean-Clone**: Pada mesin baru, pastikan langkah **A** (`python src/prepare_production_registry.py`) dan **B** (`mlflow models build-docker --name "usd-idr-mlflow-model:v2" ...`) dijalankan sekali terlebih dahulu sebelum `docker compose up -d --build`, karena `Dockerfile.mlflow-model-monitored` membangun di atas citra `usd-idr-mlflow-model:v2`.
3. **Cara menambah atau mengurangi jumlah replika secara dinamis saat beban tinggi**:
   ```bash
   # Scale up dinamis dari 3 menjadi 5 replika tanpa menghentikan layanan
   docker compose up -d --scale mlflow-model-api=5
   docker compose ps mlflow-model-api

   # Kembalikan (scale down) ke 3 replika sesuai konfigurasi standar
   docker compose up -d --scale mlflow-model-api=3
   ```

---

## 📊 13. Observabilitas & Monitoring Operasional dengan Prometheus dan Grafana (LK-11)

Untuk memantau metrik operasional dan kesehatan model secara proaktif, stack Docker Compose diperluas menjadi **8 kontainer terintegrasi** dengan menambahkan eksposur metrik Prometheus `/metrics` pada setiap replika model MLflow (`Dockerfile.mlflow-model-monitored` + `src/monitoring/mlflow_metrics_app.py`), layanan scraper **Prometheus**, serta visualisasi **Grafana** terotomatisasi.

### A. Endpoint Observabilitas
| Layanan | Kontainer | Port / Endpoint | Fungsi |
| :--- | :--- | :--- | :--- |
| **Model Serving Exporter** | `mlops-mlflow-model-api-1..3` | `http://localhost:8080/metrics` | Eksposur latensi, RPS, Error Rate, CPU/RAM (`psutil`), skor prediksi, statistik ringkasan fitur input (*Mean/Median/StdDev*), Covariate Shift Z-Score, PSI, dan Rolling MAE |
| **FastAPI Metrics** | `mlops-api-service` | `http://localhost:8000/metrics` | Eksposur metrik permintaan dan latensi layanan orkestrator FastAPI |
| **Prometheus** | `mlops-prometheus` | `http://localhost:9090` (`http://localhost:9090/targets`, `/alerts`) | Pengambilan (*scraping*) berkala tiap 5 detik lintas 3 replika via `dns_sd_configs` pada `prometheus.yml` + evaluasi 6 aturan peringatan (`alert_rules.yml`) |
| **Grafana Dashboard** | `mlops-grafana` | `http://localhost:3000` (User/Pass: `admin` / `admin`) | Visualisasi 15 panel: KPI SLA, RPS per replika, P50/P95 Latency, HTTP Error Rate, CPU/RAM, Prediksi vs Rolling Mean/Median Input, Data Drift Z-Score & PSI, dan Model Decay MAE |

### B. Makna Metrik & Justifikasi Nilai Threshold Alert (`alert_rules.yml`)
Untuk mencegah *silent failure* sekaligus menghindari *alert fatigue* (Bab 11), setiap metrik yang dipantau memiliki definisi operasional, ambang batas terjustifikasi, dan durasi *debouncing* (`for`) sebelum peringatan berstatus `firing`:

| Nama Alert / Metrik | Pilar Monitoring | Threshold & Debouncing (`for`) | Severity | Justifikasi Teknis & Bisnis |
| :--- | :--- | :--- | :---: | :--- |
| **`USDIDRDataDriftDetected`** (`mlflow_model_input_drift_zscore`) | Performa ML (Proxy) | `Z-Score > 2.0` selama `10s` | `warning` | Pergeseran > 2 simpangan baku dari rata-rata latih 440 hari BI (`Rp16.943,60 ± Rp617,40`) menandakan rezim kurs memasuki ekor distribusi 5% yang berisiko memicu *covariate shift* (terbukti pada data `2026-11-20` Rp18.360,35 dengan `Z = 2.29`). |
| **`USDIDRDataDriftPSIDetected`** (`mlflow_model_input_drift_psi`) | Performa ML (Proxy) | `PSI > 0.20` selama `15s` | `warning` | Standar statistik perbankan & Bab 11: `PSI < 0.1` stabil, `0.1–0.2` pergeseran moderat, dan `PSI > 0.2` menandakan pergeseran distribusi signifikan terhadap 10 desil historis latih BI sehingga perlu investigasi/persiapan retraining. |
| **`USDIDRModelDecayRollingMAE`** (`mlflow_model_rolling_mae_idr`) | Performa ML & Bisnis | `Rolling MAE > 75.0 IDR` selama `30s` | `critical` | Batas SLA error maksimal **LK-01 Subbab 5.1** adalah `MAE < Rp75` (lebih dari 2× error tervalidasi model `Rp32,65` dan Naive Random Walk `Rp34,94`). Debouncing `30s` mencegah false alarm akibat 1 hari volatilitas sesaat sebelum memicu *Continuous Training*. |
| **`USDIDRHighErrorRate`** (`mlflow_model_requests_total{status!~"2.."}`) | Operasional | `Error Rate > 5%` selama `30s` | `critical` | Sesuai standar reliabilitas layanan & Bab 11 Slide 16: rasio HTTP non-2xx melampaui 5% dalam jendela 2 menit menandakan kerusakan skema payload, kegagalan model, atau beban berlebih yang membutuhkan tindakan segera. |
| **`USDIDRHighInferenceLatencySLA`** (`mlflow_model_inference_latency_seconds`) | Operasional | `P95 Latency > 0.100s` (`100 ms`) selama `30s` | `warning` | Memenuhi SLA inferensi *online real-time* **LK-01** (`< 100 ms`). Durasi `30s` menyaring lonjakan sesaat (*cold start*) sebelum memberi sinyal *horizontal scale-up* replika. |
| **`MLflowModelReplicaDown`** (`up{job="mlflow-model-api"}`) | Operasional | `Active Replicas < 3` selama `15s` | `critical` | Menjamin *High Availability* dan kapasitas *load balancing* 3 replika sesuai arsitektur **LK-10**; penurunan replika aktif segera memberi peringatan kegagalan kontainer. |

### C. Menjalankan Simulasi Beban Asli Bank Indonesia Lintas 3 Replika
1. **Bangun dan nyalakan 8 kontainer layanan beserta monitoring stack**:
   ```bash
   docker compose up -d --build
   docker compose ps
   ```
2. **Jalankan pemutaran historis data asli BI** (`120` hari bursa hingga `2026-11-20`, `240` request) untuk mengamati distribusi beban di ketiga replika dan deteksi *Data Drift*:
   ```bash
   python src/monitoring/simulate_workload.py --duration 65 --window-days 120
   ```
3. **Buka dashboard Grafana** pada `http://localhost:3000` (otomatis terhubung ke datasource Prometheus dengan dashboard **MLOps USD/IDR Model Observability & Drift Monitoring**):
   - **Data Drift Alert**: Terpicu ketika *Covariate Shift Z-Score* melampaui ambang `2.0` standar deviasi terhadap rata-rata data latih 440 hari (`Rp16.943,60 ± Rp617,40`; pada data `2026-11-20` Rp18.360,35 tercatat `Z = 2.29`), dievaluasi secara proaktif melalui aturan peringatan pada `alert_rules.yml` (`http://localhost:9090/alerts`).
   - **Model Decay Monitor & Closed-Loop Trigger**: Membandingkan *Online Rolling MAE* terhadap baseline *Naive Random Walk* (`34.94 IDR`) dan batas maksimal SLA **LK-01** (`75 IDR`). Jalankan pengontrol otomatis `python src/monitoring/drift_trigger.py` (atau tambahkan `--execute`) untuk mengkueri Prometheus secara terprogram dan memicu pipeline retraining (`LK-08`) saat terjadi degradasi performa.
   - **Reproduksi Pipeline DVC**: Jalankan `dvc dag` atau `dvc repro` berbasis `dvc.yaml` (`preprocess → train → evaluate`) untuk mengeksekusi ulang seluruh tahap secara deterministik.

---

## ✉️ 14. Undangan Kolaborator Dosen
Untuk transparansi monitoring berkala:
1. Masuk ke tab **Settings** repositori GitHub.
2. Pilih menu **Collaborators** > **Add people**.
3. Masukkan email dosen pengampu: `rizalespe@gmail.com` dan kirim undangan kolaborasi.



