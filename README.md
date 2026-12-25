# Olist E-Commerce Big Data Logistics & Delay Risk Pipeline

End-to-end Big Data pipeline untuk analisis performa logistik dan prediksi risiko keterlambatan pengiriman pada dataset **Brazilian E-Commerce Public Dataset by Olist**, dibangun menggunakan arsitektur **Medallion (Raw → Silver → Gold)** dengan integrasi penyimpanan hibrida **Hadoop HDFS + MongoDB**, pemrosesan terdistribusi **Apache Spark (PySpark, Spark SQL, Spark MLlib)**, dan visualisasi interaktif **Streamlit**.

---

## Arsitektur Pipeline

```text
[Raw Sources (~120.4 MB)]
  ├── 8 Structured CSV (Orders, Items, Geo, dll.) ──► Hadoop HDFS (/olist/raw | 106.6 MB)
  └── Semi-Structured Reviews (99,224 JSON docs)  ──► MongoDB (olist_logistics_db.order_reviews)
                                                            │
                                                            ▼
                                     [PySpark 3.5.8 ETL & Feature Engineering]
                                       • Deduplikasi ~1 juta koordinat geolokasi
                                       • Kalkulasi jarak Haversine & KPI logistik
                                       • Integrasi hibrida transaksi HDFS + ulasan MongoDB
                                                            │
                                                            ▼
                                   [Silver Layer: HDFS Parquet + Snappy (12.0 MB)]
                                      96,470 pesanan delivered | Kompresi ~90%
                                              │                           │
                                              ▼                           ▼
                              [Spark SQL Analytics (Gold)]    [Spark MLlib Delay Risk]
                              • 5 KPI tabel (CTE, Window)     • Balanced Class Weighting
                              • Ekspor ke data/gold/*.csv     • LR vs RF vs GBTClassifier
                                              │               • Best Model -> HDFS (/olist/models)
                                              └───────────┬───────────────┘
                                                          ▼
                                       [Interactive Dashboard (Streamlit + Plotly)]
```

---

## Tech Stack

| Layer | Teknologi |
| :--- | :--- |
| **Distributed Storage** | Apache Hadoop HDFS 2.9.2 (Raw CSV, Silver Parquet Snappy, ML Models) |
| **NoSQL Document Store** | MongoDB 8.x (`pymongo`, koleksi `olist_logistics_db.order_reviews`) |
| **Distributed Processing** | Apache Spark 3.5.8 (PySpark DataFrame API, Spark SQL, Spark MLlib) |
| **Visualization** | Streamlit, Plotly, Pandas |
| **Environment** | Python 3.11 (`.venv`), YAML Config (`config/config.yaml`) |

---

## Hasil & Temuan Utama

### 1. Efisiensi Penyimpanan & Statistik Silver Layer
* **Kompresi Penyimpanan (~90%):** Data mentah ~120,4 MB (106,6 MB CSV HDFS + ulasan MongoDB) terkompresi menjadi **12,0 MB** dalam format kolom **Parquet (Snappy)** di `/olist/silver/logistics_master`.
* **Cakupan Data Bersih:** **96.470 pesanan** (`delivered`) dari 99.441 pesanan mentah, dengan tingkat keterlambatan nasional **6,77%** (6.534 pesanan), rata-rata durasi pengiriman **12,56 hari**, jarak rata-rata **600,4 km**, dan rata-rata skor ulasan **4,16 / 5,00**.

### 2. Dampak Keterlambatan terhadap Kepuasan Pelanggan (Integrasi HDFS + MongoDB)

| Ketepatan Pengiriman | Jumlah Pesanan | Rata-rata Rating | Rating 1–2 Bintang | Tingkat Komentar (MongoDB) |
| :--- | :---: | :---: | :---: | :---: |
| Early (>7 hari) | 70,929 | 4.32 | 8.94% | 41.51% |
| Early (1–7 hari) | 17,234 | 4.20 | 10.21% | 39.59% |
| On Time (0 hari) | 1,280 | 4.04 | 12.27% | 41.80% |
| Late (1–3 hari) | 1,852 | 3.29 | 32.18% | 49.84% |
| Late (4–7 hari) | 1,748 | 2.11 | 67.56% | 60.93% |
| **Severe Late (>7 hari)** | **2,781** | **1.70** | **79.18%** | **66.45%** |

* **Bottleneck Geografis & Koridor:** Negara bagian timur laut mencatat keterlambatan tertinggi (**AL 21,41%**, **MA 17,43%**, **SE 15,22%**). Namun temuan paling berdampak secara volume berada pada koridor **`SP -> RJ`** (**8.158 pesanan**, jarak hanya **440,9 km**) dengan tingkat keterlambatan **14,12%** (>2x rata-rata nasional).

### 3. Benchmark Model Prediksi Keterlambatan (Spark MLlib)
Pelatihan dilakukan menggunakan fitur *pre-delivery* (bebas *data leakage*) pada 77.356 data latih dan 19.114 data uji dengan **Balanced Class Weighting** (0.536 untuk *On-Time*, 7.417 untuk *Late*):

| Model | ROC-AUC | PR-AUC | F1 (Late) | Precision (Late) | Recall (Late) | Accuracy | Waktu Latih |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GBTClassifier** | **0.8304** | **0.3870** | **0.3019** | **0.1898** | **0.7369** | **0.7648** | 22.08s |
| RandomForest | 0.7751 | 0.2521 | 0.2647 | 0.1646 | 0.6763 | 0.7408 | 6.90s |
| LogisticRegression | 0.7740 | 0.2893 | 0.2557 | 0.1579 | 0.6725 | 0.7298 | 8.81s |

* **4 Fitur Terpenting (60,8% total bobot GBT):** `estimated_delivery_days` (20,8%), `purchase_month` (16,3%), `carrier_handover_days` (14,4%), dan `seller_to_customer_km` (9,2%).

---

## Struktur Proyek

```text
olist-bigdata-logistics-pipeline/
├── config/
│   └── config.yaml                       # Konfigurasi path HDFS, MongoDB, dan parameter Spark
├── dashboard/
│   ├── app.py                            # Aplikasi dashboard interaktif Streamlit + Plotly
│   └── screenshots/                      # Dokumentasi tampilan dashboard
├── data/
│   ├── gold/                             # 5 tabel KPI Spark SQL + 3 file evaluasi Spark MLlib
│   └── sample/                           # Sampel 50 baris/file untuk dokumentasi repositori
├── src/
│   ├── 01_ingestion_hdfs_mongo.py        # Tahap 2: Ingestion 8 CSV ke HDFS & ulasan JSON ke MongoDB
│   ├── 02_etl_spark_silver.py            # Tahap 3: PySpark ETL, Haversine, & Silver Parquet
│   ├── 03_analytics_spark_sql_gold.py    # Tahap 4: 5 kueri Spark SQL (CTE & Window Functions)
│   └── 04_ml_spark_delay_prediction.py   # Tahap 5: Spark MLlib pipeline & model benchmark
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan

### 1. Instalasi Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Menjalankan Full Pipeline (Memerlukan Hadoop HDFS & MongoDB Aktif)
Letakkan 9 file CSV Olist di `data/raw/`, nyalakan layanan HDFS (`start-dfs.cmd`) dan MongoDB, lalu jalankan secara berurutan:

```powershell
python src/01_ingestion_hdfs_mongo.py
python src/02_etl_spark_silver.py
python src/03_analytics_spark_sql_gold.py
python src/04_ml_spark_delay_prediction.py
```

### 3. Menjalankan Dashboard (Bisa Langsung Tanpa HDFS/MongoDB)
Dashboard membaca langsung hasil Gold Layer di `data/gold/`:

```powershell
streamlit run dashboard/app.py
```