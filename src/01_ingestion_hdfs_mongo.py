import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd
import yaml
from pymongo import MongoClient

STRUCTURED_FILES = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]

REVIEW_FILE = "olist_order_reviews_dataset.csv"


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_sample_files(raw_dir: Path, sample_dir: Path, n_rows: int = 50) -> None:
    print("\n[1/3] Membuat sampel dataset (50 baris/file) untuk dokumentasi GitHub...")
    sample_dir.mkdir(parents=True, exist_ok=True)
    for csv_file in sorted(raw_dir.glob("*.csv")):
        df_sample = pd.read_csv(csv_file, nrows=n_rows)
        df_sample.to_csv(sample_dir / f"sample_{csv_file.name}", index=False)
    print(f"      Selesai: {len(list(sample_dir.glob('*.csv')))} file sampel tersimpan di {sample_dir}/")


def ingest_to_hdfs(raw_dir: Path, hdfs_raw_dir: str) -> None:
    print(f"\n[2/3] Ingestion 8 file terstruktur ke Hadoop HDFS ({hdfs_raw_dir})...")
    hdfs_bin = shutil.which("hdfs") or shutil.which("hdfs.cmd")
    if not hdfs_bin:
        raise FileNotFoundError("Perintah 'hdfs' tidak ditemukan di PATH sistem.")

    # Buat direktori target di HDFS jika belum ada
    subprocess.run([hdfs_bin, "dfs", "-mkdir", "-p", hdfs_raw_dir], check=True)

    total_start = time.time()
    for filename in STRUCTURED_FILES:
        local_path = (raw_dir / filename).resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {local_path}")

        size_mb = local_path.stat().st_size / (1024 * 1024)
        t0 = time.time()
        subprocess.run(
            [hdfs_bin, "dfs", "-put", "-f", str(local_path), f"{hdfs_raw_dir}/{filename}"],
            check=True,
        )
        elapsed = time.time() - t0
        print(f"      [OK] {filename:<40} | {size_mb:6.2f} MB | {elapsed:5.2f} detik")

    print(f"      Total waktu ingestion HDFS: {time.time() - total_start:.2f} detik")


def ingest_reviews_to_mongodb(raw_dir: Path, mongo_cfg: dict) -> None:
    print("\n[3/3] Ingestion data ulasan semi-terstruktur (JSON) ke MongoDB...")
    review_path = (raw_dir / REVIEW_FILE).resolve()
    if not review_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {review_path}")

    t0 = time.time()
    df = pd.read_csv(review_path, dtype=str)

    documents = []
    with_comment_count = 0

    for row in df.to_dict(orient="records"):
        title = row.get("review_comment_title")
        message = row.get("review_comment_message")
        has_title = pd.notna(title) and str(title).strip() != ""
        has_message = pd.notna(message) and str(message).strip() != ""

        score_val = row.get("review_score")
        doc = {
            "review_id": row.get("review_id"),
            "order_id": row.get("order_id"),
            "review_score": int(score_val) if pd.notna(score_val) and str(score_val).isdigit() else None,
            "review_creation_date": row.get("review_creation_date") if pd.notna(row.get("review_creation_date")) else None,
            "review_answer_timestamp": row.get("review_answer_timestamp") if pd.notna(row.get("review_answer_timestamp")) else None,
            "has_comment": has_title or has_message,
        }

        # Skema fleksibel NoSQL: field 'comment' hanya ditambahkan jika ada teks ulasan
        if has_title or has_message:
            with_comment_count += 1
            comment_obj = {}
            if has_title:
                comment_obj["title"] = str(title).strip()
            if has_message:
                comment_obj["message"] = str(message).strip()
            doc["comment"] = comment_obj

        documents.append(doc)

    client = MongoClient(mongo_cfg["uri"])
    db = client[mongo_cfg["database"]]
    collection = db[mongo_cfg["collection_reviews"]]

    # Reset koleksi agar skrip bersifat idempotent (aman dijalankan ulang tanpa duplikasi)
    collection.drop()

    batch_size = 5000
    for i in range(0, len(documents), batch_size):
        collection.insert_many(documents[i : i + batch_size])

    collection.create_index("order_id")
    collection.create_index("review_score")
    client.close()

    elapsed = time.time() - t0
    print(f"      [OK] Total dokumen tersimpan : {len(documents):,} dokumen")
    print(f"      [OK] Dokumen dengan komentar : {with_comment_count:,} dokumen ({with_comment_count/len(documents)*100:.1f}%)")
    print(f"      [OK] Database / Koleksi      : {mongo_cfg['database']}.{mongo_cfg['collection_reviews']}")
    print(f"      Total waktu ingestion MongoDB: {elapsed:.2f} detik")


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_local_dir"])
    sample_dir = Path(cfg["paths"]["sample_local_dir"])

    print("=== MULAI TAHAP DATA INGESTION (HDFS + MONGODB) ===")
    generate_sample_files(raw_dir, sample_dir)
    ingest_to_hdfs(raw_dir, cfg["paths"]["hdfs_raw_dir"])
    ingest_reviews_to_mongodb(raw_dir, cfg["mongodb"])
    print("\n=== DATA INGESTION SELESAI ===")


if __name__ == "__main__":
    main()