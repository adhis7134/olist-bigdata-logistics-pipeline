import os
import sys
import time

# Wajib diset sebelum inisialisasi Spark agar worker memakai Python 3.11 dari .venv
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import findspark
import yaml
from pymongo import MongoClient

findspark.init()

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_spark_session(spark_cfg: dict) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(f"{spark_cfg['app_name']}_ETL_Silver")
        .master("local[*]")
        .config("spark.driver.memory", spark_cfg["driver_memory"])
        .config("spark.sql.shuffle.partitions", str(spark_cfg["shuffle_partitions"]))
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def load_reviews_from_mongodb(spark: SparkSession, mongo_cfg: dict):
    client = MongoClient(mongo_cfg["uri"])
    collection = client[mongo_cfg["database"]][mongo_cfg["collection_reviews"]]

    cursor = collection.find(
        {},
        {"_id": 0, "order_id": 1, "review_score": 1, "has_comment": 1},
    )

    rows = [
        (
            doc.get("order_id"),
            int(doc["review_score"]) if doc.get("review_score") is not None else None,
            1 if doc.get("has_comment") else 0,
        )
        for doc in cursor
    ]
    client.close()

    schema = StructType(
        [
            StructField("order_id", StringType(), True),
            StructField("review_score", IntegerType(), True),
            StructField("has_comment", IntegerType(), True),
        ]
    )
    return spark.createDataFrame(rows, schema=schema)


def main() -> None:
    t_start = time.time()
    cfg = load_config()
    hdfs_raw = f"{cfg['paths']['hdfs_namenode']}{cfg['paths']['hdfs_raw_dir']}"
    hdfs_silver = f"{cfg['paths']['hdfs_namenode']}{cfg['paths']['hdfs_silver_dir']}"

    print("=== MULAI TAHAP 3: SPARK ETL & INTEGRASI HIBRIDA (SILVER LAYER) ===")
    spark = build_spark_session(cfg["spark"])

    # ------------------------------------------------------------------
    # 1. Load 8 tabel terstruktur dari HDFS (/olist/raw)
    # ------------------------------------------------------------------
    print("\n[1/5] Membaca 8 dataset terstruktur dari Hadoop HDFS...")
    read_csv = lambda name: spark.read.csv(f"{hdfs_raw}/{name}", header=True, inferSchema=True)

    orders = read_csv("olist_orders_dataset.csv")
    items = read_csv("olist_order_items_dataset.csv")
    payments = read_csv("olist_order_payments_dataset.csv")
    customers = read_csv("olist_customers_dataset.csv")
    sellers = read_csv("olist_sellers_dataset.csv")
    products = read_csv("olist_products_dataset.csv")
    geolocation = read_csv("olist_geolocation_dataset.csv")
    # Gunakan .toDF() untuk menghindari potensi karakter UTF-8 BOM pada header CSV
    cat_trans = read_csv("product_category_name_translation.csv").toDF(
        "product_category_name", "product_category_name_english"
    )

    raw_order_count = orders.count()
    raw_geo_count = geolocation.count()
    print(f"      Orders mentah     : {raw_order_count:,} baris")
    print(f"      Geolocation mentah: {raw_geo_count:,} baris")

    # ------------------------------------------------------------------
    # 2. Load data ulasan semi-terstruktur dari MongoDB
    # ------------------------------------------------------------------
    print("\n[2/5] Menarik data ulasan semi-terstruktur dari MongoDB...")
    reviews_raw = load_reviews_from_mongodb(spark, cfg["mongodb"])
    reviews_agg = reviews_raw.groupBy("order_id").agg(
        F.round(F.avg("review_score"), 2).alias("review_score"),
        F.max("has_comment").alias("has_review_comment"),
        F.count("*").alias("review_count"),
    )
    print(f"      Dokumen ulasan terbaca : {reviews_raw.count():,} dokumen")
    print(f"      Order unik ber-ulasan  : {reviews_agg.count():,} pesanan")

    # ------------------------------------------------------------------
    # 3. Cleaning & Agregasi Tabel Pendukung
    # ------------------------------------------------------------------
    print("\n[3/5] Cleaning & agregasi geolokasi, item produk, dan pembayaran...")

    # Deduplikasi geolokasi + filter koordinat dalam batas geografis Brasil
    geo_clean = (
        geolocation.filter(
            (F.col("geolocation_lat").between(-35.0, 6.0))
            & (F.col("geolocation_lng").between(-75.0, -32.0))
        )
        .withColumn("zip_prefix", F.lpad(F.col("geolocation_zip_code_prefix").cast("string"), 5, "0"))
        .groupBy("zip_prefix")
        .agg(
            F.avg("geolocation_lat").alias("lat"),
            F.avg("geolocation_lng").alias("lng"),
        )
    )

    # Gabung produk dengan terjemahan kategori bahasa Inggris + hitung volume
    products_clean = (
        products.join(cat_trans, on="product_category_name", how="left")
        .withColumn(
            "product_category",
            F.coalesce(F.col("product_category_name_english"), F.col("product_category_name"), F.lit("unknown")),
        )
        .withColumn(
            "product_volume_cm3",
            F.col("product_length_cm") * F.col("product_height_cm") * F.col("product_width_cm"),
        )
        .select("product_id", "product_category", "product_weight_g", "product_volume_cm3")
    )

    # Agregasi item per order_id (karena 1 pesanan bisa berisi beberapa item)
    items_enriched = items.join(products_clean, on="product_id", how="left")
    items_agg = items_enriched.groupBy("order_id").agg(
        F.count("order_item_id").alias("item_count"),
        F.round(F.sum("price"), 2).alias("total_price"),
        F.round(F.sum("freight_value"), 2).alias("total_freight"),
        F.round(F.sum(F.coalesce(F.col("product_weight_g"), F.lit(0.0))), 2).alias("total_weight_g"),
        F.round(F.sum(F.coalesce(F.col("product_volume_cm3"), F.lit(0.0))), 2).alias("total_volume_cm3"),
        F.first("seller_id", ignorenulls=True).alias("primary_seller_id"),
        F.first("product_category", ignorenulls=True).alias("primary_category"),
    )

    # Agregasi pembayaran per order_id
    payments_agg = payments.groupBy("order_id").agg(
        F.round(F.sum("payment_value"), 2).alias("total_payment_value"),
        F.max("payment_installments").alias("max_installments"),
        F.first("payment_type", ignorenulls=True).alias("primary_payment_type"),
    )

    # Standarisasi kode pos pelanggan & penjual
    customers_clean = customers.select(
        "customer_id",
        "customer_unique_id",
        F.lpad(F.col("customer_zip_code_prefix").cast("string"), 5, "0").alias("customer_zip_prefix"),
        "customer_city",
        "customer_state",
    )
    sellers_clean = sellers.select(
        F.col("seller_id").alias("primary_seller_id"),
        F.lpad(F.col("seller_zip_code_prefix").cast("string"), 5, "0").alias("seller_zip_prefix"),
        "seller_city",
        "seller_state",
    )

    # ------------------------------------------------------------------
    # 4. Feature Engineering Logistik & Jarak Haversine
    # ------------------------------------------------------------------
    print("\n[4/5] Menggabungkan tabel master & menghitung fitur logistik + jarak Haversine...")

    orders_delivered = (
        orders.filter(F.col("order_status") == "delivered")
        .withColumn("purchase_ts", F.to_timestamp("order_purchase_timestamp"))
        .withColumn("approved_ts", F.to_timestamp("order_approved_at"))
        .withColumn("carrier_ts", F.to_timestamp("order_delivered_carrier_date"))
        .withColumn("delivered_ts", F.to_timestamp("order_delivered_customer_date"))
        .withColumn("estimated_ts", F.to_timestamp("order_estimated_delivery_date"))
        .filter(
            F.col("purchase_ts").isNotNull()
            & F.col("delivered_ts").isNotNull()
            & F.col("estimated_ts").isNotNull()
            & (F.col("delivered_ts") >= F.col("purchase_ts"))
        )
        .withColumn(
            "actual_delivery_days",
            F.round((F.unix_timestamp("delivered_ts") - F.unix_timestamp("purchase_ts")) / 86400.0, 2),
        )
        .withColumn(
            "estimated_delivery_days",
            F.round((F.unix_timestamp("estimated_ts") - F.unix_timestamp("purchase_ts")) / 86400.0, 2),
        )
        .withColumn(
            "carrier_handover_days",
            F.when(
                F.col("carrier_ts").isNotNull() & F.col("approved_ts").isNotNull(),
                F.round((F.unix_timestamp("carrier_ts") - F.unix_timestamp("approved_ts")) / 86400.0, 2),
            ),
        )
        .withColumn("delay_days", F.datediff(F.col("delivered_ts"), F.col("estimated_ts")))
        .withColumn("is_late", F.when(F.col("delay_days") > 0, 1).otherwise(0))
        .withColumn("purchase_year", F.year("purchase_ts"))
        .withColumn("purchase_month", F.month("purchase_ts"))
        .withColumn("purchase_year_month", F.date_format("purchase_ts", "yyyy-MM"))
        .withColumn("purchase_dayofweek", F.dayofweek("purchase_ts"))
    )

    cust_geo = geo_clean.select(
        F.col("zip_prefix").alias("customer_zip_prefix"),
        F.col("lat").alias("customer_lat"),
        F.col("lng").alias("customer_lng"),
    )
    sell_geo = geo_clean.select(
        F.col("zip_prefix").alias("seller_zip_prefix"),
        F.col("lat").alias("seller_lat"),
        F.col("lng").alias("seller_lng"),
    )

    master_df = (
        orders_delivered
        .join(items_agg, on="order_id", how="inner")
        .join(payments_agg, on="order_id", how="left")
        .join(reviews_agg, on="order_id", how="left")
        .join(customers_clean, on="customer_id", how="left")
        .join(sellers_clean, on="primary_seller_id", how="left")
        .join(cust_geo, on="customer_zip_prefix", how="left")
        .join(sell_geo, on="seller_zip_prefix", how="left")
    )

    # Hitung jarak lurus (Haversine, km) menggunakan ekspresi Spark SQL murni
    dlat = F.radians(F.col("customer_lat") - F.col("seller_lat"))
    dlng = F.radians(F.col("customer_lng") - F.col("seller_lng"))
    a_expr = (
        F.pow(F.sin(dlat / 2), 2)
        + F.cos(F.radians(F.col("seller_lat")))
        * F.cos(F.radians(F.col("customer_lat")))
        * F.pow(F.sin(dlng / 2), 2)
    )

    silver_df = (
        master_df.withColumn(
            "seller_to_customer_km",
            F.when(
                F.col("customer_lat").isNotNull() & F.col("seller_lat").isNotNull(),
                F.round(F.lit(6371.0) * 2 * F.asin(F.sqrt(F.least(F.lit(1.0), a_expr))), 2),
            ),
        )
        .withColumn(
            "is_same_state",
            F.when(F.col("customer_state") == F.col("seller_state"), 1).otherwise(0),
        )
        .withColumn(
            "freight_ratio",
            F.when(F.col("total_price") > 0, F.round(F.col("total_freight") / F.col("total_price"), 4)),
        )
        .select(
            "order_id",
            "customer_unique_id",
            "primary_seller_id",
            "purchase_ts",
            "delivered_ts",
            "estimated_ts",
            "purchase_year",
            "purchase_month",
            "purchase_year_month",
            "purchase_dayofweek",
            "actual_delivery_days",
            "estimated_delivery_days",
            "carrier_handover_days",
            "delay_days",
            "is_late",
            "item_count",
            "primary_category",
            "total_price",
            "total_freight",
            "freight_ratio",
            "total_weight_g",
            "total_volume_cm3",
            "total_payment_value",
            "max_installments",
            "primary_payment_type",
            "customer_city",
            "customer_state",
            "seller_city",
            "seller_state",
            "is_same_state",
            "seller_to_customer_km",
            "review_score",
            "has_review_comment",
        )
    )

    # ------------------------------------------------------------------
    # 5. Simpan ke HDFS Silver Layer dalam format Parquet (Snappy)
    # ------------------------------------------------------------------
    output_path = f"{hdfs_silver}/logistics_master"
    print(f"\n[5/5] Menyimpan Silver Layer Parquet ke {output_path} ...")
    silver_df.coalesce(4).write.mode("overwrite").parquet(output_path)

    # Verifikasi cepat dari Parquet yang baru tersimpan di HDFS
    verify_df = spark.read.parquet(output_path)
    total_silver = verify_df.count()
    late_count = verify_df.filter(F.col("is_late") == 1).count()
    avg_stats = verify_df.agg(
        F.round(F.avg("actual_delivery_days"), 2).alias("avg_delivery"),
        F.round(F.avg("seller_to_customer_km"), 1).alias("avg_km"),
        F.round(F.avg("review_score"), 2).alias("avg_review"),
    ).collect()[0]

    elapsed = time.time() - t_start
    print("\n--- RINGKASAN SILVER LAYER (HDFS PARQUET) ---")
    print(f"Total baris bersih (delivered) : {total_silver:,} pesanan (dari {raw_order_count:,} mentah)")
    print(f"Pesanan terlambat (is_late=1)  : {late_count:,} pesanan ({late_count / total_silver * 100:.2f}%)")
    print(f"Rata-rata durasi pengiriman    : {avg_stats['avg_delivery']} hari")
    print(f"Rata-rata jarak penjual-pembeli: {avg_stats['avg_km']} km")
    print(f"Rata-rata skor ulasan (MongoDB): {avg_stats['avg_review']} / 5.00")
    print(f"Total waktu proses ETL Spark   : {elapsed:.2f} detik")

    print("\nContoh 5 baris Silver Layer:")
    verify_df.select(
        "order_id",
        "customer_state",
        "seller_state",
        "seller_to_customer_km",
        "actual_delivery_days",
        "delay_days",
        "is_late",
        "review_score",
    ).show(5, truncate=False)

    spark.stop()
    print("=== TAHAP 3 SELESAI ===")


if __name__ == "__main__":
    main()