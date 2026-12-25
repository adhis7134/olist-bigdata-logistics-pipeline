import os
import sys
import time
from pathlib import Path

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import findspark
import yaml

findspark.init()

from pyspark.sql import SparkSession


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_spark_session(spark_cfg: dict) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(f"{spark_cfg['app_name']}_SparkSQL_Gold")
        .master("local[*]")
        .config("spark.driver.memory", spark_cfg["driver_memory"])
        .config("spark.sql.shuffle.partitions", str(spark_cfg["shuffle_partitions"]))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def export_gold_csv(df, output_path: Path, label: str) -> None:
    pdf = df.toPandas()
    pdf.to_csv(output_path, index=False)
    print(f"      [OK] {label:<34} -> {output_path} ({len(pdf)} baris)")


def main() -> None:
    t_start = time.time()
    cfg = load_config()
    hdfs_silver = f"{cfg['paths']['hdfs_namenode']}{cfg['paths']['hdfs_silver_dir']}/logistics_master"
    gold_dir = Path(cfg["paths"]["gold_local_dir"])
    gold_dir.mkdir(parents=True, exist_ok=True)

    print("=== MULAI TAHAP 4: SPARK SQL ANALYTICS & GOLD LAYER ===")
    spark = build_spark_session(cfg["spark"])

    # Baca Silver Layer Parquet dari HDFS & daftarkan sebagai tabel Spark SQL
    silver_df = spark.read.parquet(hdfs_silver)
    silver_df.createOrReplaceTempView("logistics_silver")
    print(f"\n[1/2] Silver Layer dimuat dari HDFS: {silver_df.count():,} baris siap dianalisis.")

    # ------------------------------------------------------------------
    # Query 1: KPI Logistik per Negara Bagian (CTE + DENSE_RANK)
    # ------------------------------------------------------------------
    q_state_kpi = """
        WITH state_agg AS (
            SELECT
                customer_state,
                COUNT(*) AS total_orders,
                SUM(is_late) AS late_orders,
                ROUND(AVG(CAST(is_late AS DOUBLE)) * 100, 2) AS late_rate_pct,
                ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
                ROUND(AVG(delay_days), 2) AS avg_delay_days,
                ROUND(AVG(seller_to_customer_km), 1) AS avg_distance_km,
                ROUND(AVG(total_freight), 2) AS avg_freight_brl,
                ROUND(AVG(review_score), 2) AS avg_review_score
            FROM logistics_silver
            WHERE customer_state IS NOT NULL
            GROUP BY customer_state
        )
        SELECT
            DENSE_RANK() OVER (ORDER BY late_rate_pct DESC) AS bottleneck_rank,
            *
        FROM state_agg
        ORDER BY late_rate_pct DESC
    """
    df_state = spark.sql(q_state_kpi)

    # ------------------------------------------------------------------
    # Query 2: Tren Bulanan & Pertumbuhan MoM (Window Function LAG)
    # ------------------------------------------------------------------
    q_monthly_trend = """
        WITH monthly AS (
            SELECT
                purchase_year_month,
                COUNT(*) AS total_orders,
                ROUND(SUM(total_price), 2) AS total_gmv_brl,
                ROUND(AVG(CAST(is_late AS DOUBLE)) * 100, 2) AS late_rate_pct,
                ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
                ROUND(AVG(review_score), 2) AS avg_review_score
            FROM logistics_silver
            GROUP BY purchase_year_month
        ),
        monthly_lag AS (
            SELECT
                *,
                LAG(total_orders) OVER (ORDER BY purchase_year_month) AS prev_month_orders
            FROM monthly
        )
        SELECT
            purchase_year_month,
            total_orders,
            CASE
                WHEN prev_month_orders IS NOT NULL AND prev_month_orders > 0
                THEN ROUND((total_orders - prev_month_orders) * 100.0 / prev_month_orders, 2)
                ELSE NULL
            END AS mom_order_growth_pct,
            total_gmv_brl,
            late_rate_pct,
            avg_delivery_days,
            avg_review_score
        FROM monthly_lag
        ORDER BY purchase_year_month
    """
    df_monthly = spark.sql(q_monthly_trend)

    # ------------------------------------------------------------------
    # Query 3: Dampak Keterlambatan (HDFS) vs Skor & Komentar Ulasan (MongoDB)
    # ------------------------------------------------------------------
    q_delay_review = """
        WITH bucketed AS (
            SELECT
                CASE
                    WHEN delay_days <= -8 THEN '1. Early (>7 hari)'
                    WHEN delay_days BETWEEN -7 AND -1 THEN '2. Early (1-7 hari)'
                    WHEN delay_days = 0 THEN '3. On Time (0 hari)'
                    WHEN delay_days BETWEEN 1 AND 3 THEN '4. Late (1-3 hari)'
                    WHEN delay_days BETWEEN 4 AND 7 THEN '5. Late (4-7 hari)'
                    ELSE '6. Severe Late (>7 hari)'
                END AS delivery_timeliness_bucket,
                review_score,
                has_review_comment
            FROM logistics_silver
            WHERE review_score IS NOT NULL
        )
        SELECT
            delivery_timeliness_bucket,
            COUNT(*) AS order_count,
            ROUND(AVG(review_score), 2) AS avg_review_score,
            ROUND(AVG(CASE WHEN review_score <= 2 THEN 1.0 ELSE 0.0 END) * 100, 2) AS low_rating_1_2_pct,
            ROUND(AVG(CAST(has_review_comment AS DOUBLE)) * 100, 2) AS comment_rate_pct
        FROM bucketed
        GROUP BY delivery_timeliness_bucket
        ORDER BY delivery_timeliness_bucket
    """
    df_delay_review = spark.sql(q_delay_review)

    # ------------------------------------------------------------------
    # Query 4: Bottleneck Koridor Rute (Seller State -> Customer State)
    # ------------------------------------------------------------------
    q_corridor = """
        SELECT
            CONCAT(seller_state, ' -> ', customer_state) AS route_corridor,
            seller_state,
            customer_state,
            MAX(is_same_state) AS is_same_state,
            COUNT(*) AS total_orders,
            ROUND(AVG(CAST(is_late AS DOUBLE)) * 100, 2) AS late_rate_pct,
            ROUND(AVG(seller_to_customer_km), 1) AS avg_distance_km,
            ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
            ROUND(AVG(review_score), 2) AS avg_review_score
        FROM logistics_silver
        WHERE seller_state IS NOT NULL AND customer_state IS NOT NULL
        GROUP BY seller_state, customer_state
        HAVING COUNT(*) >= 200
        ORDER BY late_rate_pct DESC
        LIMIT 20
    """
    df_corridor = spark.sql(q_corridor)

    # ------------------------------------------------------------------
    # Query 5: Top 15 Kategori Produk & Karakteristik Logistiknya
    # ------------------------------------------------------------------
    q_category = """
        SELECT
            primary_category,
            COUNT(*) AS total_orders,
            ROUND(AVG(CAST(is_late AS DOUBLE)) * 100, 2) AS late_rate_pct,
            ROUND(AVG(total_weight_g), 1) AS avg_weight_g,
            ROUND(AVG(freight_ratio) * 100, 2) AS avg_freight_to_price_pct,
            ROUND(AVG(actual_delivery_days), 2) AS avg_delivery_days,
            ROUND(AVG(review_score), 2) AS avg_review_score
        FROM logistics_silver
        WHERE primary_category IS NOT NULL
        GROUP BY primary_category
        ORDER BY total_orders DESC
        LIMIT 15
    """
    df_category = spark.sql(q_category)

    # Ekspor seluruh Gold Layer ke data/gold/*.csv
    print("\n[2/2] Mengekspor 5 tabel Gold Layer (CSV) ke data/gold/...")
    export_gold_csv(df_state, gold_dir / "gold_state_logistics_kpi.csv", "State Logistics KPI")
    export_gold_csv(df_monthly, gold_dir / "gold_monthly_trend_kpi.csv", "Monthly Trend & MoM Growth")
    export_gold_csv(df_delay_review, gold_dir / "gold_delay_vs_review_impact.csv", "Delay vs Review Impact")
    export_gold_csv(df_corridor, gold_dir / "gold_route_corridor_kpi.csv", "Top 20 Bottleneck Corridors")
    export_gold_csv(df_category, gold_dir / "gold_category_logistics_kpi.csv", "Top 15 Category Logistics")

    # Tampilkan 3 insight utama langsung di terminal
    print("\n--- INSIGHT 1: DAMPAK KETERLAMBATAN TERHADAP ULASAN (HDFS + MONGODB) ---")
    df_delay_review.show(truncate=False)

    print("--- INSIGHT 2: TOP 10 NEGARA BAGIAN DENGAN TINGKAT KETERLAMBATAN TERTINGGI ---")
    df_state.show(10, truncate=False)

    print("--- INSIGHT 3: TOP 10 KORIDOR RUTE PENGIRIMAN PALING RAWAN TERLAMBAT (>=200 ORDER) ---")
    df_corridor.show(10, truncate=False)

    spark.stop()
    print(f"=== TAHAP 4 SELESAI DALAM {time.time() - t_start:.2f} DETIK ===")


if __name__ == "__main__":
    main()