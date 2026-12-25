import os
import sys
import time
from pathlib import Path

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import findspark
import pandas as pd
import yaml

findspark.init()

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession, functions as F

NUMERIC_FEATURES = [
    "estimated_delivery_days",
    "carrier_handover_days",
    "seller_to_customer_km",
    "total_price",
    "total_freight",
    "freight_ratio",
    "total_weight_g",
    "total_volume_cm3",
    "item_count",
    "is_same_state",
    "purchase_month",
    "purchase_dayofweek",
]

CATEGORICAL_FEATURES = [
    "customer_state",
    "seller_state",
    "primary_category",
    "primary_payment_type",
]


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_spark_session(spark_cfg: dict) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(f"{spark_cfg['app_name']}_MLlib_DelayPrediction")
        .master("local[*]")
        .config("spark.driver.memory", spark_cfg["driver_memory"])
        .config("spark.sql.shuffle.partitions", str(spark_cfg["shuffle_partitions"]))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def extract_feature_names(transformed_df, features_col: str = "features") -> dict:
    meta = transformed_df.schema[features_col].metadata.get("ml_attr", {})
    attrs = meta.get("attrs", {})
    idx_to_name = {}
    for attr_type in ("numeric", "binary", "nominal"):
        for item in attrs.get(attr_type, []):
            idx_to_name[item["idx"]] = item["name"]
    return idx_to_name


def evaluate_predictions(pred_df, model_name: str, train_seconds: float) -> tuple[dict, dict]:
    eval_roc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    eval_pr = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )

    roc_auc = eval_roc.evaluate(pred_df)
    pr_auc = eval_pr.evaluate(pred_df)

    # Hitung Confusion Matrix eksplisit untuk kelas Late (1.0)
    cm_rows = pred_df.groupBy("label", "prediction").count().collect()
    cm = {(int(r["label"]), int(r["prediction"])): int(r["count"]) for r in cm_rows}

    tn = cm.get((0, 0), 0)
    fp = cm.get((0, 1), 0)
    fn = cm.get((1, 0), 0)
    tp = cm.get((1, 1), 0)

    total = tn + fp + fn + tp
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    metrics = {
        "model": model_name,
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1_late": round(f1, 4),
        "precision_late": round(precision, 4),
        "recall_late": round(recall, 4),
        "accuracy": round(accuracy, 4),
        "train_seconds": round(train_seconds, 2),
    }
    cm_dict = {"model": model_name, "tn": tn, "fp": fp, "fn": fn, "tp": tp}
    return metrics, cm_dict


def main() -> None:
    t_start = time.time()
    cfg = load_config()
    hdfs_namenode = cfg["paths"]["hdfs_namenode"]
    hdfs_silver = f"{hdfs_namenode}{cfg['paths']['hdfs_silver_dir']}/logistics_master"
    hdfs_model_out = f"{hdfs_namenode}/olist/models/best_delay_model"
    gold_dir = Path(cfg["paths"]["gold_local_dir"])
    gold_dir.mkdir(parents=True, exist_ok=True)

    print("=== MULAI TAHAP 5: SPARK MLLIB PREDIKSI KETERLAMBATAN PENGIRIMAN ===")
    spark = build_spark_session(cfg["spark"])

    # ------------------------------------------------------------------
    # 1. Load Silver Layer & Persiapan Fitur (Anti Data Leakage)
    # ------------------------------------------------------------------
    print("\n[1/5] Memuat Silver Layer & membersihkan fitur pre-delivery...")
    df = spark.read.parquet(hdfs_silver)

    # Bersihkan anomali jeda serah-terima negatif (<0 hari) sebelum imputasi
    df_ml = df.withColumn(
        "carrier_handover_days",
        F.when(F.col("carrier_handover_days") >= 0, F.col("carrier_handover_days")).otherwise(None),
    )

    for col_name in NUMERIC_FEATURES:
        df_ml = df_ml.withColumn(col_name, F.col(col_name).cast("double"))

    for col_name in CATEGORICAL_FEATURES:
        df_ml = df_ml.withColumn(
            col_name, F.coalesce(F.col(col_name).cast("string"), F.lit("unknown"))
        )

    df_ml = df_ml.withColumn("label", F.col("is_late").cast("double")).select(
        "label", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES
    )

    # Split 80% Train / 20% Test
    train_raw, test_raw = df_ml.randomSplit([0.8, 0.2], seed=42)

    # Hitung bobot kelas seimbang (balanced class weights) dari data latih
    counts = {
        row["label"]: row["count"] for row in train_raw.groupBy("label").count().collect()
    }
    n_total = counts[0.0] + counts[1.0]
    w_on_time = n_total / (2.0 * counts[0.0])
    w_late = n_total / (2.0 * counts[1.0])

    train_df = train_raw.withColumn(
        "class_weight",
        F.when(F.col("label") == 1.0, F.lit(w_late)).otherwise(F.lit(w_on_time)),
    ).cache()
    test_df = test_raw.cache()

    print(f"      Data latih : {n_total:,} baris (On-time: {counts[0.0]:,}, Late: {counts[1.0]:,})")
    print(f"      Data uji   : {test_df.count():,} baris")
    print(f"      Class weight -> On-time (0): {w_on_time:.3f} | Late (1): {w_late:.3f}")

    # ------------------------------------------------------------------
    # 2. Bangun Preprocessing Pipeline (Imputer + Indexer + OHE + Assembler)
    # ------------------------------------------------------------------
    print("\n[2/5] Menyusun Spark ML Preprocessing Pipeline...")
    imputed_cols = [f"{c}_imp" for c in NUMERIC_FEATURES]
    indexed_cols = [f"{c}_idx" for c in CATEGORICAL_FEATURES]
    ohe_cols = [f"{c}_ohe" for c in CATEGORICAL_FEATURES]

    imputer = Imputer(inputCols=NUMERIC_FEATURES, outputCols=imputed_cols, strategy="median")
    indexer = StringIndexer(inputCols=CATEGORICAL_FEATURES, outputCols=indexed_cols, handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=indexed_cols, outputCols=ohe_cols, handleInvalid="keep")
    assembler = VectorAssembler(
        inputCols=imputed_cols + ohe_cols, outputCol="features", handleInvalid="skip"
    )

    preprocess_stages = [imputer, indexer, encoder, assembler]

    # ------------------------------------------------------------------
    # 3. Latih & Evaluasi 3 Model Klasifikasi
    # ------------------------------------------------------------------
    print("\n[3/5] Melatih dan mengevaluasi 3 model Spark MLlib...")
    models = {
        "LogisticRegression": LogisticRegression(
            featuresCol="features",
            labelCol="label",
            weightCol="class_weight",
            maxIter=50,
            regParam=0.05,
        ),
        "RandomForest": RandomForestClassifier(
            featuresCol="features",
            labelCol="label",
            weightCol="class_weight",
            numTrees=60,
            maxDepth=8,
            seed=42,
        ),
        "GBTClassifier": GBTClassifier(
            featuresCol="features",
            labelCol="label",
            weightCol="class_weight",
            maxIter=35,
            maxDepth=5,
            stepSize=0.1,
            seed=42,
        ),
    }

    results = []
    cm_results = []
    fitted_pipelines = {}
    sample_transformed = None

    for name, estimator in models.items():
        t0 = time.time()
        pipeline = Pipeline(stages=preprocess_stages + [estimator])
        fitted_model = pipeline.fit(train_df)
        train_sec = time.time() - t0

        preds = fitted_model.transform(test_df)
        if sample_transformed is None:
            sample_transformed = preds

        metrics, cm_dict = evaluate_predictions(preds, name, train_sec)
        results.append(metrics)
        cm_results.append(cm_dict)
        fitted_pipelines[name] = fitted_model

        print(
            f"      [OK] {name:<19} | ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f} | F1(Late): {metrics['f1_late']:.4f} | "
            f"Recall(Late): {metrics['recall_late']:.4f} | {train_sec:.1f}s"
        )

    # ------------------------------------------------------------------
    # 4. Pilih Model Terbaik & Ekstrak Feature Importance
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results).sort_values(by="roc_auc", ascending=False).reset_index(drop=True)
    best_model_name = results_df.loc[0, "model"]
    best_pipeline_model = fitted_pipelines[best_model_name]

    print(f"\n[4/5] Model terbaik berdasarkan ROC-AUC: {best_model_name}")

    # Ekstrak Feature Importance (dari model tree terbaik: GBT/RF)
    tree_name = best_model_name if best_model_name in ("GBTClassifier", "RandomForest") else "GBTClassifier"
    tree_stage = fitted_pipelines[tree_name].stages[-1]
    idx_to_name = extract_feature_names(sample_transformed, "features")

    importances = tree_stage.featureImportances.toArray()
    fi_rows = []
    for idx, score in enumerate(importances):
        if score > 0:
            raw_name = idx_to_name.get(idx, f"feature_{idx}")
            clean_name = raw_name.replace("_imp", "").replace("_ohe", "")
            fi_rows.append({"feature": clean_name, "importance": round(float(score), 6)})

    fi_df = (
        pd.DataFrame(fi_rows)
        .sort_values(by="importance", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    fi_df.insert(0, "rank", range(1, len(fi_df) + 1))

    # ------------------------------------------------------------------
    # 5. Simpan Metrik ke Gold Layer (CSV) & Model Terbaik ke HDFS
    # ------------------------------------------------------------------
    print("\n[5/5] Menyimpan hasil evaluasi ke data/gold/ & model terbaik ke HDFS...")
    results_df.to_csv(gold_dir / "ml_model_comparison.csv", index=False)
    pd.DataFrame(cm_results).to_csv(gold_dir / "ml_confusion_matrices.csv", index=False)
    fi_df.to_csv(gold_dir / "ml_feature_importance_top15.csv", index=False)

    best_pipeline_model.write().overwrite().save(hdfs_model_out)

    print("\n--- RINGKASAN PERBANDINGAN MODEL SPARK MLLIB ---")
    print(results_df.to_string(index=False))

    print(f"\n--- TOP 10 FITUR PALING BERPENGARUH ({tree_name}) ---")
    print(fi_df.head(10).to_string(index=False))

    print(f"\nModel terbaik tersimpan di HDFS: {hdfs_model_out}")
    print(f"=== TAHAP 5 SELESAI DALAM {time.time() - t_start:.2f} DETIK ===")
    spark.stop()


if __name__ == "__main__":
    main()