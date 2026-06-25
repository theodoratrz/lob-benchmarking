import sys
sys.path.append(".")
from src.utils import load_config, build_spark, all_feature_cols
from src.evaluation.plots import plot_f1_by_horizon
from typing import Tuple
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier


def load_data(cfg: dict, spark: SparkSession) -> Tuple:
    sdf = spark.read.parquet(cfg["data"]["processed_dir"] + "/classical")
    train_df = sdf.filter(F.col("split") == "train")
    test_df  = sdf.filter(F.col("split") == "test")
    return train_df, test_df


def compute_class_weights(y: np.ndarray) -> np.ndarray:
    """Inverse-frequency sample weights for imbalanced LOB labels (0/1/2)."""
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    weight_map = {c: total / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    return np.array([weight_map[label] for label in y])


def build_model(cfg: dict) -> LGBMClassifier:
    lgbm_cfg = cfg["classical"]["lightgbm"]
    return LGBMClassifier(
        objective="multiclass",
        num_class=3,
        metric="multi_logloss",
        n_estimators=lgbm_cfg["n_estimators"],
        max_depth=lgbm_cfg["max_depth"],
        learning_rate=lgbm_cfg["learning_rate"],
        num_leaves=lgbm_cfg["num_leaves"],
        feature_fraction=lgbm_cfg["feature_fraction"],
        bagging_fraction=lgbm_cfg["bagging_fraction"],
        bagging_freq=lgbm_cfg.get("bagging_freq", 5),
        verbosity=-1,
        n_jobs=-1,
    )


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    results = {}
    for class_label in [0, 1, 2]:
        f1 = f1_score(y_true, y_pred, labels=[class_label], average="macro")
        results[class_label] = round(f1, 4)
        print(f"  F1 class {class_label}: {f1:.4f}")
    return results


if __name__ == "__main__":
    cfg       = load_config("configs/pipeline.yaml")
    model_cfg = load_config("configs/models.yaml")
    spark     = build_spark(cfg)

    train_sdf, test_sdf = load_data(cfg, spark)
    feature_cols = all_feature_cols(n_levels=10, n_engineered=104)

    # Convert to pandas once — reused across all horizons
    print("Converting to pandas...")
    train_pdf = train_sdf.select(feature_cols + ["label_k1", "label_k3", "label_k5", "label_k10"]).toPandas()
    test_pdf  = test_sdf.select(feature_cols + ["label_k1", "label_k3", "label_k5", "label_k10"]).toPandas()
    spark.stop()

    X_train = train_pdf[feature_cols].values
    X_test  = test_pdf[feature_cols].values

    results = {}
    for k in [1, 3, 5, 10]:
        label_col = f"label_k{k}"
        y_train   = train_pdf[label_col].values
        y_test    = test_pdf[label_col].values
        weights   = compute_class_weights(y_train)

        print(f"\n── k={k} ──")
        model = build_model(model_cfg)
        model.fit(X_train, y_train, sample_weight=weights)
        y_pred = model.predict(X_test)
        results[k] = evaluate_model(y_test, y_pred)

    plot_f1_by_horizon(results, "LightGBM_F1_by_Horizon")