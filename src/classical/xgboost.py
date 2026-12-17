import sys
sys.path.append(".")
from src.utils import load_config, build_spark
from src.fi2010 import HORIZONS, feature_cols, label_cols
from src.fi2010 import label_col as label_col_for
from src.evaluation.plots import plot_f1_by_horizon
from typing import Tuple
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from xgboost.spark import SparkXGBClassifier
from pyspark.ml import Pipeline


def load_data(cfg: dict, spark: SparkSession) -> Tuple:
    sdf = spark.read.parquet(cfg["data"]["processed_dir"] + "/fi2010")
    train_df = sdf.filter(F.col("split") == "train")
    test_df  = sdf.filter(F.col("split") == "test")
    return train_df, test_df


def build_assembler(feature_cols: list[str]) -> VectorAssembler:
    return VectorAssembler(inputCols=feature_cols, outputCol="features")


def add_class_weights(train_df, label_col: str):
    """Inverse-frequency sample weights for imbalanced LOB labels (0/1/2)."""
    class_counts = train_df.groupBy(label_col).count().collect()
    total_count  = sum(row["count"] for row in class_counts)
    class_weights = {
        row[label_col]: total_count / (len(class_counts) * row["count"])
        for row in class_counts
    }
    train_df = train_df.withColumn(
        "weight",
        F.when(F.col(label_col) == 0, class_weights[0])
         .when(F.col(label_col) == 1, class_weights[1])
         .otherwise(class_weights[2])
    )
    return train_df


def build_model(label_col: str, cfg: dict) -> SparkXGBClassifier:
    xgb_cfg = cfg["classical"]["xgboost"]
    model = SparkXGBClassifier(
        features_col="features",
        label_col=label_col,
        weight_col="weight",
        num_class=3,
        n_estimators=xgb_cfg["n_estimators"],
        max_depth=xgb_cfg["max_depth"],
        learning_rate=xgb_cfg["learning_rate"],
        subsample=xgb_cfg["subsample"],
        colsample_bytree=xgb_cfg["colsample_bytree"],
        use_gpu=xgb_cfg.get("use_gpu", False),
    )
    return model


def build_pipeline(assembler: VectorAssembler, model: SparkXGBClassifier) -> Pipeline:
    return Pipeline(stages=[assembler, model])


def evaluate_model(predictions, label_col: str) -> dict:
    evaluator = MulticlassClassificationEvaluator(
        labelCol=label_col,
        predictionCol="prediction",
        metricName="fMeasureByLabel",
    )
    results = {}
    for class_label in [0, 1, 2]:
        f1 = evaluator.setMetricLabel(class_label).evaluate(predictions)
        results[class_label] = round(f1, 4)
        print(f"  F1 class {class_label}: {f1:.4f}")
    return results


if __name__ == "__main__":
    cfg       = load_config("configs/pipeline.yaml")
    model_cfg = load_config("configs/models.yaml")
    spark     = build_spark(cfg)

    train_df, test_df = load_data(cfg, spark)

    results = {}
    for k in HORIZONS:
        label_col      = label_col_for(k)
        train_weighted = add_class_weights(train_df, label_col=label_col)
        assembler      = build_assembler(feature_cols())
        model          = build_model(label_col=label_col, cfg=model_cfg)
        pipeline       = build_pipeline(assembler, model)
        predictions    = pipeline.fit(train_weighted).transform(test_df)
        print(f"\n── k={k} ──")
        results[k] = evaluate_model(predictions, label_col=label_col)

    plot_f1_by_horizon(results, "XGBoost_F1_by_Horizon")
    spark.stop()