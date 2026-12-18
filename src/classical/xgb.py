"""Gradient-boosted trees (XGBoost via its Spark estimator) on the 144 features."""
from __future__ import annotations

from src import fi2010
from src.classical import common
from src.utils import build_spark, stop_spark


def fit_predict(cfg: dict, params: dict, horizon: int, seed: int, out_dir: str) -> dict:
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import VectorAssembler
    from xgboost.spark import SparkXGBClassifier

    label = fi2010.label_col(horizon)
    threads = cfg["runtime"]["threads"]
    # One XGBoost worker using `threads` CPU threads (XGBoost takes its thread
    # count from spark.task.cpus). hist on CPU is deterministic for fixed data,
    # seed and thread count.
    spark = build_spark(cfg, extra_conf={"spark.task.cpus": str(threads)})
    try:
        train, test = common.spark_splits(cfg, spark, label)
        y_train = common.spark_label_array(train, label)
        weights = common.class_weights(y_train)
        train = common.add_weight_column(train, label, weights)
        model = SparkXGBClassifier(
            features_col="features", label_col=label, weight_col="weight",
            num_workers=1, device="cpu", tree_method="hist", seed=seed,
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            learning_rate=params["learning_rate"], subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
        )
        fitted = Pipeline(stages=[VectorAssembler(inputCols=fi2010.feature_cols(), outputCol="features"),
                                  model]).fit(train)
        pred = common.to_sorted_pandas(fitted.transform(test).select(common.KEYS + [label, "prediction"]))
    finally:
        stop_spark(spark)
    return {"keys": pred[common.KEYS], "y_true": pred[label].to_numpy(),
            "y_pred": pred["prediction"].to_numpy().astype(int),
            "info": {"class_weights": weights, "n_train": int(len(y_train))}}
