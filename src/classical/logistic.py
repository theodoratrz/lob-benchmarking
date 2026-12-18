"""Multinomial logistic regression (Spark MLlib, L-BFGS) on the 144 features."""
from __future__ import annotations

from src import fi2010
from src.classical import common
from src.utils import build_spark, stop_spark


def fit_predict(cfg: dict, params: dict, horizon: int, seed: int, out_dir: str) -> dict:
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.feature import VectorAssembler

    label = fi2010.label_col(horizon)
    spark = build_spark(cfg)
    try:
        train, test = common.spark_splits(cfg, spark, label)
        y_train = common.spark_label_array(train, label)
        weights = common.class_weights(y_train)
        train = common.add_weight_column(train, label, weights)
        model = LogisticRegression(
            featuresCol="features", labelCol=label, weightCol="weight",
            maxIter=params["max_iter"], regParam=params["reg_param"],
            elasticNetParam=params["elastic_net_param"],
        )
        fitted = Pipeline(stages=[VectorAssembler(inputCols=fi2010.feature_cols(), outputCol="features"),
                                  model]).fit(train)
        pred = common.to_sorted_pandas(fitted.transform(test).select(common.KEYS + [label, "prediction"]))
    finally:
        stop_spark(spark)
    return {"keys": pred[common.KEYS], "y_true": pred[label].to_numpy(),
            "y_pred": pred["prediction"].to_numpy().astype(int),
            "info": {"class_weights": weights, "n_train": int(len(y_train))}}
