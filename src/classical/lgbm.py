"""Gradient-boosted trees (LightGBM) on the 144 features; data via Spark, model in-process."""
from __future__ import annotations

from src import fi2010
from src.classical import common
from src.utils import build_spark, stop_spark


def fit_predict(cfg: dict, params: dict, horizon: int, seed: int, out_dir: str) -> dict:
    from lightgbm import LGBMClassifier

    label = fi2010.label_col(horizon)
    cols = fi2010.feature_cols()
    spark = build_spark(cfg)
    try:
        train_sdf, test_sdf = common.spark_splits(cfg, spark, label)
        train = common.to_sorted_pandas(train_sdf)
        test = common.to_sorted_pandas(test_sdf)
    finally:
        stop_spark(spark)

    y_train = train[label].to_numpy()
    weights = common.class_weights(y_train)
    model = LGBMClassifier(
        objective="multiclass", num_class=3,
        n_estimators=params["n_estimators"], max_depth=params["max_depth"],
        learning_rate=params["learning_rate"], num_leaves=params["num_leaves"],
        feature_fraction=params["feature_fraction"], bagging_fraction=params["bagging_fraction"],
        bagging_freq=params["bagging_freq"],
        # Reproducibility: fixed seed (also derives bagging/feature seeds),
        # deterministic mode, row-wise histograms, fixed thread count.
        random_state=seed, deterministic=True, force_row_wise=True,
        n_jobs=cfg["runtime"]["threads"], verbosity=-1,
    )
    model.fit(train[cols].to_numpy(), y_train, sample_weight=train[label].map(weights).to_numpy())
    y_pred = model.predict(test[cols].to_numpy())
    return {"keys": test[common.KEYS], "y_true": test[label].to_numpy(), "y_pred": y_pred.astype(int),
            "info": {"class_weights": weights, "n_train": int(len(y_train))}}
