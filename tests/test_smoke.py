"""
Smoke and determinism tests on the committed real-data sample.

Each model runs in its own process (as in the workflow): twice with the same
seed, which must give identical predictions and metrics, and once with
another seed, which must change the result for models that use randomness.
"""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from tests.conftest import ROOT

pytestmark = pytest.mark.smoke

MODELS = ["logistic", "xgboost", "lightgbm", "cnn_lstm", "deeplob_inspired"]
STOCHASTIC = {"xgboost", "lightgbm", "cnn_lstm", "deeplob_inspired"}
VOLATILE = {"train_seconds", "environment"}   # timings and timestamps differ by design


@pytest.fixture(scope="module")
def smoke_config(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    with open(os.path.join(ROOT, "configs", "smoke.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["raw_dir"] = os.path.join(ROOT, cfg["data"]["raw_dir"])
    cfg["data"]["processed_dir"] = str(tmp / "processed")
    path = tmp / "smoke.yaml"
    path.write_text(yaml.safe_dump(cfg))
    _run([sys.executable, "-m", "src.pipeline.ingest", "--config", str(path)])
    return str(path), tmp


def _run(cmd):
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, f"{' '.join(cmd)} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"


def _train(config, out, model, seed, horizon=1):
    _run([sys.executable, "-m", "src.run", "--config", config, "--model", model,
          "--horizon", str(horizon), "--seed", str(seed), "--out", str(out)])
    with open(out / "metrics.json") as f:
        metrics = json.load(f)
    return pd.read_parquet(out / "predictions.parquet"), metrics


def _stable(metrics):
    m = {k: v for k, v in metrics.items() if k not in VOLATILE}
    for row in m.get("info", {}).get("history", []):
        row.pop("seconds", None)
    return m


@pytest.mark.parametrize("model", MODELS)
def test_same_seed_gives_identical_results(smoke_config, model):
    config, tmp = smoke_config
    pred_a, met_a = _train(config, tmp / model / "a", model, seed=0)
    pred_b, met_b = _train(config, tmp / model / "b", model, seed=0)

    assert len(pred_a) > 0 and set(pred_a.columns) == {"file", "stock", "row", "y_true", "y_pred"}
    pd.testing.assert_frame_equal(pred_a, pred_b)
    assert _stable(met_a) == _stable(met_b)
    assert 0.0 <= met_a["macro_f1"] <= 1.0
    assert met_a["environment"]["python"] and met_a["environment"]["libraries"]["pyspark"]

    if model in STOCHASTIC:
        pred_c, met_c = _train(config, tmp / model / "c", model, seed=1)
        if "history" in met_a["info"]:
            # Tiny deep models can collapse to one class whatever the seed, so
            # compare training losses, which depend on initialisation and shuffling.
            assert met_a["info"]["history"][0]["train_loss"] != met_c["info"]["history"][0]["train_loss"], \
                "seed has no effect"
        else:
            assert not pred_a["y_pred"].equals(pred_c["y_pred"]), "seed has no effect"
