"""The report refuses runs made on other data than the current store."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from src import report


def _fake_run(root, model, h, seed, manifest_sha):
    d = os.path.join(root, "runs", model, f"h{h}", f"seed{seed}")
    os.makedirs(d)
    y = np.array([0, 1, 2, 1, 0, 2], dtype=np.int8)
    pd.DataFrame({"file": "Test_Dst_NoAuction_DecPre_CF_8.txt", "stock": 0, "row": np.arange(6), "y_true": y, "y_pred": y}).to_parquet(
        os.path.join(d, "predictions.parquet"))
    metrics = {"model": model, "horizon_events": h, "seed": seed, "f1": {"down": 1.0, "stationary": 1.0, "up": 1.0},
               "accuracy": 1.0, "n_test": 6, "info": {}, "data_manifest_sha256": manifest_sha,
               "environment": {"processor": "cpu", "git_commit": "x", "git_dirty": False}}
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump(metrics, f)
    return d


def test_runs_on_the_current_store_are_accepted(tmp_path):
    _fake_run(tmp_path, "logistic", 1, 0, "abc")
    assert len(report.load_runs(str(tmp_path), manifest_sha256="abc")) == 1


def test_runs_on_other_data_stop_the_report(tmp_path):
    _fake_run(tmp_path, "logistic", 1, 0, "abc")
    stale = _fake_run(tmp_path, "xgboost", 1, 0, "old")
    with pytest.raises(ValueError, match="different data") as e:
        report.load_runs(str(tmp_path), manifest_sha256="abc")
    assert stale in str(e.value)


def test_macro_f1_per_test_day(tmp_path):
    _fake_run(tmp_path, "logistic", 1, 0, "abc")
    runs = report.load_runs(str(tmp_path), manifest_sha256="abc")
    assert runs.loc[0, "macro_f1_day9"] == 1.0 and "macro_f1_day8" not in runs
    table = report.markdown_by_day(report.summarise_by_day(runs))
    assert "day 9" in table and "1.000" in table
