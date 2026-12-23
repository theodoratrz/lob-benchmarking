"""
Deep runs: per-epoch state, resume after an interruption, and the abort rule.

On the committed sample, DeepLOB with the paper's training setup on a short
window. A run interrupted after epoch 2 and resumed must give exactly what an
uninterrupted run gives (history, best epoch, test predictions, weights).
"""
import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import torch
import yaml

from tests.conftest import ROOT

pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("resume")
    with open(os.path.join(ROOT, "configs", "smoke.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["raw_dir"] = os.path.join(ROOT, cfg["data"]["raw_dir"])
    cfg["data"]["processed_dir"] = str(tmp / "processed")
    # Four epochs, no early stop; two DataLoader workers, as on Colab.
    cfg["models"]["deeplob"]["params"].update(epochs=4, patience=10, num_workers=2)
    path = tmp / "resume.yaml"
    path.write_text(yaml.safe_dump(cfg))
    proc = subprocess.run([sys.executable, "-m", "src.pipeline.ingest", "--config", str(path)],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return str(path)


def _run(config, out, **kw):
    from src.run import run
    return run(config, "deeplob", 1, 0, str(out), **kw)


def _strip(history):
    return [{k: v for k, v in row.items() if k != "seconds"} for row in history]


def test_resumed_run_equals_uninterrupted_run(config, tmp_path):
    full = _run(config, tmp_path / "full")

    with pytest.raises(KeyboardInterrupt):
        _run(config, tmp_path / "resumed", _interrupt_after_epoch=2)
    assert not (tmp_path / "resumed" / "metrics.json").exists()
    with open(tmp_path / "resumed" / "epochs.jsonl") as f:
        assert [json.loads(line)["epoch"] for line in f] == [1, 2]
    resumed = _run(config, tmp_path / "resumed")

    assert resumed["info"]["resumed"] and not full["info"]["resumed"]
    assert _strip(resumed["info"]["history"]) == _strip(full["info"]["history"])
    assert resumed["info"]["best_epoch"] == full["info"]["best_epoch"]
    assert resumed["macro_f1"] == full["macro_f1"]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "full" / "predictions.parquet"),
                                  pd.read_parquet(tmp_path / "resumed" / "predictions.parquet"))
    a = torch.load(tmp_path / "full" / "checkpoint.pt")
    b = torch.load(tmp_path / "resumed" / "checkpoint.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    # Every epoch is logged with the validation predicted-class counts.
    rows = [json.loads(line) for line in open(tmp_path / "resumed" / "epochs.jsonl")]
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4]
    assert all(len(r["val_pred_counts"]) == 3 and r["seconds"] > 0 for r in rows)


def test_state_from_another_run_is_refused(config, tmp_path):
    from src.run import run

    with pytest.raises(KeyboardInterrupt):
        _run(config, tmp_path / "x", _interrupt_after_epoch=1)
    with pytest.raises(RuntimeError, match="different run"):
        run(config, "deeplob", 1, 1, str(tmp_path / "x"))            # another seed


def test_abort_rule_stops_a_single_class_run(config, tmp_path, monkeypatch):
    import numpy as np

    from src.deep import train
    from src.run import EXIT_ABORTED, main

    real_predict = train.predict

    def one_class(model, loader, criterion, device):
        loss, y_true, y_pred = real_predict(model, loader, criterion, device)
        return loss, y_true, np.ones_like(y_pred)

    monkeypatch.setattr(train, "predict", one_class)
    out = tmp_path / "aborted"
    monkeypatch.setattr(sys, "argv", ["src.run", "--config", config, "--model", "deeplob", "--horizon", "1",
                                      "--seed", "0", "--out", str(out), "--abort-if-single-class-after", "2"])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == EXIT_ABORTED
    info = json.load(open(out / "aborted.json"))
    assert info["epoch"] == 2 and info["test_split_used"] is False
    assert info["val_pred_counts"][1] > 0 and info["val_pred_counts"][0] == info["val_pred_counts"][2] == 0
    assert not (out / "metrics.json").exists() and not (out / "predictions.parquet").exists()
    assert "abort rule" in open(out / "run.log").read()
    # The record names the commit and config, and lists modified files.
    start = json.load(open(out / "run_start.json"))
    assert info["run_key"]["git_commit"] == start["git_commit"] and start["git_commit"]
    assert info["run_key"]["config_sha256"] == start["config_sha256"]
    assert isinstance(info["environment"]["git_status"], list)
    # Running it again: an outcome, not rerun; nothing is rewritten.
    before = {p: (out / p).read_bytes() for p in os.listdir(out)}
    main()
    assert {p: (out / p).read_bytes() for p in os.listdir(out)} == before


def test_last_partial_batch_kept_for_deeplob_only(config):
    import math

    from src.deep.dataset import make_loaders
    cfg = yaml.safe_load(open(config))
    for model, kept in (("deeplob", True), ("cnn_lstm", False)):
        params = cfg["models"][model]["params"]
        train, _, _ = make_loaders(cfg, params, 1, "time_first", 0)
        n, b = len(train.dataset), params["batch_size"]
        assert n % b, "the sample must leave a partial batch for this test"
        assert len(train) == (math.ceil(n / b) if kept else n // b)
        assert sum(len(y) for _, y in train) == (n if kept else n // b * b)
