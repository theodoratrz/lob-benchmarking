"""Ingest: stock boundaries from DecPre twins; our z-score normalisation and its check."""
import numpy as np
import pytest

from src import fi2010
from tests.conftest import make_raw


def _write(path, raw):
    np.savetxt(path, raw, fmt="%.7e")


def test_boundaries_come_from_the_decpre_twin(tmp_path):
    pytest.importorskip("pyspark")
    from src.pipeline.ingest import boundaries_from_twin

    dec = make_raw(seg_sizes=(30, 40, 50, 60, 70))
    z = dec.copy()
    z[:fi2010.N_FEATURES] = (dec[:fi2010.N_FEATURES] - 1.0) * 3.0     # z-scored prices are not comparable in relative terms
    _write(tmp_path / "Train_Dst_NoAuction_DecPre_CF_7.txt", dec)
    twin, starts = boundaries_from_twin(str(tmp_path), "Train_Dst_NoAuction_ZScore_CF_7.txt", z, "DecPre")
    assert twin == "Train_Dst_NoAuction_DecPre_CF_7.txt"
    np.testing.assert_array_equal(starts, [0, 30, 70, 120, 180])


def test_twin_with_other_labels_or_shape_is_rejected(tmp_path):
    pytest.importorskip("pyspark")
    from src.pipeline.ingest import boundaries_from_twin

    dec = make_raw(seg_sizes=(30, 40, 50, 60, 70))
    _write(tmp_path / "Train_Dst_NoAuction_DecPre_CF_7.txt", dec)
    other = dec.copy()
    other[fi2010.N_FEATURES, 0] = 3.0 if dec[fi2010.N_FEATURES, 0] != 3.0 else 1.0
    with pytest.raises(ValueError, match="labels"):
        boundaries_from_twin(str(tmp_path), "Train_Dst_NoAuction_ZScore_CF_7.txt", other, "DecPre")
    with pytest.raises(ValueError, match="shape"):
        boundaries_from_twin(str(tmp_path), "Train_Dst_NoAuction_ZScore_CF_7.txt", dec[:, :-1], "DecPre")
    with pytest.raises(FileNotFoundError):
        boundaries_from_twin(str(tmp_path), "Test_Dst_NoAuction_ZScore_CF_8.txt", dec, "DecPre")


def test_normalise_checks_against_published_files(tmp_path):
    pytest.importorskip("pyspark")
    from src.pipeline.ingest import normalise

    train = make_raw(seg_sizes=(30, 40, 50, 60, 70))
    test = make_raw(seg_sizes=(10, 10, 10, 10, 10), seed=1)
    mean, sd = fi2010.zscore_stats([train])
    _write(tmp_path / "Train_Dst_NoAuction_ZScore_CF_7.txt", fi2010.apply_zscore(train, mean, sd))
    cfg = {"data": {"raw_dir": str(tmp_path), "normalisation": {
        "method": "zscore", "stats_from": ["Train_Dst_NoAuction_DecPre_CF_7.txt"],
        "check_against": {"Train_Dst_NoAuction_DecPre_CF_7.txt": "Train_Dst_NoAuction_ZScore_CF_7.txt"},
        "check_tolerance": 1e-5}}}
    raws = {"Train_Dst_NoAuction_DecPre_CF_7.txt": train, "Test_Dst_NoAuction_DecPre_CF_7.txt": test}
    out, record = normalise(cfg, raws)
    expected = (test[:fi2010.N_FEATURES] - mean[:, None]) / np.where(sd == 0, 1, sd)[:, None]
    np.testing.assert_allclose(out["Test_Dst_NoAuction_DecPre_CF_7.txt"][:fi2010.N_FEATURES], expected)
    assert record["checks"][0]["max_abs_difference"] < 1e-5 and record["stats_rows"] == train.shape[1]

    # Statistics from the wrong data: the check against the published file fails.
    cfg["data"]["normalisation"]["stats_from"] = ["Test_Dst_NoAuction_DecPre_CF_7.txt"]
    with pytest.raises(ValueError, match="differs from"):
        normalise(cfg, raws)
