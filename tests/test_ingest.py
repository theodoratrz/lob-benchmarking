"""Ingest takes stock boundaries for z-score files from their DecPre twins."""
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
