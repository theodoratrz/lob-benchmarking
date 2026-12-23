"""
An existing run folder is skipped only if its record names this commit and
this config; any other folder is refused (exit 4) and left untouched.
"""
import json
import os
import sys

import pytest

from src.repro import environment
from src.run import EXIT_FOLDER_MISMATCH, RUN_START, RunFolderMismatch, check_run_folder, main

COMMIT, CONFIG = "a" * 40, "c" * 64


def write(path, name, obj):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, name), "w") as f:
        json.dump(obj, f)


def metrics(commit, config):
    return {"macro_f1": 0.5, "config_sha256": config, "environment": {"git_commit": commit}}


def test_absent_or_empty_folder_is_new(tmp_path):
    assert check_run_folder(str(tmp_path / "absent"), COMMIT, CONFIG) == "new"
    (tmp_path / "empty").mkdir()
    assert check_run_folder(str(tmp_path / "empty"), COMMIT, CONFIG) == "new"


def test_finished_run_at_this_commit_and_config_is_skipped(tmp_path):
    write(tmp_path, "metrics.json", metrics(COMMIT, CONFIG))
    assert check_run_folder(str(tmp_path), COMMIT, CONFIG) == "finished"


@pytest.mark.parametrize("commit, config", [("b" * 40, CONFIG), (COMMIT, "d" * 64), (None, None)])
def test_finished_run_at_another_commit_or_config_is_refused(tmp_path, commit, config):
    write(tmp_path, "metrics.json", metrics(commit, config))
    with pytest.raises(RunFolderMismatch, match=str(tmp_path)):
        check_run_folder(str(tmp_path), COMMIT, CONFIG)


def test_aborted_run_is_checked_by_its_run_key(tmp_path):
    write(tmp_path, "aborted.json", {"run_key": {"git_commit": COMMIT, "config_sha256": CONFIG}})
    assert check_run_folder(str(tmp_path), COMMIT, CONFIG) == "aborted"
    write(tmp_path, "aborted.json", {"run_key": {"git_commit": "b" * 40, "config_sha256": CONFIG}})
    with pytest.raises(RunFolderMismatch, match=str(tmp_path)):
        check_run_folder(str(tmp_path), COMMIT, CONFIG)
    write(tmp_path, "aborted.json", {"epoch": 10})          # no record of the commit
    with pytest.raises(RunFolderMismatch):
        check_run_folder(str(tmp_path), COMMIT, CONFIG)


def test_started_run_is_checked_by_run_start(tmp_path):
    write(tmp_path, RUN_START, {"git_commit": COMMIT, "config_sha256": CONFIG})
    assert check_run_folder(str(tmp_path), COMMIT, CONFIG) == "started"
    write(tmp_path, RUN_START, {"git_commit": COMMIT, "config_sha256": "d" * 64})
    with pytest.raises(RunFolderMismatch):
        check_run_folder(str(tmp_path), COMMIT, CONFIG)


def test_folder_without_a_record_is_refused(tmp_path):
    # As left by older code: a saved state and a log, nothing naming the commit.
    (tmp_path / "resume_state.pt").write_bytes(b"x")
    (tmp_path / "run.log").write_text("device=cuda horizon=5 seed=2\n")
    with pytest.raises(RunFolderMismatch, match="no record"):
        check_run_folder(str(tmp_path), COMMIT, CONFIG)


def test_main_refuses_and_leaves_the_folder_untouched(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("anything: 1\n")
    out = tmp_path / "run"
    write(out, "metrics.json", metrics("b" * 40, "d" * 64))
    before = {p: (out / p).read_bytes() for p in os.listdir(out)}
    monkeypatch.setattr(sys, "argv", ["src.run", "--config", str(config), "--model", "deeplob",
                                      "--horizon", "5", "--seed", "1", "--out", str(out)])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == EXIT_FOLDER_MISMATCH
    assert str(out) in capsys.readouterr().err
    assert {p: (out / p).read_bytes() for p in os.listdir(out)} == before     # no run.log, nothing rewritten


def test_environment_lists_modified_files():
    env = environment()
    assert isinstance(env["git_status"], list)
    assert env["git_dirty"] == bool(env["git_status"])
