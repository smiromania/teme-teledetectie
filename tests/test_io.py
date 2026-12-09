import importlib
from pathlib import Path

import tdt.io


def test_data_dir_defaults_to_repo(monkeypatch):
    # Given
    monkeypatch.delenv("TDT_DATA", raising=False)
    # When
    mod = importlib.reload(tdt.io)
    # Then
    assert mod.DATA == Path(tdt.io.__file__).resolve().parents[2] / "data"


def test_data_dir_can_be_overridden(monkeypatch, tmp_path):
    # Given
    monkeypatch.setenv("TDT_DATA", str(tmp_path))
    # When
    mod = importlib.reload(tdt.io)
    # Then
    assert mod.DATA == tmp_path
    monkeypatch.delenv("TDT_DATA")
    importlib.reload(tdt.io)
