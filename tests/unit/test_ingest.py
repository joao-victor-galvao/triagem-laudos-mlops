import sys
import types
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from triage.data import ingest


def test_download_skipped_when_file_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "indiana_reports.csv.zip").write_bytes(b"x")
    monkeypatch.setattr(ingest, "_download_from_kaggle", lambda _: pytest.fail("não deve baixar"))

    assert ingest.download_reports(tmp_path).name == "indiana_reports.csv.zip"


def test_download_calls_kaggle_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_download(raw_dir: Path) -> None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / "indiana_reports.csv").write_text("uid\n1\n", encoding="utf-8")

    monkeypatch.setattr(ingest, "_download_from_kaggle", fake_download)

    path = ingest.download_reports(tmp_path / "raw")

    assert path.name == "indiana_reports.csv"


def test_download_failure_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "_download_from_kaggle", lambda _: None)

    with pytest.raises(FileNotFoundError):
        ingest.download_reports(tmp_path)


def test_kaggle_api_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, str]] = []

    class FakeApi:
        def authenticate(self) -> None:
            calls.append(("auth", "", ""))

        def dataset_download_file(self, dataset: str, file_name: str, path: str) -> None:
            calls.append((dataset, file_name, path))

    for name in ("kaggle", "kaggle.api"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = types.ModuleType("kaggle.api.kaggle_api_extended")
    module.KaggleApi = FakeApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", module)

    ingest._download_from_kaggle(tmp_path / "raw")

    assert calls[0][0] == "auth"
    assert calls[1][:2] == ("raddar/chest-xrays-indiana-university", "indiana_reports.csv")


def test_load_reports_csv_and_zip(tmp_path: Path) -> None:
    frame = pd.DataFrame({"uid": [1, 2], "MeSH": ["normal", "Mass"]})
    csv_path = tmp_path / "indiana_reports.csv"
    frame.to_csv(csv_path, index=False)
    zip_path = tmp_path / "indiana_reports.csv.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(csv_path, "indiana_reports.csv")

    pd.testing.assert_frame_equal(ingest.load_reports(csv_path), frame)
    pd.testing.assert_frame_equal(ingest.load_reports(zip_path), frame)


def test_file_sha256(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(b"abc")

    assert ingest.file_sha256(path).startswith("ba7816bf8f01cfea")
