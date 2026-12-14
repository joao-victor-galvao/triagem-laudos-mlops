from pathlib import Path

import pandas as pd
import pytest

from triage.analysis import cli
from triage.config import REVIEW_FILENAME, REVIEW_REASONS, REVIEW_VERDICTS, Settings


def test_parser_lists_every_command() -> None:
    parser = cli.build_parser()
    for command in (
        *cli.ALL_STEPS,
        "all",
        "download-llm-labels",
        "review-sample",
        "review-summary",
    ):
        assert parser.parse_args([command]).command == command
    assert parser.parse_args(["review-assemble", "--verdicts", "x.csv"]).verdicts == "x.csv"


def test_review_flow_never_writes_report_text(
    analysis_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: analysis_settings)
    assert cli.main(["review-sample"]) == 0
    printed = capsys.readouterr().out
    assert "FINDINGS:" in printed  # o texto só vai para a tela

    raw = cli.load_raw(analysis_settings)
    sample = cli.sample_cases(cli._merged(analysis_settings, raw), analysis_settings.seed)
    verdicts = pd.DataFrame(
        {
            "report_id": sample["uid"],
            "verdict": [REVIEW_VERDICTS[i % 3] for i in range(len(sample))],
            "reason_code": REVIEW_REASONS[0],
        }
    )
    path = tmp_path / "verdicts.csv"
    verdicts.to_csv(path, index=False)
    assert cli.main(["review-assemble", "--verdicts", str(path)]) == 0
    assert cli.main(["review-summary"]) == 0

    out = analysis_settings.reports_dir / "dataset"
    written = (out / REVIEW_FILENAME).read_text(encoding="utf-8")
    assert "pneumothorax with pleural effusion" not in written.lower()
    assert (out / "manual_review_summary.json").is_file()


def test_help_renders_without_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["--help"])
    assert exit_info.value.code == 0
    assert "learning-curve" in capsys.readouterr().out
