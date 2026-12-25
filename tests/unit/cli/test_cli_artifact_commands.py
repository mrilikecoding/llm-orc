"""``llm-orc artifacts list`` and ``show``, over saved records."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from llm_orc.cli import cli
from tests.unit.services.handlers.saved_runs import FIRST, SECOND, save


@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LLM_ORC_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    return tmp_path / "state" / "artifacts"


def _cli(*arguments: str) -> Result:
    return CliRunner().invoke(cli, ["artifacts", *arguments])


def test_list_counts_each_ensembles_runs(artifacts: Path) -> None:
    for run in (f"grp/nested/{FIRST}", f"grp/nested/{SECOND}", f"top/{FIRST}"):
        save(artifacts, run)

    listed = _cli("list")

    assert listed.exit_code == 0, listed.output
    assert f"grp/nested: 2 executions, latest: {SECOND}" in listed.output
    assert f"top: 1 execution, latest: {FIRST}" in listed.output


def test_list_with_nothing_saved_says_so(artifacts: Path) -> None:
    listed = _cli("list")

    assert listed.exit_code == 0, listed.output
    assert "No artifacts found" in listed.output


def test_show_prints_the_run_and_each_agent(artifacts: Path) -> None:
    started = datetime.datetime(2026, 1, 1, 10, 0, 5).astimezone()
    record = {
        "status": "completed_with_errors",
        "metadata": {"started_at": started.timestamp(), "duration": "2.50s"},
        "results": {
            "said": {"status": "success", "response": "x" * 300},
            "listed": {"status": "success", "response": ["é", {"n": 1}]},
            "broke": {"status": "failed", "error": "Timeout"},
            "left": {"status": "skipped", "response": None},
        },
    }
    save(artifacts, f"grp/nested/{FIRST}", record)

    shown = _cli("show", f"grp/nested/{FIRST}/")

    assert shown.exit_code == 0, shown.output
    assert shown.output.splitlines()[:5] == [
        "Ensemble: grp/nested",
        f"Run: grp/nested/{FIRST}",
        f"Executed: {started:%Y-%m-%d %H:%M:%S %z}",
        "Status: completed_with_errors",
        "Duration: 2.50s",
    ]
    assert f"  said: success\n    {'x' * 300}\n" in shown.output
    assert '"é"' in shown.output
    assert '"n": 1' in shown.output
    assert "  broke: failed\n    Error: Timeout\n" in shown.output
    assert shown.output.endswith("  left: skipped\n")


def test_show_leaves_out_what_the_record_does_not_hold(artifacts: Path) -> None:
    save(artifacts, "top/abc123", {"results": {}})

    shown = _cli("show", "top", "--execution", "abc123")

    assert shown.exit_code == 0, shown.output
    assert shown.output.splitlines() == ["Ensemble: top", "Run: top/abc123"]


def test_show_takes_latest_for_a_run(artifacts: Path) -> None:
    save(artifacts, f"top/{FIRST}")
    save(artifacts, f"top/{SECOND}")

    shown = _cli("show", "top/", "--execution", "latest", "--format", "json")

    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.output)["artifact_id"] == f"top/{SECOND}"


@pytest.mark.parametrize("name", ["missing", "./top", "", "top/latest"])
def test_show_refuses_in_the_services_words(artifacts: Path, name: str) -> None:
    save(artifacts, f"top/{FIRST}")
    (artifacts / "top" / "latest").symlink_to(FIRST)

    shown = _cli("show", name)

    assert shown.exit_code == 1, shown.output
    assert shown.output.startswith("Error: ")
