"""``llm-orc artifacts list`` and ``show``, over saved records."""

from __future__ import annotations

import asyncio
import datetime
import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from llm_orc.cli import cli
from llm_orc.core.config.config_manager import ConfigurationManager
from llm_orc.core.execution.effects import EffectContext
from llm_orc.core.execution.executor_factory import ExecutorFactory
from llm_orc.services.orchestra_service import OrchestraService
from tests.unit.core.execution.effect_helpers import effect_ensemble, load
from tests.unit.services.handlers.saved_runs import (
    FIRST,
    SECOND,
    read_zone,
    save,
)

__all__ = ["read_zone"]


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


@pytest.mark.parametrize(
    ("saved", "printed"),
    [
        ("2026-03-04T05:06:07.500000-03:00", "2026-03-04 13:36:07 +0530"),
        ("2026-03-04T05:06:07.500000", "2026-03-04 05:06:07"),
    ],
    ids=["with an offset", "without an offset"],
)
def test_show_prints_a_zone_only_when_one_was_saved(
    artifacts: Path, read_zone: None, saved: str, printed: str
) -> None:
    save(artifacts, f"top/{FIRST}", {"timestamp": saved, "results": {}})

    shown = _cli("show", "top")

    assert shown.exit_code == 0, shown.output
    assert f"Executed: {printed}" in shown.output.splitlines()


def test_show_leaves_out_what_the_record_does_not_hold(artifacts: Path) -> None:
    save(artifacts, "top/abc123", {"results": {}})

    shown = _cli("show", "top", "--execution", "abc123")

    assert shown.exit_code == 0, shown.output
    assert shown.output.splitlines() == ["Ensemble: top", "Run: top/abc123"]


def test_show_opens_an_ensemble_named_like_a_run(artifacts: Path) -> None:
    save(artifacts, f"grp/{FIRST}/{SECOND}")

    shown = _cli("show", f"grp/{FIRST}/")

    assert shown.exit_code == 0, shown.output
    assert f"Run: grp/{FIRST}/{SECOND}" in shown.output.splitlines()


def test_show_of_a_damaged_runs_id_says_it_is_damaged(artifacts: Path) -> None:
    save(artifacts, f"top/{FIRST}", "{")
    save(artifacts, f"top/{SECOND}")

    shown = _cli("show", f"top/{FIRST}")

    assert shown.exit_code == 1, shown.output
    assert f"The record of top/{FIRST} is damaged" in shown.output


@pytest.mark.parametrize("run", [SECOND, "half"])
def test_show_names_the_id_it_does_not_find(artifacts: Path, run: str) -> None:
    save(artifacts, f"top/{FIRST}")
    save(artifacts, "top/half", False)

    shown = _cli("show", f"top/{run}")

    assert shown.exit_code == 1, shown.output
    assert f"top/{run}" in shown.output


def test_show_takes_latest_for_a_run(artifacts: Path) -> None:
    save(artifacts, f"top/{FIRST}")
    save(artifacts, f"top/{SECOND}")

    shown = _cli("show", "top/", "--execution", "latest", "--format", "json")

    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.output)["artifact_id"] == f"top/{SECOND}"


def test_a_suspended_run_lists_opens_and_prints_as_suspended(
    artifacts: Path,
) -> None:
    """A script-only run waiting on a client's command, saved by the executor."""
    executor = ExecutorFactory.create_root_executor()
    executor.attach_effect_context(
        EffectContext(ledger={}, turn_salt="turn-1", nonce="0123456789ab")
    )
    asyncio.run(executor.execute(load(effect_ensemble()), "go"))
    service = OrchestraService(config_manager=ConfigurationManager(provision=False))

    [row] = asyncio.run(service.list_artifact_runs("effect-test"))["runs"]
    opened = asyncio.run(service.open_artifact(row["artifact_id"]))
    shown = _cli("show", row["artifact_id"])

    assert row["status"] == "suspended"
    assert opened["status"] == "suspended"
    assert shown.exit_code == 0, shown.output
    assert "Status: suspended" in shown.output.splitlines()
    assert "  run: suspended" in shown.output.splitlines()


@pytest.mark.parametrize("name", ["missing", "./top", "", "top/latest"])
def test_show_refuses_in_the_services_words(artifacts: Path, name: str) -> None:
    save(artifacts, f"top/{FIRST}")
    (artifacts / "top" / "latest").symlink_to(FIRST)

    shown = _cli("show", name)

    assert shown.exit_code == 1, shown.output
    assert shown.output.startswith("Error: ")
