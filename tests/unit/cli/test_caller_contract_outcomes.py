"""Outcome pins for the caller contract (fail-closed-composition, Doctrine
11): drive the REAL `llm-orc invoke` CLI command end to end — a real
executor running real script agents, through Click's own command
dispatch — for a clean run, a failed-terminal run, a when:-skip-only
run, and a run with a ``validation:`` block that is read back. No mocked
executor or service: these pin what a shell script actually sees (exit
code, parsed stdout), not an internal call shape.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from llm_orc.cli import cli


def _write_ensemble(
    tmp_path: Path, filename: str, agents: list[dict[str, object]]
) -> None:
    import yaml

    (tmp_path / filename).write_text(
        yaml.dump(
            {
                "name": filename.removesuffix(".yaml"),
                "description": "caller contract outcome pin",
                "agents": agents,
            }
        )
    )


def _invoke_json(tmp_path: Path, ensemble_name: str) -> Result:
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "invoke",
            ensemble_name,
            "hello",
            "--config-dir",
            str(tmp_path),
            "--output-format",
            "json",
        ],
    )
    return result


class TestCliInvokeCleanRun:
    """(a) A clean run: exit 0, status success, has_errors False, a
    real deliverable."""

    def test_clean_run(self, tmp_path: Path) -> None:
        _write_ensemble(
            tmp_path,
            "clean.yaml",
            [{"name": "answer", "script": "echo '{\"ok\": true}'"}],
        )

        result = _invoke_json(tmp_path, "clean")

        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["status"] == "success"
        assert payload["has_errors"] is False
        assert payload["deliverable"] is not None
        assert "ok" in payload["deliverable"]


class TestCliInvokeFailedTerminal:
    """(b) A failed terminal: nonzero exit, status error, deliverable
    null."""

    def test_failed_terminal(self, tmp_path: Path) -> None:
        _write_ensemble(
            tmp_path,
            "failed.yaml",
            [{"name": "answer", "script": "exit 1"}],
        )

        result = _invoke_json(tmp_path, "failed")

        assert result.exit_code != 0
        payload = json.loads(result.output)
        assert payload["status"] == "error"
        assert payload["has_errors"] is True
        assert payload["deliverable"] is None


class TestCliInvokeWhenSkipOnly:
    """(c) A when:-false skip, with no dependency failure anywhere: the
    run is still success — a plain conditional skip is not an error."""

    def test_when_skip_only_run_is_success(self, tmp_path: Path) -> None:
        _write_ensemble(
            tmp_path,
            "when_skip.yaml",
            [
                {"name": "answer", "script": "echo '{\"ok\": true}'"},
                {
                    "name": "skipped",
                    # "answer" succeeded, so rule 1 of fail-closed-composition
                    # (dependency cascade) does not apply: the skip comes
                    # only from the false `when:`.
                    "depends_on": ["answer"],
                    "when": "${answer.ok} == false",
                    "script": "echo '{\"unused\": true}'",
                },
                {
                    "name": "report",
                    "depends_on": ["answer"],
                    "script": "echo '{\"done\": true}'",
                },
            ],
        )

        result = _invoke_json(tmp_path, "when_skip")

        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["status"] == "success"
        assert payload["has_errors"] is False
        assert payload["results"]["skipped"]["status"] == "skipped"
        assert "reason" not in payload["results"]["skipped"]
        assert payload["deliverable"] is not None


_READS_A_FILE = """\
import json

print(json.dumps({"success": True, "content": "test data", "path": "d", "size": 9}))
"""

_VALIDATED = """\
name: validated
description: a run that is validated

agents:
  - name: read-test-file
    script: read.py

validation:
  structural:
    required_agents: [read-test-file]
    max_execution_time: 10
    min_execution_time: 0.01

  schema:
    - agent: read-test-file
      required_fields: [success, content, path, size]

  behavioral:
    - name: success-flag-true
      description: "Read operation should succeed"
      assertion: "results['read-test-file']['success'] == True"

    - name: contains-test-data
      description: "File should contain expected test data"
      assertion: "'test' in results['read-test-file']['content']"
"""


class TestCliInvokeValidatedRunIsReadBack:
    """(d) A run of an ensemble with a ``validation:`` block is saved whole:
    it is listed, ``artifacts show`` prints it, and the record holds what the
    validation found."""

    def test_validated_run_lists_and_shows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layer = tmp_path / ".llm-orc"
        (layer / "scripts").mkdir(parents=True)
        (layer / "scripts" / "read.py").write_text(_READS_A_FILE)
        (layer / "ensembles").mkdir()
        (layer / "ensembles" / "validated.yaml").write_text(_VALIDATED)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        runner = CliRunner()

        invoked = runner.invoke(cli, ["invoke", "validated", "hello"])
        listed = runner.invoke(cli, ["artifacts", "list"])
        shown = runner.invoke(cli, ["artifacts", "show", "validated"])

        assert invoked.exit_code == 0, invoked.output
        assert "validated" in listed.output, listed.output
        assert shown.exit_code == 0, shown.output
        assert "completed" in shown.output
        assert "read-test-file" in shown.output
        assert "test data" in shown.output
        [record] = [
            path
            for path in (layer / "artifacts" / "validated").glob("*/execution.json")
            if path.parent.name != "latest"
        ]
        validation = json.loads(record.read_text())["validation_result"]
        assert validation["passed"] is True, validation
        assert validation["results"]["behavioral"]["passed"] is True
