"""The code-first edit round (see docs/plans/2026-11-30-code-first-edit-round).

``build-code-first-round`` runs the code-writer first and hands the
test-writer the candidate. From ``gather`` on it is ``build-gated-round``.
The model seats are scripted stand-ins that log what they were given; the
YAML and the scripts are the real ones.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
import yaml

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory
from tests.unit.serving.test_build_gated_node_times import (
    ENSEMBLES,
    SCRIPTS,
    _stub_ensemble,
)

REPO = Path(__file__).resolve().parents[3]
ROUND = "build-code-first-round"
SEAT = "test-writer-from-candidate"
CANDIDATE_SCRIPT = SCRIPTS / "candidate_code.py"

_PRIOR = "def add_todo(todos, item):\n    todos.append(item)\n"
_CANDIDATE = (
    "def add_todo(todos, item, filename='todos.json'):\n"
    "    todos.append(item)\n"
    "    return filename\n"
)
_TESTS = (
    "def test_add_todo_returns_the_filename():\n"
    "    assert add_todo([], 'x', 'a.json') == 'a.json'\n"
)
EDIT_INPUT = (
    "Conversation so far:\n"
    "assistant: [read todo.py]\n"
    "  def add_todo(todos, item):\n"
    "      todos.append(item)\n"
    "\n\nCurrent request: update todo.py so add_todo returns the filename"
)


def _load(name: str) -> Any:
    from llm_orc.core.config.ensemble_config import _find_ensemble_in_dirs

    return _find_ensemble_in_dirs(name, [str(REPO / ".llm-orc" / "ensembles")])


def _agents(name: str) -> list[dict[str, Any]]:
    doc = yaml.safe_load((ENSEMBLES / f"{name}.yaml").read_text())
    agents: list[dict[str, Any]] = doc["agents"]
    return agents


def test_the_round_and_its_seats_resolve_from_the_ensembles_top_level() -> None:
    """dispatch and child ensembles resolve names at the top level only: each
    needs its root-level link."""
    children = [a["ensemble"] for a in _agents(ROUND) if "ensemble" in a]
    assert children == ["code-generator", SEAT]
    for name in (ROUND, *children):
        config = _load(name)
        assert config is not None, name
        assert config.name == name


def test_the_tail_is_build_gated_round_node_for_node() -> None:
    released = _agents("build-gated-round")
    tail = [a for a in _agents(ROUND) if a["name"] in _TAIL]
    expected = [a for a in released if a["name"] in _TAIL]
    assert [a["name"] for a in tail] == list(_TAIL)
    assert tail == expected


_TAIL = (
    "gather",
    "executor",
    "judge",
    "accept_gate",
    "companion",
    "envelope",
)


def test_the_round_runs_the_code_writer_first_and_the_seat_after_the_candidate() -> (
    None
):
    head = {a["name"]: a for a in _agents(ROUND)}
    assert head["code_writer"]["ensemble"] == "code-generator"
    assert "depends_on" not in head["code_writer"]
    assert "depends_on" not in head["anchor"]
    assert head["candidate"]["depends_on"] == ["code_writer", "anchor"]
    assert head["test_writer"]["ensemble"] == SEAT
    assert head["test_writer"]["depends_on"] == ["candidate"]


def test_neither_file_registers_as_a_capability_part() -> None:
    for name in (ROUND, SEAT):
        doc = yaml.safe_load((ENSEMBLES / f"{name}.yaml").read_text())
        assert "topaz_skill" not in doc, name
        assert "serves" not in doc, name


def test_the_seat_is_the_released_test_writer_plus_one_paragraph() -> None:
    released = yaml.safe_load((ENSEMBLES / "test-writer.yaml").read_text())
    variant = yaml.safe_load((ENSEMBLES / f"{SEAT}.yaml").read_text())
    (old,) = released["agents"]
    (new,) = variant["agents"]
    assert new["name"] == old["name"]
    assert new["model_profile"] == old["model_profile"]
    assert new["options"] == old["options"]
    assert new["system_prompt"] == old["system_prompt"] + _ADDED
    assert "FIRST" in new["system_prompt"]


_ADDED = (
    '\nThe input ends with a block that starts with "Agent candidate": the\n'
    "candidate below is the proposed change. Write tests that call the\n"
    "functions the request changes and check the effect of the change,\n"
    "using only the workspace's modules. Do not copy the candidate's code\n"
    "into the tests.\n"
)


def _run_candidate(payload: dict[str, Any]) -> str:
    return subprocess.run(
        [sys.executable, str(CANDIDATE_SCRIPT)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _record(text: str) -> str:
    """A child ensemble's execution record, as a dependency delivers it."""
    return json.dumps(
        {
            "ensemble": "code-generator",
            "status": "completed",
            "results": {"out": {"response": text, "status": "success"}},
        }
    )


def test_the_candidate_script_prints_the_code_not_the_record() -> None:
    fenced = f"Here is the update.\n```python\n{_CANDIDATE}```"
    out = _run_candidate(
        {
            "input_data": EDIT_INPUT,
            "dependencies": {"code_writer": {"response": _record(fenced)}},
        }
    )
    assert out.strip() == _CANDIDATE.strip()


def test_the_candidate_script_prints_nothing_without_code() -> None:
    assert _run_candidate({"input_data": "x", "dependencies": {}}).strip() == ""


async def run_round(
    entry: str, request: str, seat: str = SEAT
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Run ``entry`` with the code-generator and ``seat`` as stand-ins that
    log the input they got. Returns (result, [(seat, input)] in call order)."""
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        ens = proj / "ensembles"
        ens.mkdir()
        scripts = proj / "scripts" / "agentic_serving"
        scripts.parent.mkdir()
        shutil.copytree(SCRIPTS, scripts)
        log = proj / "seats.log"
        shutil.copy(ENSEMBLES / f"{entry}.yaml", ens / f"{entry}.yaml")
        for name, output in (
            ("code-generator", f"Here is the update.\n```python\n{_CANDIDATE}```"),
            (seat, _TESTS),
        ):
            stub = f"stub_{name.replace('-', '_')}.py"
            (scripts / stub).write_text(_stub(name, log, output))
            (ens / f"{name}.yaml").write_text(_stub_ensemble(name, stub))
        config = EnsembleLoader().load_from_file(str(ens / f"{entry}.yaml"))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        with patch.object(executor, "_artifact_manager", Mock()):
            result = await executor.execute(config, request)
        rows = [json.loads(line) for line in log.read_text().splitlines()]
    return result, [(str(name), _input_text(text)) for name, text in rows]


def _stub(name: str, log: Path, output: str) -> str:
    return (
        "import json, pathlib, sys\n"
        "text = sys.stdin.read()\n"
        f"with pathlib.Path({str(log)!r}).open('a') as f:\n"
        f"    f.write(json.dumps([{name!r}, text]) + '\\n')\n"
        f"print({output!r})\n"
    )


def _input_text(raw: str) -> str:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(payload, dict):
        return str(payload.get("input_data") or payload.get("input") or "")
    return raw


@pytest.mark.asyncio
async def test_the_seat_reads_the_candidate_as_code_after_the_code_writer() -> None:
    result, calls = await run_round(ROUND, EDIT_INPUT)

    assert [name for name, _ in calls] == ["code-generator", SEAT]
    seen = dict(calls)
    assert seen["code-generator"] == EDIT_INPUT
    writer = seen[SEAT]
    assert writer.startswith(EDIT_INPUT)
    assert "Agent candidate (Candidate):\n" + _CANDIDATE.strip() in writer
    assert "Here is the update." not in writer
    assert "\\n" not in writer
    gate = json.loads(result["results"]["accept_gate"]["response"])
    assert gate["accept"] is True, gate
    gather = json.loads(result["results"]["gather"]["response"])
    assert gather["code"].strip() == _CANDIDATE.strip()
