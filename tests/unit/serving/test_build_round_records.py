"""A gated build's record keeps every round's tests, code and report (#183)."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory
from tests.unit.serving.test_build_gated_node_times import (
    _CODE_WRITER_STUB,
    _TEST_WRITER_STUB,
    ENSEMBLES,
    SCRIPTS,
    _stub_ensemble,
)

_ALWAYS_WRONG = "print('def is_even(n): return False')\n"


_BUILD_SHAPES = ("build-gated", "build-round", "build-gated-round", "build-code-round")


async def run_gated(
    code_stub: str = _CODE_WRITER_STUB,
    tests_stub: str = _TEST_WRITER_STUB,
    entry: str = "build-gated",
    shapes: tuple[str, ...] = _BUILD_SHAPES,
    request: str = "Write is_even(n) in even.py",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a real gated shape; return (returned result, saved record)."""
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        ens = proj / "ensembles"
        ens.mkdir()
        scripts = proj / "scripts" / "agentic_serving"
        scripts.parent.mkdir()
        shutil.copytree(SCRIPTS, scripts)
        for shape in shapes:
            shutil.copy(ENSEMBLES / f"{shape}.yaml", ens / f"{shape}.yaml")
        (scripts / "stub_tests.py").write_text(tests_stub)
        (scripts / "stub_code.py").write_text(code_stub)
        (ens / "test-writer.yaml").write_text(
            _stub_ensemble("test-writer", "stub_tests.py")
        )
        (ens / "code-generator.yaml").write_text(
            _stub_ensemble("code-generator", "stub_code.py")
        )
        config = EnsembleLoader().load_from_file(str(ens / f"{entry}.yaml"))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        artifacts = Mock()
        with patch.object(executor, "_artifact_manager", artifacts):
            returned = await executor.execute(config, request)
    saved: dict[str, Any] = artifacts.save_execution_results.call_args.args[1]
    return returned, saved


def _round_nodes(saved: dict[str, Any], iteration: int) -> dict[str, dict[str, Any]]:
    """One round's gated nodes, each node's JSON response parsed."""
    entry = next(e for e in saved["loop_iterations"] if e["iteration"] == iteration)
    nodes = entry["results"]["dispatch"]["results"]
    return {
        name: json.loads(node["response"])
        for name, node in nodes.items()
        if "response" in node
    }


_TESTS_TEXT = (
    "def test_even():\n    assert is_even(4) is True\n"
    "def test_odd():\n    assert is_even(3) is False"
)


@pytest.mark.asyncio
async def test_a_refused_two_round_build_keeps_both_rounds() -> None:
    _, saved = await run_gated(code_stub=_ALWAYS_WRONG)

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    for iteration in (1, 2):
        nodes = _round_nodes(saved, iteration)
        # the tests the executor ran, the candidate it ran them on, its report
        assert nodes["executor"]["tests"] == _TESTS_TEXT
        assert nodes["executor"]["code"] == "def is_even(n): return False"
        assert "AssertionError" in nodes["executor"]["report"]
        assert nodes["executor"]["tests_pass"] is False
        assert nodes["executor"]["participates"] is True
        # the verdict fields and the accept reason
        assert nodes["accept_gate"]["tests_adequate"] is True
        assert nodes["accept_gate"]["accept"] is False
        assert nodes["accept_gate"]["reason"] == "tests did not pass"


@pytest.mark.asyncio
async def test_a_fresh_round_keeps_the_test_writers_raw_text() -> None:
    _, saved = await run_gated(code_stub=_ALWAYS_WRONG)

    entry = saved["loop_iterations"][0]
    writer = entry["results"]["dispatch"]["results"]["test_writer"]
    assert writer["results"]["out"]["response"] == _TESTS_TEXT + "\n"


@pytest.mark.asyncio
async def test_an_accepted_one_round_build_keeps_its_round() -> None:
    good = "print('def is_even(n): return n % 2 == 0')\n"

    returned, saved = await run_gated(code_stub=good)

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1]
    nodes = _round_nodes(saved, 1)
    assert nodes["executor"]["tests"] == _TESTS_TEXT
    assert nodes["executor"]["code"] == "def is_even(n): return n % 2 == 0"
    assert nodes["executor"]["tests_pass"] is True
    assert nodes["accept_gate"]["accept"] is True


@pytest.mark.asyncio
async def test_a_held_second_round_keeps_the_held_tests_and_the_new_code() -> None:
    _, saved = await run_gated()  # round 1 fails, round 2 holds the tests

    first, second = _round_nodes(saved, 1), _round_nodes(saved, 2)
    assert (
        "test_writer"
        not in saved["loop_iterations"][1]["results"]["dispatch"]["results"]
    )
    assert first["executor"]["tests"] == second["executor"]["tests"] == _TESTS_TEXT
    assert first["executor"]["code"] == "def is_even(n): return False"
    assert second["executor"]["code"] == "def is_even(n): return n % 2 == 0"
    assert second["accept_gate"]["accept"] is True


@pytest.mark.asyncio
async def test_the_returned_result_is_the_record_without_the_loop_iterations() -> None:
    returned, saved = await run_gated()

    assert "loop_iterations" not in returned
    assert "loop_iterations" in saved
    kept = {k: v for k, v in saved.items() if k != "loop_iterations"}
    for key, value in kept.items():
        if key not in ("metadata",):
            assert returned[key] == value


@pytest.mark.asyncio
async def test_a_refused_tests_only_turn_keeps_both_rounds() -> None:
    _, saved = await run_gated(
        entry="write-tests",
        shapes=("write-tests", "write-tests-round"),
        request="Write tests for is_even in even.py",
    )

    assert [e["iteration"] for e in saved["loop_iterations"]] == [1, 2]
    for entry in saved["loop_iterations"]:
        nodes = {
            name: json.loads(node["response"])
            for name, node in entry["results"].items()
            if "response" in node
        }
        assert nodes["executor"]["tests"] == _TESTS_TEXT
        assert "NameError" in nodes["executor"]["report"]
        assert nodes["executor"]["tests_pass"] is False
        assert nodes["accept_gate"]["accept"] is False
        assert nodes["accept_gate"]["tests_adequate"] is True
        raw = entry["results"]["test_writer"]["results"]["out"]["response"]
        assert raw == _TESTS_TEXT + "\n"


_PRIOR = "def scale(values, factor):\n    return [v * factor for v in values]\n"
_VISIBLE = (
    "from scale import scale\n\n"
    "def test_scale():\n    assert scale([1, 2], 3) == [3, 6]\n"
)


@pytest.mark.asyncio
async def test_a_re_fix_round_is_already_kept_whole_in_the_record() -> None:
    """re-fix has no loop: its one round's node results are the record's own."""
    request = (
        "Conversation so far:\n"
        "assistant: [wrote scale.py]\n"
        + "".join(f"  {line}\n" for line in _PRIOR.splitlines())
        + "assistant: [wrote test_scale.py]\n"
        + "".join(f"  {line}\n" for line in _VISIBLE.splitlines())
        + "assistant: [ran pytest -q]\n  F\n  E  assert [3] == [3, 6]\n"
        + "  1 failed in 0.02s\n\n"
        "[PRIOR CODE: this turn's write, before the re-fix]\n"
        + _PRIOR
        + "\n\nCurrent request: fix scale in scale.py"
    )
    _, saved = await run_gated(
        entry="re-fix",
        shapes=("re-fix",),
        request=request,
        code_stub=f"print({_PRIOR.rstrip()!r})\n",
    )
    assert "loop_iterations" not in saved
    executor = json.loads(saved["results"]["executor"]["response"])
    assert executor["tests"] == _VISIBLE.rstrip("\n")
    assert executor["code"] == _PRIOR.rstrip("\n")
    assert executor["tests_pass"] is True
    assert executor["participates"] is True
    assert isinstance(executor["report"], str)


_ABSOLUTE_PATH = re.compile(r"(?<![\w.])/(?:private|var|tmp|Users|home|Volumes)/")


@pytest.mark.asyncio
async def test_a_round_whose_code_raises_with_a_sandbox_path_records_no_path() -> None:
    raises_cwd = (
        "print('import os\\ndef is_even(n):\\n    raise ValueError(os.getcwd())')\n"
    )

    _, saved = await run_gated(code_stub=raises_cwd)

    recorded = json.dumps(saved["loop_iterations"])
    assert "ValueError" in _round_nodes(saved, 1)["executor"]["report"]
    assert not _ABSOLUTE_PATH.search(recorded)
    assert tempfile.gettempdir() not in recorded
    assert str(Path.home()) not in recorded
