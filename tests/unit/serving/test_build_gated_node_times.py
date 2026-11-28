"""Where the time went inside a gated build turn (#183, slice A).

Drives the REAL ``build-gated`` shape (loop over ``build-round`` over
``build-gated-round`` / ``build-code-round``) and the real scripts through
the real executor and the serve's ``TurnNodeTimes`` wrapper. Only the two
model seats are replaced with scripted stand-ins, one slowed by a known
sleep, and the first round fails so the loop runs two iterations. The rows in
``node-times.jsonl`` must name the slow node under each iteration.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory
from llm_orc.web.serving.node_times import TurnNodeTimes

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / ".llm-orc" / "scripts" / "agentic_serving"
ENSEMBLES = REPO / ".llm-orc" / "ensembles" / "agentic-serving"
SLOW_S = 0.25

_TESTS = (
    "def test_even():\n    assert is_even(4) is True\n"
    "def test_odd():\n    assert is_even(3) is False\n"
)

_TEST_WRITER_STUB = "import json\nprint(json.dumps(" + repr(_TESTS) + "))\n"

# Round 1 (fresh) returns code that fails the tests; once the carried input
# says the previous round was rejected it returns code that passes.
_CODE_WRITER_STUB = (
    "import sys, time\n"
    f"time.sleep({SLOW_S})\n"
    "text = sys.stdin.read()\n"
    "if 'Previous round rejected' in text:\n"
    "    print('def is_even(n): return n % 2 == 0')\n"
    "else:\n"
    "    print('def is_even(n): return False')\n"
)


def _stub_ensemble(name: str, script: str) -> str:
    return (
        f"name: {name}\n"
        "description: scripted stand-in for a model seat\n"
        "agents:\n"
        "  - name: out\n"
        f"    script: scripts/agentic_serving/{script}\n"
    )


async def run_build_gated(root: Path, as_seat: bool = False) -> list[dict[str, Any]]:
    """Run build-gated as the root, or (``as_seat``) as the ``seat`` child of
    a one-node parent, the way the serving ensemble dispatches it. Returns
    the rows written to ``node-times.jsonl``."""
    times = TurnNodeTimes(root)
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        ens = proj / "ensembles"
        ens.mkdir()
        scripts = proj / "scripts" / "agentic_serving"
        scripts.parent.mkdir()
        shutil.copytree(SCRIPTS, scripts)
        for shape in ("build-gated", "build-round", "build-gated-round"):
            shutil.copy(ENSEMBLES / f"{shape}.yaml", ens / f"{shape}.yaml")
        shutil.copy(ENSEMBLES / "build-code-round.yaml", ens / "build-code-round.yaml")
        (scripts / "stub_tests.py").write_text(_TEST_WRITER_STUB)
        (scripts / "stub_code.py").write_text(_CODE_WRITER_STUB)
        (ens / "test-writer.yaml").write_text(
            _stub_ensemble("test-writer", "stub_tests.py")
        )
        (ens / "code-generator.yaml").write_text(
            _stub_ensemble("code-generator", "stub_code.py")
        )
        entry = "build-gated"
        if as_seat:
            entry = "parent"
            (ens / "parent.yaml").write_text(
                "name: parent\ndescription: p\nagents:\n"
                "  - name: seat\n    ensemble: build-gated\n"
            )
        config = EnsembleLoader().load_from_file(str(ens / f"{entry}.yaml"))
        executor = ExecutorFactory.create_root_executor(project_dir=proj)
        mock_artifact = Mock()
        mock_artifact.save_execution_results = Mock()
        with patch.object(executor, "_artifact_manager", mock_artifact):
            await times.run(executor, config, "Write is_even(n) in even.py")
    lines = (root / "node-times.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def ends(rows: list[dict[str, Any]]) -> dict[tuple[Any, ...], float]:
    return {tuple(r["path"]): r["elapsed_s"] for r in rows if r["event"] == "end"}


@pytest.mark.asyncio
async def test_two_iteration_build_names_the_slow_node_under_each_iteration(
    tmp_path: Path,
) -> None:
    rows = await run_build_gated(tmp_path)
    took = ends(rows)
    dispatch = ("round", 1, "dispatch")
    held = ("round", 2, "dispatch")

    # round 1 is the full TDD round: tests then code, down to the node that ran
    assert took[(*dispatch, "code_writer")] >= SLOW_S
    assert took[(*dispatch, "code_writer", "out")] >= SLOW_S
    assert took[(*dispatch, "test_writer")] < SLOW_S
    assert took[(*dispatch, "envelope")] < SLOW_S
    # round 2 is the held code-only round: no test_writer, same slow seat
    assert (*held, "test_writer") not in took
    assert took[(*held, "code_writer")] >= SLOW_S
    assert took[(*held, "envelope")] < SLOW_S
    # the loop and the dispatch levels are timed around their own work
    assert took[("round",)] >= took[(*dispatch, "code_writer")]
    assert took[(*dispatch,)] >= took[(*dispatch, "code_writer")]
    assert took[(*held,)] >= took[(*held, "code_writer")]


@pytest.mark.asyncio
async def test_the_path_begins_at_the_dispatched_seat_node(tmp_path: Path) -> None:
    rows = await run_build_gated(tmp_path, as_seat=True)
    took = ends(rows)
    for iteration in (1, 2):
        path = ("seat", "round", iteration, "dispatch", "code_writer")
        assert took[path] >= SLOW_S
    assert rows[0]["event"] == "turn_start"
    assert rows[-1]["event"] == "turn_end"
