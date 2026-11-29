"""A loop record belongs to one run and never changes it (#183).

Drives a real root executor over a real loop ensemble with scripted bodies.
Only the artifact manager is replaced, so the saved record can be read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from llm_orc.core.config.ensemble_config import EnsembleLoader
from llm_orc.core.execution.executor_factory import ExecutorFactory

_PARENT = (
    "name: parent\ndescription: p\nagents:\n"
    "  - name: looper\n"
    '    loop:\n      body: body\n      until: "${ok}"\n      max_iterations: 2\n'
)
_BODY = "name: body\ndescription: b\nagents:\n  - name: only\n    script: {script}\n"
_OK_SCRIPT = "import sys\nsys.stdin.read()\nprint('{\"ok\": false}')\n"
_FAIL_SCRIPT = (
    "import sys\n"
    "sys.stdin.read()\n"
    "path = {counter!r}\n"
    "try:\n    n = int(open(path).read()) + 1\nexcept OSError:\n    n = 1\n"
    "open(path, 'w').write(str(n))\n"
    "sys.exit(2 + n)\n"
)


def _project(root: Path, script: str) -> Path:
    (root / "ensembles").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "scripts" / "body.py").write_text(script)
    (root / "ensembles" / "parent.yaml").write_text(_PARENT)
    (root / "ensembles" / "body.yaml").write_text(
        _BODY.format(script="scripts/body.py")
    )
    return root


def _executor(root: Path, save: bool = True) -> tuple[Any, Mock]:
    executor = ExecutorFactory.create_root_executor(
        project_dir=root, save_artifacts=save
    )
    artifacts = Mock()
    executor._artifact_manager = artifacts
    return executor, artifacts


def _config(root: Path) -> Any:
    return EnsembleLoader().load_from_file(str(root / "ensembles" / "parent.yaml"))


def _saved(artifacts: Mock, call: int = -1) -> dict[str, Any]:
    saved: dict[str, Any] = artifacts.save_execution_results.call_args_list[call].args[
        1
    ]
    return saved


@pytest.mark.asyncio
async def test_a_failed_nodes_error_is_kept_for_each_iteration(
    tmp_path: Path,
) -> None:
    counter = tmp_path / "count"
    root = _project(tmp_path / "p", _FAIL_SCRIPT.format(counter=str(counter)))
    executor, artifacts = _executor(root)

    await executor.execute(_config(root), "go")

    first, second = _saved(artifacts)["loop_iterations"]
    assert "exit code 3" in first["results"]["only"]["error"]
    assert "exit code 4" in second["results"]["only"]["error"]
    assert first["results"]["only"]["status"] == "failed"


@pytest.mark.asyncio
async def test_a_run_that_never_finalized_leaves_nothing_in_the_next_record(
    tmp_path: Path,
) -> None:
    root = _project(tmp_path / "p", _OK_SCRIPT)
    executor, artifacts = _executor(root)
    real = executor._finalize_execution_results

    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("run one died after its loop")

    with patch.object(executor, "_finalize_execution_results", boom):
        with pytest.raises(RuntimeError):
            await executor.execute(_config(root), "go")
    assert executor._finalize_execution_results == real

    await executor.execute(_config(root), "go")

    iterations = _saved(artifacts)["loop_iterations"]
    assert [e["iteration"] for e in iterations] == [1, 2]


@pytest.mark.asyncio
async def test_two_sequential_runs_each_save_only_their_own_iterations(
    tmp_path: Path,
) -> None:
    root = _project(tmp_path / "p", _OK_SCRIPT)
    executor, artifacts = _executor(root)

    await executor.execute(_config(root), "go")
    await executor.execute(_config(root), "go")

    for call in (0, 1):
        saved = _saved(artifacts, call)["loop_iterations"]
        assert [e["iteration"] for e in saved] == [1, 2]


@pytest.mark.asyncio
async def test_a_root_that_does_not_save_attaches_no_recorder(
    tmp_path: Path,
) -> None:
    root = _project(tmp_path / "p", _OK_SCRIPT)
    executor, artifacts = _executor(root, save=False)

    await executor.execute(_config(root), "go")

    assert executor._loop_recorder is None
    assert executor._loop_agent_runner._recorder is None
    child = executor.create_child_executor(depth=1, path=("looper",))
    assert child._loop_recorder is None
    artifacts.save_execution_results.assert_not_called()
