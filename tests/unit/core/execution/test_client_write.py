"""A ``client: write`` node: schema, load-time checks and the runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from llm_orc.core.execution.effect_commands import (
    OverlayResult,
    overlay_result,
    render,
)
from llm_orc.core.execution.effects import (
    EffectCall,
    EffectContext,
    EffectPending,
    EffectRecord,
    effect_id,
)
from llm_orc.core.execution.executor_factory import ExecutorFactory
from llm_orc.core.execution.runners.client_effect_runner import ClientEffectRunner
from llm_orc.schemas.agent_config import ClientEffectAgentConfig, parse_agent_config
from tests.unit.core.execution.effect_helpers import (
    assert_pending_iff_suspended,
    load,
    run_ensemble,
)

SALT = "turn-1"
NONCE = "0123456789ab"
CONTENT = "hello bundle"
DIGEST = hashlib.sha256(CONTENT.encode()).hexdigest()
PATH = f".llm-orc-scratch/{DIGEST}.bundle"
CALL_ARGS = {"path": PATH, "sha256": DIGEST}
CALL_ID = effect_id(SALT, NONCE, ("send",), CALL_ARGS)


def pick_script(path: Any, content: Any) -> str:
    """A script that prints a path and content as JSON. A script reference with
    a slash is read as a file name, so the slashes come from ``$S``."""
    pick = json.dumps({"path": path, "content": content}, separators=(",", ":"))
    return "S=$(pwd | cut -c1); echo '" + pick.replace("/", "'$S'") + "'"


def write_ensemble(**fields: Any) -> dict[str, Any]:
    """pick -> send (write) -> after, handler; ``alone`` is independent."""
    node = {
        "name": "send",
        "client": "write",
        "path": "${pick.path}",
        "content": "${pick.content}",
        "depends_on": ["pick"],
    }
    node.update(fields)
    return {
        "name": "write-test",
        "description": "a client write between scripts",
        "agents": [
            {"name": "pick", "script": pick_script(PATH, CONTENT)},
            {"name": "alone", "script": "echo alone"},
            node,
            {"name": "after", "script": "echo after", "depends_on": ["send"]},
        ],
    }


def _context(*records: EffectRecord) -> EffectContext:
    return EffectContext(ledger={r.id: r for r in records}, turn_salt=SALT, nonce=NONCE)


def _answer(
    text: str = "wrote it", *, path: str = PATH, sha256: str = DIGEST
) -> EffectRecord:
    return EffectRecord(CALL_ID, "write", {"path": path, "sha256": sha256}, text)


class TestSchema:
    def test_a_write_node_takes_a_path_and_content(self) -> None:
        config = parse_agent_config(
            {"name": "s", "client": "write", "path": "p", "content": "c"}
        )
        assert isinstance(config, ClientEffectAgentConfig)
        assert (config.client, config.path, config.content) == ("write", "p", "c")

    def test_references_are_accepted(self) -> None:
        config = parse_agent_config(
            {"name": "s", "client": "write", "path": "${a.p}", "content": "${a.c}"}
        )
        assert isinstance(config, ClientEffectAgentConfig)
        assert config.path == "${a.p}"

    @pytest.mark.parametrize("missing", ["path", "content"])
    def test_both_fields_are_required(self, missing: str) -> None:
        data = {"name": "s", "client": "write", "path": "p", "content": "c"}
        del data[missing]
        with pytest.raises(ValidationError, match="path and content"):
            parse_agent_config(data)

    @pytest.mark.parametrize("extra", [{"command": "pytest"}, {"args": {}}])
    def test_a_write_node_takes_no_run_fields(self, extra: dict[str, Any]) -> None:
        data = {"name": "s", "client": "write", "path": "p", "content": "c", **extra}
        with pytest.raises(ValidationError, match="takes no command or args"):
            parse_agent_config(data)

    @pytest.mark.parametrize("extra", [{"path": "p"}, {"content": "c"}])
    def test_a_run_node_takes_no_write_fields(self, extra: dict[str, Any]) -> None:
        data = {"name": "s", "client": "run", "command": "pytest", **extra}
        with pytest.raises(ValidationError, match="takes no path or content"):
            parse_agent_config(data)

    def test_a_run_node_still_needs_a_command(self) -> None:
        with pytest.raises(ValidationError, match="needs a command"):
            parse_agent_config({"name": "s", "client": "run"})

    def test_an_unknown_kind_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            parse_agent_config({"name": "s", "client": "read", "path": "p"})


class TestLoad:
    @pytest.mark.parametrize(
        "path", ["notes.txt", ".llm-orc-scratch/x.bundle", f"/{PATH}", f"../{PATH}"]
    )
    def test_a_literal_path_outside_the_scratch_shape_is_refused_at_load(
        self, path: str
    ) -> None:
        with pytest.raises(ValueError, match="scratch bundle"):
            load(write_ensemble(path=path))

    def test_a_literal_path_in_the_scratch_shape_loads(self) -> None:
        load(write_ensemble(path=PATH))

    def test_the_example_loads(self) -> None:
        load(write_ensemble())

    def test_fan_out_is_refused(self) -> None:
        with pytest.raises(ValueError, match="fan_out.*not supported yet"):
            load(write_ensemble(fan_out=True))

    @pytest.mark.parametrize("field", ["path", "content"])
    def test_a_reference_to_the_same_phase_is_refused(self, field: str) -> None:
        ensemble = write_ensemble(**{field: "${sibling.x}"})
        ensemble["agents"].append(
            {"name": "sibling", "script": "echo s", "depends_on": ["pick"]}
        )
        with pytest.raises(ValueError, match="'sibling'.*would not have run yet"):
            load(ensemble)

    @pytest.mark.parametrize("field", ["path", "content"])
    def test_a_reference_to_an_unknown_node_is_refused(self, field: str) -> None:
        ensemble = write_ensemble(**{field: "${nobody.x}"})
        with pytest.raises(ValueError, match="names no node 'nobody'"):
            load(ensemble)


class TestUnanswered:
    @pytest.mark.asyncio
    async def test_the_pending_call_is_a_write_with_neutral_arguments(self) -> None:
        run = await run_ensemble(write_ensemble(), _context())
        assert run.context is not None
        assert run.context.pending == [
            EffectCall(CALL_ID, "write", CALL_ARGS, content=CONTENT)
        ]
        assert run.status("send") == "suspended"
        assert run.status("after") == "suspended"
        assert run.status("alone") == "success"

    @pytest.mark.asyncio
    async def test_the_id_covers_the_digest_not_the_content(self) -> None:
        run = await run_ensemble(write_ensemble(), _context())
        assert run.context is not None
        assert run.context.pending[0].args == {"path": PATH, "sha256": DIGEST}
        assert CONTENT not in repr(run.context.pending[0])

    @pytest.mark.asyncio
    async def test_the_result_carries_the_content_and_the_record_does_not(
        self,
    ) -> None:
        run = await run_ensemble(write_ensemble(), _context())
        assert run.result["pending"] == [
            {"id": CALL_ID, "kind": "write", "path": PATH, "content": CONTENT}
        ]
        assert run.saved[0]["pending"] == [
            {"id": CALL_ID, "kind": "write", "path": PATH}
        ]
        # the script that produced the content keeps its own output
        assert CONTENT not in json.dumps(run.saved[0]["results"]["send"])
        assert CONTENT not in json.dumps(run.saved[0]["pending"])

    @pytest.mark.asyncio
    async def test_a_run_call_is_saved_as_before(self) -> None:
        ensemble = write_ensemble()
        ensemble["agents"][2] = {
            "name": "send",
            "client": "run",
            "command": "pytest",
            "args": {},
            "depends_on": ["pick"],
        }
        run = await run_ensemble(ensemble, _context())
        assert run.saved[0]["pending"] == run.result["pending"]
        assert set(run.result["pending"][0]) == {"id", "kind", "command"}


class TestAnswered:
    @pytest.mark.asyncio
    async def test_the_node_returns_done_with_the_clients_text(self) -> None:
        run = await run_ensemble(write_ensemble(), _context(_answer("wrote it")))
        assert run.status("send") == "success"
        assert json.loads(run.results["send"]["response"]) == {
            "done": True,
            "path": PATH,
            "output": "wrote it",
        }
        assert run.status("after") == "success"
        assert run.context is not None
        assert run.context.pending == []

    @pytest.mark.asyncio
    async def test_a_failed_write_text_is_not_judged_by_the_node(self) -> None:
        run = await run_ensemble(write_ensemble(), _context(_answer("EACCES")))
        assert run.status("send") == "success"

    @pytest.mark.asyncio
    async def test_a_node_reading_a_suspended_write_is_suspended(self) -> None:
        ensemble = write_ensemble()
        ensemble["agents"] += [
            {"name": "mid", "script": "echo mid", "depends_on": ["alone"]},
            {
                "name": "again",
                "client": "write",
                "path": PATH,
                "content": "${send.path}",
                "depends_on": ["mid"],
            },
        ]
        run = await run_ensemble(ensemble, _context())
        assert run.status("again") == "suspended"
        assert_pending_iff_suspended(run)


class TestMismatch:
    @pytest.mark.parametrize(
        "record",
        [
            EffectRecord(CALL_ID, "write", {"path": "other", "sha256": DIGEST}, "S"),
            EffectRecord(CALL_ID, "write", {"path": PATH, "sha256": "0" * 64}, "S"),
            EffectRecord(CALL_ID, "run", {"command": "pytest -q"}, "S"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_record_that_differs_fails_the_node(
        self, record: EffectRecord
    ) -> None:
        run = await run_ensemble(write_ensemble(), _context(record))
        assert run.status("send") == "failed"
        assert "does not match the call that was issued" in run.results["send"]["error"]
        assert run.context is not None
        assert run.context.pending == []


class TestRefusedBeforeSending:
    @staticmethod
    def _picking(path: Any, content: Any) -> dict[str, Any]:
        ensemble = write_ensemble()
        ensemble["agents"][0] = {"name": "pick", "script": pick_script(path, content)}
        return ensemble

    @pytest.mark.parametrize(
        ("path", "content", "message"),
        [
            (f".llm-orc-scratch/{'0' * 64}.bundle", CONTENT, "digest"),
            (f"x/{DIGEST}.bundle", CONTENT, "path"),
            (f".llm-orc-scratch/{DIGEST.upper()}.bundle", CONTENT, "path"),
            (f".llm-orc-scratch/{DIGEST}.txt", CONTENT, "path"),
            (f"/.llm-orc-scratch/{DIGEST}.bundle", CONTENT, "path"),
            (f".llm-orc-scratch/../{DIGEST}.bundle", CONTENT, "path"),
            (PATH, 5, "content"),
            (PATH, None, "content"),
            (5, CONTENT, "path"),
            (None, CONTENT, "path"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_bad_path_or_content_fails_the_node_and_sends_nothing(
        self, path: Any, content: Any, message: str
    ) -> None:
        run = await run_ensemble(self._picking(path, content), _context())
        assert run.status("send") == "failed"
        assert message in run.results["send"]["error"]
        assert run.context is not None
        assert run.context.pending == []

    @staticmethod
    def _runner(content: str) -> tuple[ClientEffectRunner, ClientEffectAgentConfig]:
        path = f".llm-orc-scratch/{hashlib.sha256(content.encode()).hexdigest()}.bundle"
        config = ClientEffectAgentConfig(
            name="send", client="write", path=path, content=content
        ).model_copy(update={"path_resolved": path, "content_resolved": content})
        runner = ClientEffectRunner()
        runner.attach_context(_context(), ())
        return runner, config

    @pytest.mark.asyncio
    async def test_content_over_the_limit_fails_the_node(self) -> None:
        runner, config = self._runner("a" * 1_000_001)
        with pytest.raises(ValueError, match="1000000"):
            await runner.execute(config, "")
        assert runner._context is not None
        assert runner._context.pending == []

    @pytest.mark.asyncio
    async def test_content_at_the_limit_is_sent(self) -> None:
        runner, config = self._runner("a" * 1_000_000)
        with pytest.raises(EffectPending):
            await runner.execute(config, "")
        assert runner._context is not None
        assert len(runner._context.pending) == 1

    @pytest.mark.asyncio
    async def test_no_context_fails_and_does_not_suspend(self) -> None:
        run = await run_ensemble(write_ensemble(), None)
        assert run.status("send") == "failed"
        assert "serving caller" in run.results["send"]["error"]


class TestLoopBody:
    @pytest.mark.asyncio
    async def test_a_write_in_a_loop_body_fails_loudly(self, tmp_path: Path) -> None:
        body = write_ensemble()
        body["name"] = "seat"
        (tmp_path / "ensembles").mkdir()
        (tmp_path / "ensembles" / "seat.yaml").write_text(yaml.dump(body))
        parent = {
            "name": "parent",
            "description": "a loop over a body that writes",
            "agents": [
                {
                    "name": "again",
                    "loop": {"body": "seat", "until": "${done}", "max_iterations": 2},
                }
            ],
        }
        run = await run_ensemble(parent, _context(), project_dir=tmp_path)
        assert run.status("again") == "failed"
        assert "not supported yet" in run.results["again"]["error"]
        assert run.context is not None
        assert run.context.pending == []


_OVERLAY_PICK = """\
import hashlib, json, sys

sys.stdin.read()
content = json.dumps({"calc.py": "def add(a, b):\\n    return a + b\\n"})
digest = hashlib.sha256(content.encode()).hexdigest()
path = ".llm-orc-scratch/" + digest + ".bundle"
args = {"paths": [path, "tests"]}
print(json.dumps({"path": path, "content": content, "args": args}))
"""

_OVERLAY_REPORT = """\
import json, sys

deps = json.loads(sys.stdin.read()).get("dependencies", {})
done = json.loads(deps["overlay"]["response"])
lines = done["output"].strip().splitlines()
print(json.dumps({"verdict": "\\n".join(lines[-2:])}))
"""


def _overlay_ensemble() -> dict[str, Any]:
    return {
        "name": "overlay-flow",
        "description": "write a bundle, test it as an overlay, report",
        "agents": [
            {"name": "pick", "script": "scripts/pick.py"},
            {
                "name": "send",
                "client": "write",
                "path": "${pick.path}",
                "content": "${pick.content}",
                "depends_on": ["pick"],
            },
            {
                "name": "overlay",
                "client": "run",
                "command": "overlay_pytest",
                "args": "${pick.args}",
                "depends_on": ["send"],
            },
            {
                "name": "report",
                "script": "scripts/report.py",
                "depends_on": ["overlay"],
            },
        ],
    }


class TestOverlayFlow:
    """script -> client: write -> client: run overlay_pytest -> script, driven
    for three runs with a growing ledger."""

    @pytest.mark.asyncio
    async def test_suspend_on_the_write_then_the_run_then_complete(
        self, tmp_path: Path
    ) -> None:
        scripts = tmp_path / "scripts"
        scripts.mkdir()
        (scripts / "pick.py").write_text(_OVERLAY_PICK)
        (scripts / "report.py").write_text(_OVERLAY_REPORT)
        bundle = json.dumps({"calc.py": "def add(a, b):\n    return a + b\n"})
        digest = hashlib.sha256(bundle.encode()).hexdigest()
        path = f".llm-orc-scratch/{digest}.bundle"
        write_args = {"path": path, "sha256": digest}
        write_id = effect_id(SALT, NONCE, ("send",), write_args)
        rendered = render("overlay_pytest", {"paths": [path, "tests"]})
        run_id = effect_id(SALT, NONCE, ("overlay",), {"command": rendered})
        wrote = EffectRecord(write_id, "write", write_args, "Wrote file successfully.")
        counts = "overlay files replaced=1 created=0"
        verdict = f"1 passed\n{counts}\noverlay exit=0 bundle={digest}"
        ran = EffectRecord(run_id, "run", {"command": rendered}, verdict)

        first = await run_ensemble(
            _overlay_ensemble(), _context(), project_dir=tmp_path
        )
        assert first.result["status"] == "suspended"
        assert first.context is not None
        assert first.context.pending == [
            EffectCall(write_id, "write", write_args, content=bundle)
        ]
        assert first.status("send") == "suspended"
        assert first.status("overlay") == "suspended"
        assert first.status("report") == "suspended"

        second = await run_ensemble(
            _overlay_ensemble(), _context(wrote), project_dir=tmp_path
        )
        assert second.result["status"] == "suspended"
        assert second.context is not None
        assert second.context.pending == [
            EffectCall(run_id, "run", {"command": rendered})
        ]
        assert second.status("send") == "success"
        assert second.status("overlay") == "suspended"
        assert second.saved[0]["pending"] == [
            {"id": run_id, "kind": "run", "command": rendered}
        ]

        third = await run_ensemble(
            _overlay_ensemble(), _context(wrote, ran), project_dir=tmp_path
        )
        assert third.result["status"] == "completed"
        assert third.context is not None
        assert third.context.pending == []
        report = json.loads(third.results["report"]["response"])
        assert overlay_result(report["verdict"]) == OverlayResult(0, digest, 1, 0)


class TestChildEnsemble:
    @pytest.mark.asyncio
    async def test_a_child_result_lists_its_pending_write_without_the_content(
        self, tmp_path: Path
    ) -> None:
        body = write_ensemble()
        body["name"] = "seat"
        (tmp_path / "ensembles").mkdir()
        (tmp_path / "ensembles" / "seat.yaml").write_text(yaml.dump(body))
        parent = {
            "name": "parent",
            "description": "a parent whose child writes",
            "agents": [{"name": "kid", "ensemble": "seat"}],
        }
        run = await run_ensemble(parent, _context(), project_dir=tmp_path)
        assert run.status("kid") == "suspended"
        child = json.loads(run.saved[0]["results"]["kid"]["response"])
        child_id = effect_id(SALT, NONCE, ("kid", "send"), CALL_ARGS)
        assert child["pending"] == [{"id": child_id, "kind": "write", "path": PATH}]
        assert run.result["pending"][0]["content"] == CONTENT
        assert "content" not in run.saved[0]["pending"][0]


class TestRootWithoutArtifacts:
    @pytest.mark.asyncio
    async def test_a_root_run_that_saves_nothing_still_lists_the_content(
        self,
    ) -> None:
        executor = ExecutorFactory.create_root_executor(save_artifacts=False)
        executor.attach_effect_context(_context())
        result = await executor.execute(load(write_ensemble()), "go")
        assert result["pending"][0]["content"] == CONTENT
