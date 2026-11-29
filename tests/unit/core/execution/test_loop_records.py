"""A loop's record keeps every iteration's node results (#183).

The loop returns only the last iteration's terminal output to its parent. The
record (``execution.json``) additionally keeps each iteration's node results,
written to a side channel: the loop's own response, the carried input and the
run's returned result are unchanged.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_orc.core.config.ensemble_config import EnsembleConfig
from llm_orc.core.execution.loop_records import LoopRecorder
from llm_orc.core.execution.runners.loop_runner import LoopAgentRunner
from llm_orc.schemas.agent_config import LoopAgentConfig, LoopSpec, ScriptAgentConfig


def _node(response: str, status: str = "success") -> dict[str, Any]:
    return {"response": response, "status": status, "outcome": "succeeded"}


def _round(tag: str, ok: bool) -> dict[str, Any]:
    """A body run's result: one node, whose output is the deliverable."""
    out = json.dumps({"ok": ok, "retry": f"carry-{tag}"})
    return {
        "status": "completed",
        "results": {
            "worker": _node(out),
            "helper": _node(f"helper saw {tag}"),
        },
        "metadata": {"usage": {"totals": {}}},
        "deliverable": out,
    }


class _Child:
    def __init__(self, results: list[dict[str, Any]]) -> None:
        self._results = results
        self.inputs: list[str] = []

    async def execute(self, _config: Any, input_data: str) -> dict[str, Any]:
        self.inputs.append(input_data)
        return self._results[len(self.inputs) - 1]


class _Parent:
    def __init__(self, child: _Child) -> None:
        self._child = child

    def create_child_executor(
        self, depth: int, path: tuple[str | int, ...] = ()
    ) -> _Child:
        return self._child


def _runner(child: _Child, recorder: LoopRecorder | None) -> LoopAgentRunner:
    runner = LoopAgentRunner(
        ensemble_loader=lambda _n: EnsembleConfig(
            name="body",
            description="b",
            agents=[ScriptAgentConfig(name="worker", script="echo x")],
        ),
        parent_executor=_Parent(child),  # type: ignore[arg-type]
    )
    if recorder is not None:
        runner.attach_recorder(recorder)
    return runner


def _loop() -> LoopAgentConfig:
    return LoopAgentConfig(
        name="looper",
        loop=LoopSpec(body="body", until="${ok}", max_iterations=2, carry="${retry}"),
    )


@pytest.mark.asyncio
async def test_every_iterations_node_results_are_recorded() -> None:
    recorder = LoopRecorder()
    child = _Child([_round("one", False), _round("two", False)])

    await _runner(child, recorder).execute(_loop(), "start")

    assert [(e["loop"], e["iteration"]) for e in recorder.entries] == [
        (["looper"], 1),
        (["looper"], 2),
    ]
    first, second = (e["results"] for e in recorder.entries)
    assert json.loads(first["worker"]["response"])["retry"] == "carry-one"
    assert first["helper"]["response"] == "helper saw one"
    assert json.loads(second["worker"]["response"])["retry"] == "carry-two"
    assert second["helper"]["response"] == "helper saw two"


@pytest.mark.asyncio
async def test_recording_changes_neither_the_response_nor_the_carry() -> None:
    results = [_round("one", False), _round("two", False)]
    plain_child = _Child(list(results))
    recorded_child = _Child(list(results))

    plain = await _runner(plain_child, None).execute(_loop(), "start")
    recorded = await _runner(recorded_child, LoopRecorder()).execute(_loop(), "start")

    assert recorded == plain
    assert recorded_child.inputs == plain_child.inputs == ["start", "carry-one"]
    assert set(json.loads(plain[0])) == {
        "output",
        "iterations",
        "terminated",
        "has_errors",
    }


def test_an_oversized_response_is_cut_with_an_explicit_marker() -> None:
    recorder = LoopRecorder()
    big = "x" * 20_050  # the cap is 20,000 characters per response

    recorder.record("looper", 1, {"worker": _node(big)})

    node = recorder.entries[0]["results"]["worker"]
    assert node["truncated"] == {"response_chars": len(big)}
    assert node["response"].startswith("x" * 20_000)
    assert len(node["response"]) < len(big) + 100
    assert "truncated" in node["response"][20_000:]


def test_a_child_ensemble_result_is_kept_as_its_nested_node_results() -> None:
    recorder = LoopRecorder()
    inner = {
        "ensemble": "inner",
        "status": "completed",
        "results": {"gather": _node('{"tests": "def test_a(): pass"}')},
        "metadata": {"usage": {}},
    }

    recorder.record("looper", 1, {"dispatch": _node(json.dumps(inner))})

    node = recorder.entries[0]["results"]["dispatch"]
    assert node["results"]["gather"]["response"] == '{"tests": "def test_a(): pass"}'
    assert "metadata" not in node
    assert "response" not in node


def test_an_iteration_past_its_budget_is_cut_and_marked_not_dropped() -> None:
    recorder = LoopRecorder()
    each = 20_000
    count = 120_000 // each + 2  # the budget is 120,000 per iteration
    nodes = {f"n{i}": _node("y" * each) for i in range(count)}

    recorder.record("looper", 1, nodes)

    kept = recorder.entries[0]["results"]
    assert set(kept) == set(nodes)
    assert sum(len(n["response"]) for n in kept.values() if "truncated" not in n) <= (
        120_000
    )
    assert "truncated" in kept[f"n{count - 1}"]
    assert kept[f"n{count - 1}"]["truncated"] == {"response_chars": each}


class _RaisingRecorder(LoopRecorder):
    def record(self, loop: str, iteration: int, results: dict[str, Any]) -> None:
        raise RuntimeError("recording blew up")


@pytest.mark.asyncio
async def test_a_recorder_that_raises_changes_nothing_about_the_loop() -> None:
    results = [_round("one", False), _round("two", False)]
    plain_child = _Child(list(results))
    raising_child = _Child(list(results))

    plain = await _runner(plain_child, None).execute(_loop(), "start")
    raising = await _runner(raising_child, _RaisingRecorder()).execute(_loop(), "start")

    assert raising == plain
    assert raising_child.inputs == plain_child.inputs == ["start", "carry-one"]
    assert json.loads(raising[0])["iterations"] == 2


def test_a_failed_nodes_error_text_is_kept_and_nothing_else_new() -> None:
    recorder = LoopRecorder()
    failed = {
        "response": None,
        "status": "failed",
        "outcome": "failed",
        "error": "exit 3: boom",
        "payload": {"secret": "x"},
        "model_substituted": False,
    }

    recorder.record("looper", 1, {"worker": failed})

    assert recorder.entries[0]["results"]["worker"] == {
        "status": "failed",
        "outcome": "failed",
        "error": "exit 3: boom",
    }


def test_an_oversized_error_is_cut_and_marked() -> None:
    recorder = LoopRecorder()
    big = "e" * 20_050

    recorder.record("looper", 1, {"worker": {"status": "failed", "error": big}})

    node = recorder.entries[0]["results"]["worker"]
    assert node["error"].startswith("e" * 20_000)
    assert "truncated" in node["error"][20_000:]
    assert node["truncated"] == {"error_chars": len(big)}


def test_error_text_counts_against_the_iterations_budget() -> None:
    recorder = LoopRecorder()
    failed = {f"n{i}": {"status": "failed", "error": "e" * 20_000} for i in range(7)}

    recorder.record("looper", 1, failed)

    nodes = recorder.entries[0]["results"]
    kept = sum(min(len(node["error"]), 20_000) for node in nodes.values())
    assert kept <= 120_000 + 7 * 60  # the budget, plus the markers
    assert nodes["n6"]["truncated"] == {"error_chars": 20_000}
    assert nodes["n6"]["error"].startswith("...[truncated")


def test_child_shaped_json_whose_results_lack_a_status_is_kept_as_raw_text() -> None:
    recorder = LoopRecorder()
    answer = json.dumps(
        {
            "ensemble": "my answer",
            "status": "ok",
            "metadata": {},
            "results": {"a": {"x": 1}},
        }
    )

    recorder.record("looper", 1, {"worker": _node(answer)})

    node = recorder.entries[0]["results"]["worker"]
    assert node["response"] == answer
    assert "results" not in node


def test_an_oversized_dict_response_is_kept_as_cut_json_text() -> None:
    recorder = LoopRecorder()
    big = {"rows": ["z" * 100] * 300}  # about 30,000 characters as JSON

    recorder.record("looper", 1, {"worker": {"status": "success", "response": big}})

    node = recorder.entries[0]["results"]["worker"]
    assert isinstance(node["response"], str)
    assert node["response"].startswith('{"rows": ["zzz')
    assert "truncated" in node["response"][20_000:]
    assert node["truncated"] == {"response_chars": len(json.dumps(big, default=str))}


def test_a_small_dict_response_is_kept_as_its_json_text() -> None:
    recorder = LoopRecorder()

    recorder.record("looper", 1, {"w": {"status": "success", "response": {"a": [1]}}})

    assert recorder.entries[0]["results"]["w"]["response"] == '{"a": [1]}'


def test_a_response_that_cannot_be_serialized_does_not_fail_the_record() -> None:
    recorder = LoopRecorder()
    loop_ref: list[Any] = []
    loop_ref.append(loop_ref)

    recorder.record("looper", 1, {"w": {"status": "success", "response": loop_ref}})

    node = recorder.entries[0]["results"]["w"]
    assert "not serializable" in node["response"]


def test_model_written_json_that_looks_like_a_child_run_is_kept_as_raw_text() -> None:
    recorder = LoopRecorder()
    answer = json.dumps(
        {"ensemble": "my answer", "results": {"a": {"x": 1}}, "note": "the tests"}
    )

    recorder.record("looper", 1, {"worker": _node(answer)})

    node = recorder.entries[0]["results"]["worker"]
    assert node["response"] == answer
    assert "results" not in node


def test_json_with_status_entries_but_no_child_metadata_is_kept_as_raw_text() -> None:
    recorder = LoopRecorder()
    answer = json.dumps(
        {"ensemble": "my answer", "status": "ok", "results": {"a": {"status": "x"}}}
    )

    recorder.record("looper", 1, {"worker": _node(answer)})

    node = recorder.entries[0]["results"]["worker"]
    assert node["response"] == answer
    assert "results" not in node
