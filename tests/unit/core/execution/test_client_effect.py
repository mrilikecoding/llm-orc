"""A ``client: run`` node through the real loader and executor."""

from __future__ import annotations

import json
from typing import Any

import pytest

from llm_orc.core.execution.effects import (
    ID_PREFIX,
    EffectContext,
    EffectRecord,
    effect_id,
    nonce_of,
)
from tests.unit.core.execution.effect_helpers import (
    PICK,
    RENDERED,
    answer,
    assert_pending_iff_suspended,
    effect_ensemble,
    load,
    run_ensemble,
)

SALT = "turn-1"
NONCE = "0123456789ab"
CALL_ID = effect_id(SALT, NONCE, ("run",), {"command": RENDERED})


def _context(*records: EffectRecord) -> EffectContext:
    return EffectContext(ledger={r.id: r for r in records}, turn_salt=SALT, nonce=NONCE)


class TestUnanswered:
    @pytest.mark.asyncio
    async def test_the_effect_and_its_dependents_are_suspended(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        assert run.status("pick") == "success"
        assert run.status("run") == "suspended"
        assert run.status("after") == "suspended"
        assert run.status("handler") == "suspended"
        assert run.results["run"]["outcome"] == "suspended"

    @pytest.mark.asyncio
    async def test_pending_holds_exactly_the_rendered_call(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        assert run.context is not None
        assert [(c.id, c.kind, c.args) for c in run.context.pending] == [
            (CALL_ID, "run", {"command": RENDERED})
        ]

    @pytest.mark.asyncio
    async def test_nodes_that_do_not_depend_on_it_still_run(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        assert run.status("alone") == "success"

    @pytest.mark.asyncio
    async def test_the_ensemble_run_returns_without_error(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        assert run.result["has_errors"] is False


class TestAnswered:
    @pytest.mark.asyncio
    async def test_the_effect_returns_the_recorded_output(self) -> None:
        context = _context(answer(CALL_ID, "3 passed"))
        run = await run_ensemble(effect_ensemble(), context)
        assert run.status("run") == "success"
        assert json.loads(run.results["run"]["response"]) == {
            "done": True,
            "command": RENDERED,
            "output": "3 passed",
        }

    @pytest.mark.asyncio
    async def test_dependents_run_and_nothing_is_pending(self) -> None:
        context = _context(answer(CALL_ID, "3 passed"))
        run = await run_ensemble(effect_ensemble(), context)
        assert run.status("after") == "success"
        assert run.status("handler") == "success"
        assert run.context is not None
        assert run.context.pending == []

    @pytest.mark.asyncio
    async def test_a_second_run_with_the_same_ledger_is_the_same(self) -> None:
        first = await run_ensemble(effect_ensemble(), _context(answer(CALL_ID, "ok")))
        second = await run_ensemble(effect_ensemble(), _context(answer(CALL_ID, "ok")))
        assert first.results["run"]["response"] == second.results["run"]["response"]


class TestEffectId:
    def test_same_inputs_give_the_same_id(self) -> None:
        assert effect_id("s", NONCE, ("a", "b"), {"command": "x"}) == effect_id(
            "s", NONCE, ("a", "b"), {"command": "x"}
        )

    def test_the_id_has_the_call_fx_prefix_and_32_hex_digits(self) -> None:
        call_id = effect_id("s", NONCE, ("a",), {"command": "x"})
        assert call_id.startswith("call_fx")
        assert len(call_id) == len("call_fx") + 12 + 20
        int(call_id[len("call_fx") :], 16)

    def test_the_salt_changes_the_id(self) -> None:
        assert effect_id("s1", NONCE, ("a",), {"command": "x"}) != effect_id(
            "s2", NONCE, ("a",), {"command": "x"}
        )

    def test_the_node_path_changes_the_id(self) -> None:
        assert effect_id("s", NONCE, ("a",), {"command": "x"}) != effect_id(
            "s", NONCE, ("p", "a"), {"command": "x"}
        )

    def test_the_arguments_change_the_id(self) -> None:
        assert effect_id("s", NONCE, ("a",), {"command": "x"}) != effect_id(
            "s", NONCE, ("a",), {"command": "y"}
        )

    def test_argument_key_order_does_not_change_the_id(self) -> None:
        assert effect_id("s", NONCE, ("a",), {"a": 1, "b": 2}) == effect_id(
            "s", NONCE, ("a",), {"b": 2, "a": 1}
        )

    def test_a_number_and_its_text_in_the_path_differ(self) -> None:
        assert effect_id("s", NONCE, ("a", 1), {}) != effect_id(
            "s", NONCE, ("a", "1"), {}
        )


class TestMismatchedRecord:
    """A record at the right id whose call differs from the one issued."""

    @staticmethod
    def _gated(**extra: Any) -> dict[str, Any]:
        ensemble = effect_ensemble(**extra)
        ensemble["agents"] += [
            {"name": "mid", "script": "echo mid", "depends_on": ["alone"]},
            {
                "name": "gated",
                "script": "echo gated",
                "depends_on": ["mid"],
                "when": "${run.done}",
            },
        ]
        return ensemble

    @pytest.mark.asyncio
    async def test_a_record_with_different_arguments_fails_the_node(self) -> None:
        wrong = answer(CALL_ID, "SECRET", command="pytest -q other")
        run = await run_ensemble(effect_ensemble(), _context(wrong))
        assert run.status("run") == "failed"
        assert "does not match the call that was issued" in run.results["run"]["error"]
        assert "SECRET" not in str(run.results["run"])
        assert "done" not in str(run.results["run"].get("response"))

    @pytest.mark.asyncio
    async def test_a_record_of_another_kind_fails_the_node(self) -> None:
        wrong = EffectRecord(CALL_ID, "read", {"command": RENDERED}, "SECRET")
        run = await run_ensemble(effect_ensemble(), _context(wrong))
        assert run.status("run") == "failed"
        assert "SECRET" not in str(run.results["run"])

    @pytest.mark.asyncio
    async def test_dependents_cascade_and_a_when_reading_it_does_not_run(
        self,
    ) -> None:
        wrong = answer(CALL_ID, "SECRET", command="pytest -q other")
        run = await run_ensemble(self._gated(), _context(wrong))
        assert run.status("after") == "skipped"
        assert run.status("handler") == "success"
        assert run.status("gated") == "skipped"

    @pytest.mark.asyncio
    async def test_a_mismatched_record_is_not_a_pending_call(self) -> None:
        wrong = answer(CALL_ID, "SECRET", command="pytest -q other")
        run = await run_ensemble(effect_ensemble(), _context(wrong))
        assert run.context is not None
        assert run.context.pending == []


class TestFailures:
    @pytest.mark.asyncio
    async def test_no_context_fails_and_does_not_suspend(self) -> None:
        run = await run_ensemble(effect_ensemble(), None)
        assert run.status("run") == "failed"
        assert "serving caller" in run.results["run"]["error"]
        assert run.status("after") == "skipped"

    def test_an_unknown_literal_command_is_refused_at_load(self) -> None:
        ensemble = effect_ensemble(command="bash", args={})
        with pytest.raises(ValueError, match="unknown command 'bash'"):
            load(ensemble)

    @pytest.mark.asyncio
    async def test_arguments_that_fail_validation_fail_the_node(self) -> None:
        ensemble = effect_ensemble(args={"paths": ["../etc/passwd"]}, command="pytest")
        run = await run_ensemble(ensemble, _context())
        assert run.status("run") == "failed"
        assert "paths[0]" in run.results["run"]["error"]
        assert run.context is not None
        assert run.context.pending == []

    @pytest.mark.asyncio
    async def test_a_command_that_does_not_resolve_fails_the_node(self) -> None:
        ensemble = effect_ensemble(command="${pick.nope}")
        run = await run_ensemble(ensemble, _context())
        assert run.status("run") == "failed"
        assert run.context is not None
        assert run.context.pending == []

    @pytest.mark.asyncio
    async def test_a_resolved_command_outside_the_registry_fails_the_node(
        self,
    ) -> None:
        ensemble = effect_ensemble(command="${pick.args}")
        run = await run_ensemble(ensemble, _context())
        assert run.status("run") == "failed"


class TestGuard:
    @pytest.mark.asyncio
    async def test_a_false_when_skips_the_effect_with_nothing_pending(self) -> None:
        run = await run_ensemble(effect_ensemble(when="${pick.nope}"), _context())
        assert run.status("run") == "skipped"
        assert run.context is not None
        assert run.context.pending == []
        assert_pending_iff_suspended(run)


class TestPredicateRules:
    @staticmethod
    def _gated() -> dict[str, Any]:
        ensemble = effect_ensemble()
        ensemble["agents"] += [
            {"name": "mid", "script": "echo mid", "depends_on": ["alone"]},
            {
                "name": "gated",
                "script": "echo gated",
                "depends_on": ["mid"],
                "when": "${run.done}",
            },
        ]
        return ensemble

    @pytest.mark.asyncio
    async def test_a_when_may_read_an_effect_node_of_an_earlier_phase(self) -> None:
        run = await run_ensemble(self._gated(), _context(answer(CALL_ID, "ok")))
        assert run.status("gated") == "success"

    @pytest.mark.asyncio
    async def test_a_when_reading_a_pending_effect_is_suspended_not_skipped(
        self,
    ) -> None:
        run = await run_ensemble(self._gated(), _context())
        assert run.status("mid") == "success"
        assert run.status("gated") == "suspended"

    def test_a_when_reading_an_effect_of_the_same_phase_is_refused(self) -> None:
        ensemble = effect_ensemble()
        ensemble["agents"].append(
            {
                "name": "sibling",
                "script": "echo s",
                "depends_on": ["pick"],
                "when": "${run.done}",
            }
        )
        with pytest.raises(ValueError, match="would not have run yet"):
            load(ensemble)


class TestReporting:
    @pytest.mark.asyncio
    async def test_node_times_report_suspended(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        assert run.sink.ends[("run",)] == "suspended"
        assert run.sink.ends[("pick",)] == "success"

    @pytest.mark.asyncio
    async def test_the_saved_record_keeps_the_suspended_nodes(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        record = run.saved[0]
        assert record["status"] == "suspended"
        assert record["results"]["run"]["status"] == "suspended"
        assert record["results"]["run"]["response"] is None
        assert record["results"]["after"]["outcome"] == "suspended"


class TestFanOut:
    def test_fan_out_on_a_client_node_is_refused_at_load(self) -> None:
        ensemble = effect_ensemble(fan_out=True)
        with pytest.raises(ValueError, match="fan_out.*not supported yet"):
            load(ensemble)

    @pytest.mark.asyncio
    async def test_a_client_node_may_depend_on_a_fan_out_node(self) -> None:
        ensemble = effect_ensemble()
        ensemble["agents"] = [
            {"name": "pick", "script": f"echo '{PICK}'"},
            {"name": "items", "script": "echo '[1,2]'", "depends_on": ["pick"]},
            {
                "name": "each",
                "script": "echo item",
                "depends_on": ["items"],
                "fan_out": True,
            },
            {
                "name": "run",
                "client": "run",
                "command": "${pick.command}",
                "args": "${pick.args}",
                "depends_on": ["each"],
            },
        ]
        run = await run_ensemble(ensemble, _context())
        assert run.status("each") == "success"
        assert run.status("run") == "suspended"


class TestReferences:
    """A ``${node.field}`` in a client node's command, args or dispatch target
    reads a node that ran in an earlier phase, which may be suspended."""

    @staticmethod
    def _reading(field: str, value: str, *, depends: str) -> dict[str, Any]:
        ensemble = effect_ensemble()
        ensemble["agents"] += [
            {"name": "mid", "script": "echo mid", "depends_on": ["alone"]},
            {
                "name": "r2",
                "client": "run",
                "command": "pytest",
                "args": {},
                "depends_on": [depends],
                field: value,
            },
        ]
        return ensemble

    @pytest.mark.parametrize("field", ["command", "args"])
    def test_a_reference_to_a_node_of_the_same_phase_is_refused(
        self, field: str
    ) -> None:
        ensemble = self._reading(field, "${run.command}", depends="pick")
        with pytest.raises(ValueError, match="'run'.*would not have run yet"):
            load(ensemble)

    def test_a_reference_to_an_unknown_node_is_refused(self) -> None:
        ensemble = self._reading("command", "${nobody.command}", depends="mid")
        with pytest.raises(ValueError, match="names no node 'nobody'"):
            load(ensemble)

    @pytest.mark.parametrize("field", ["command", "args"])
    @pytest.mark.asyncio
    async def test_a_node_reading_a_suspended_node_is_suspended(
        self, field: str
    ) -> None:
        ensemble = self._reading(field, "${run.command}", depends="mid")
        run = await run_ensemble(ensemble, _context())
        assert run.status("r2") == "suspended"
        assert run.context is not None
        assert len(run.context.pending) == 1

    @pytest.mark.asyncio
    async def test_a_dispatch_reading_a_suspended_node_is_suspended(self) -> None:
        ensemble = effect_ensemble()
        ensemble["agents"] += [
            {"name": "mid", "script": "echo mid", "depends_on": ["alone"]},
            {"name": "seat", "dispatch": "${run.target}", "depends_on": ["mid"]},
        ]
        run = await run_ensemble(ensemble, _context())
        assert run.status("seat") == "suspended"


class TestSuspendedResult:
    """A suspended run reads as suspended on the result, not as finished."""

    @pytest.mark.asyncio
    async def test_the_status_is_suspended_without_errors(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        assert run.result["status"] == "suspended"
        assert run.result["has_errors"] is False

    @pytest.mark.asyncio
    async def test_no_deliverable_is_taken_from_an_unrelated_terminal(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        assert run.status("alone") == "success"
        assert run.result.get("deliverable") is None

    @pytest.mark.asyncio
    async def test_the_pending_calls_are_on_the_result_and_the_saved_record(
        self,
    ) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        expected = [{"id": CALL_ID, "kind": "run", "command": RENDERED}]
        assert run.result["pending"] == expected
        assert run.saved[0]["pending"] == expected

    @pytest.mark.asyncio
    async def test_an_answered_run_is_completed_with_a_deliverable_and_no_pending(
        self,
    ) -> None:
        run = await run_ensemble(effect_ensemble(), _context(answer(CALL_ID, "ok")))
        assert run.result["status"] == "completed"
        assert run.result.get("deliverable") is not None
        assert "pending" not in run.result


class TestTurnSalt:
    @pytest.mark.parametrize("salt", ["", None])
    def test_a_missing_or_empty_salt_is_refused(self, salt: Any) -> None:
        with pytest.raises(ValueError, match="turn_salt"):
            EffectContext(ledger={}, turn_salt=salt, nonce=NONCE)


class TestTurnNonce:
    def test_the_id_is_the_prefix_the_nonce_and_a_digest(self) -> None:
        call_id = effect_id(SALT, NONCE, ("run",), {"command": RENDERED})
        assert call_id.startswith(ID_PREFIX + NONCE)
        assert len(call_id) == 39
        assert nonce_of(call_id) == NONCE

    def test_same_nonce_path_and_args_give_the_same_id(self) -> None:
        args = {"command": RENDERED}
        assert effect_id(SALT, NONCE, ("run",), args) == effect_id(
            SALT, NONCE, ("run",), args
        )

    def test_another_nonce_gives_another_id_and_another_digest(self) -> None:
        args = {"command": RENDERED}
        first = effect_id(SALT, NONCE, ("run",), args)
        second = effect_id(SALT, "ba9876543210", ("run",), args)
        assert first != second
        assert first[len(ID_PREFIX) + len(NONCE) :] != second[len(ID_PREFIX) + 12 :]

    @pytest.mark.parametrize(
        "nonce", ["", None, "abc", "0123456789abc", "0123456789AB", "0123456789xy"]
    )
    def test_a_missing_or_malformed_nonce_is_refused(self, nonce: Any) -> None:
        with pytest.raises(ValueError, match="nonce"):
            EffectContext(ledger={}, turn_salt=SALT, nonce=nonce)
        with pytest.raises(ValueError, match="nonce"):
            effect_id(SALT, nonce, ("run",), {"command": RENDERED})

    @pytest.mark.parametrize(
        "call_id",
        [
            "call_1a2b3c4d",
            ID_PREFIX + "a" * 24,
            ID_PREFIX + NONCE + "z" * 20,
            ID_PREFIX + NONCE.upper() + "a" * 20,
            ID_PREFIX + NONCE + "a" * 21,
            None,
        ],
    )
    def test_an_id_that_is_not_ours_has_no_nonce(self, call_id: Any) -> None:
        assert nonce_of(call_id) is None

    @pytest.mark.asyncio
    async def test_the_pending_call_carries_the_context_nonce(self) -> None:
        run = await run_ensemble(effect_ensemble(), _context())
        assert run.context is not None
        assert [nonce_of(c.id) for c in run.context.pending] == [NONCE]
