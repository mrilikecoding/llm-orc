"""A suspended run skips output validation, as it skips the deliverable."""

from __future__ import annotations

import pytest

from llm_orc.core.execution.effects import EffectContext
from tests.unit.core.execution.effect_helpers import effect_ensemble, run_ensemble

VALIDATION = {"semantic": {"enabled": False}}


class TestSuspendedRunValidation:
    @pytest.mark.asyncio
    async def test_a_suspended_run_returns_its_result_without_validating(self) -> None:
        ensemble = effect_ensemble()
        ensemble["validation"] = VALIDATION
        run = await run_ensemble(
            ensemble, EffectContext(ledger={}, turn_salt="s", nonce="0123456789ab")
        )
        assert run.result["status"] == "suspended"
        assert run.result.get("validation_result") is None
        assert len(run.saved) == 1
        assert run.saved[0]["status"] == "suspended"


class TestFailedNodeValidation:
    @pytest.mark.asyncio
    async def test_a_failed_node_does_not_abort_execute(self) -> None:
        ensemble = {
            "name": "failing",
            "description": "one node exits 1",
            "validation": VALIDATION,
            "agents": [
                {"name": "ok", "script": "echo fine"},
                {"name": "bad", "script": "exit 1"},
            ],
        }
        run = await run_ensemble(ensemble, None)
        assert run.result["status"] == "completed_with_errors"
        assert run.results["bad"]["status"] == "failed"
