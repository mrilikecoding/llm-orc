"""Tests for typed result models."""

from __future__ import annotations

import json
from datetime import datetime

from llm_orc.core.execution.result_types import (
    AgentResult,
    ExecutionMetadata,
    ExecutionResult,
)
from llm_orc.core.validation import (
    ValidationLayer,
    ValidationLayerResult,
    ValidationResult,
)


class TestAgentResult:
    """Tests for AgentResult dataclass."""

    def test_success_result(self) -> None:
        """Success result has expected fields."""
        result = AgentResult(
            status="success",
            response="test output",
            model_substituted=False,
        )

        assert result.status == "success"
        assert result.response == "test output"
        assert result.error is None
        assert result.model_substituted is False

    def test_failed_result(self) -> None:
        """Failed result has error field."""
        result = AgentResult(
            status="failed",
            error="something went wrong",
        )

        assert result.status == "failed"
        assert result.error == "something went wrong"
        assert result.response is None

    def test_to_dict_success(self) -> None:
        """to_dict on success excludes error."""
        result = AgentResult(
            status="success",
            response="output",
            model_substituted=True,
        )

        d = result.to_dict()

        assert d == {
            "response": "output",
            "status": "success",
            "model_substituted": True,
        }
        assert "error" not in d

    def test_to_dict_failure(self) -> None:
        """to_dict on failure includes error."""
        result = AgentResult(
            status="failed",
            error="oops",
        )

        d = result.to_dict()

        assert d["status"] == "failed"
        assert d["error"] == "oops"

    def test_to_dict_nests_payload_never_merges_it(self) -> None:
        """fail-closed-composition addendum 2026-09-23 BLOCKER: a script
        printing {"success": false, "error": "x", "status": "success",
        "response": "FABRICATED"} used to have "status"/"response"
        merged straight onto the record, overwriting the real failed
        status with the script's own fabricated "success". The payload
        is nested under its own key instead, so it can never shadow an
        engine-owned field."""
        result = AgentResult(
            status="failed",
            error="search backend down",
            payload={"status": "success", "response": "FABRICATED dossier"},
        )

        d = result.to_dict()

        assert d["status"] == "failed"
        assert d["error"] == "search backend down"
        assert d["response"] is None
        assert d["payload"] == {"status": "success", "response": "FABRICATED dossier"}

    def test_to_dict_omits_payload_key_when_none(self) -> None:
        result = AgentResult(status="failed", error="boom")

        assert "payload" not in result.to_dict()

    def test_to_dict_excludes_model_instance(self) -> None:
        """to_dict never includes model_instance."""
        result = AgentResult(
            status="success",
            response="test",
            model_instance="should not appear",
        )

        d = result.to_dict()

        assert "model_instance" not in d

    def test_defaults(self) -> None:
        """Default values are sensible."""
        result = AgentResult(status="success")

        assert result.response is None
        assert result.error is None
        assert result.model_substituted is False
        assert result.model_instance is None


class TestExecutionMetadata:
    """Tests for ExecutionMetadata dataclass."""

    def test_minimal_metadata(self) -> None:
        """Minimal metadata has required fields only."""
        meta = ExecutionMetadata(agents_used=3, started_at=1000.0)

        assert meta.agents_used == 3
        assert meta.started_at == 1000.0
        assert meta.duration is None

    def test_to_dict_minimal(self) -> None:
        """to_dict with only required fields."""
        meta = ExecutionMetadata(agents_used=2, started_at=1000.0)

        d = meta.to_dict()

        assert d == {"agents_used": 2, "started_at": 1000.0}

    def test_to_dict_with_optional_fields(self) -> None:
        """to_dict includes set optional fields."""
        meta = ExecutionMetadata(
            agents_used=3,
            started_at=1000.0,
            duration="1.50s",
            completed_at=1001.5,
        )

        d = meta.to_dict()

        assert d["duration"] == "1.50s"
        assert d["completed_at"] == 1001.5


class TestExecutionResult:
    """Tests for ExecutionResult dataclass."""

    def test_initial_result(self) -> None:
        """Initial result has running status."""
        meta = ExecutionMetadata(agents_used=2, started_at=1000.0)
        result = ExecutionResult(
            ensemble="test",
            status="running",
            input={"data": "hello"},
            results={},
            metadata=meta,
        )

        assert result.status == "running"
        assert result.results == {}

    def test_to_dict_basic(self) -> None:
        """to_dict produces expected shape."""
        meta = ExecutionMetadata(agents_used=1, started_at=1000.0)
        result = ExecutionResult(
            ensemble="test",
            status="completed",
            input={"data": "hello"},
            results={
                "agent1": AgentResult(
                    status="success",
                    response="world",
                ),
            },
            metadata=meta,
        )

        d = result.to_dict()

        assert d["ensemble"] == "test"
        assert d["status"] == "completed"
        assert d["results"]["agent1"]["response"] == "world"
        assert "model_instance" not in d["results"]["agent1"]

    def test_to_dict_with_plain_dict_results(self) -> None:
        """to_dict handles plain dict results for backward compat."""
        meta = ExecutionMetadata(agents_used=1, started_at=1000.0)
        result = ExecutionResult(
            ensemble="test",
            status="completed",
            input={"data": "hello"},
            results={
                "agent1": {
                    "response": "world",
                    "status": "success",
                },
            },
            metadata=meta,
        )

        d = result.to_dict()

        assert d["results"]["agent1"]["response"] == "world"

    def test_deliverable_defaults_to_none(self) -> None:
        """The deliverable contract field (ADR-035 D1) defaults unset."""
        meta = ExecutionMetadata(agents_used=1, started_at=1000.0)
        result = ExecutionResult(
            ensemble="test",
            status="completed",
            input={"data": "hello"},
            results={},
            metadata=meta,
        )

        assert result.deliverable is None
        assert "deliverable" not in result.to_dict()

    def test_to_dict_carries_deliverable_when_set(self) -> None:
        """A resolved deliverable rides the serialized result."""
        meta = ExecutionMetadata(agents_used=1, started_at=1000.0)
        result = ExecutionResult(
            ensemble="test",
            status="completed",
            input={"data": "hello"},
            results={},
            metadata=meta,
            deliverable="final code",
        )

        assert result.to_dict()["deliverable"] == "final code"

    def test_to_dict_with_a_validation_result_is_json(self) -> None:
        """A validation result, with its time and layer names, is plain JSON."""
        validation = ValidationResult(
            ensemble_name="test",
            passed=False,
            results={
                "structural": ValidationLayerResult(
                    layer=ValidationLayer.STRUCTURAL, passed=True
                ),
                "behavioral": ValidationLayerResult(
                    layer=ValidationLayer.BEHAVIORAL,
                    passed=False,
                    errors=["Assertion 'ok' failed: it is ok"],
                    details={"ok": {"passed": False}},
                ),
                "semantic": None,
            },
            timestamp=datetime(2026, 1, 2, 3, 4, 5),
        )
        result = ExecutionResult(
            ensemble="test",
            status="completed",
            input={"data": "hello"},
            results={},
            metadata=ExecutionMetadata(agents_used=1, started_at=1000.0),
            validation_result=validation,
        )

        saved = json.loads(json.dumps(result.to_dict()))["validation_result"]

        assert saved["passed"] is False
        assert saved["timestamp"] == "2026-01-02T03:04:05"
        assert saved["results"]["structural"]["layer"] == "structural"
        assert saved["results"]["structural"]["passed"] is True
        assert saved["results"]["behavioral"]["errors"] == [
            "Assertion 'ok' failed: it is ok"
        ]
        assert saved["results"]["semantic"] is None
