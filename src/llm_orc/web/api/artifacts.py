"""Artifacts API endpoints.

The routes for the artifact operations.
"""

from fastapi import APIRouter
from starlette.convertors import Convertor, register_url_convertor

from llm_orc.core.execution.artifact_manager import RUN_TIMESTAMP
from llm_orc.services.artifact_operations import ARTIFACT_OPERATIONS
from llm_orc.web.api import get_orchestra_service
from llm_orc.web.api.operation_routes import Route, add_operation_routes


class _Text(Convertor[str]):
    """A path value that keeps its slashes; a subclass says what it matches."""

    def convert(self, value: str) -> str:
        return value

    def to_string(self, value: str) -> str:
        return value


class _RunId(_Text):
    regex = rf".+/{RUN_TIMESTAMP}/?"


class _EnsembleName(_Text):
    regex = ".+"


# Names hold slashes. A GET path that ends in a slash and a run's timestamp is
# a run; any other is an ensemble. The ensemble's is not empty, so that
# ``/api/artifacts/`` is still no ensemble.
register_url_convertor("run_id", _RunId())
register_url_convertor("ensemble_name", _EnsembleName())

router = APIRouter(prefix="/api/artifacts", tags=["artifacts"])

add_operation_routes(
    router,
    ARTIFACT_OPERATIONS,
    [
        Route("GET", "", "list_artifacts", returns="ensembles"),
        Route("GET", "/{artifact_id:run_id}", "read_artifact"),
        Route(
            "GET",
            "/{ensemble_name:ensemble_name}",
            "list_artifact_runs",
            returns="runs",
        ),
        Route("DELETE", "/{artifact_id:path}", "delete_artifact"),
        Route("POST", "/{artifact_id:path}/analyze", "analyze_execution"),
    ],
    get_orchestra_service,
)
