"""The operations on saved runs."""

from pydantic import BaseModel, Field

from llm_orc.core.execution.artifact_manager import RUN_TIMESTAMP
from llm_orc.services.operations import Operation

# A run's id, told from an ensemble's name by the timestamp it ends in.
RUN_ID = rf".+/{RUN_TIMESTAMP}/?"

_ENSEMBLE = 'An ensemble\'s name with its folders, such as "grp/nested"'
_RUN_ID = (
    "A run's id: its ensemble's name with its folders, a slash, and the run's timestamp"
)
_RUN_TO_READ = f'{_RUN_ID}; "latest" in the timestamp\'s place means the newest run'


class ListArtifactsInput(BaseModel):
    pass


class ListArtifactRunsInput(BaseModel):
    ensemble_name: str = Field(description=_ENSEMBLE)


class ReadArtifactInput(BaseModel):
    artifact_id: str = Field(description=_RUN_TO_READ)


class DeleteArtifactInput(BaseModel):
    artifact_id: str = Field(description=_RUN_ID)
    confirm: bool = Field(False, description="Must be True to actually delete")


class CleanupArtifactsInput(BaseModel):
    ensemble_name: str | None = Field(
        None, description=f"{_ENSEMBLE}; leave out to cover every ensemble"
    )
    older_than_days: int = Field(30, description="Delete runs older than this")
    dry_run: bool = Field(True, description="If True, preview without deleting")


ARTIFACT_OPERATIONS = (
    Operation(
        "list_artifacts",
        "List the ensembles that have saved runs.",
        ListArtifactsInput,
        lambda service, arguments: service.list_artifacts(),
    ),
    Operation(
        "list_artifact_runs",
        "List the saved runs of one ensemble, newest first.",
        ListArtifactRunsInput,
        lambda service, arguments: service.list_artifact_runs(
            arguments.get("ensemble_name", "")
        ),
    ),
    Operation(
        "read_artifact",
        "Read one saved run: when it ran, its status, and each agent's result.",
        ReadArtifactInput,
        lambda service, arguments: service.open_artifact(
            arguments.get("artifact_id", "")
        ),
    ),
    Operation(
        "analyze_execution",
        "Count a saved run's successful and failed agents.",
        ReadArtifactInput,
        lambda service, arguments: service.analyze_execution(arguments),
    ),
    Operation(
        "delete_artifact",
        "Delete one saved run.",
        DeleteArtifactInput,
        lambda service, arguments: service.delete_artifact(arguments),
    ),
    Operation(
        "cleanup_artifacts",
        "Delete saved runs older than a number of days.",
        CleanupArtifactsInput,
        lambda service, arguments: service.cleanup_artifacts(arguments),
    ),
)
