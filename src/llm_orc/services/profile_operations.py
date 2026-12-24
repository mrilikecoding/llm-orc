"""The operations on model profiles."""

from pydantic import BaseModel, ConfigDict, Field

from llm_orc.services.handlers.profile_settings import ProfileSettings
from llm_orc.services.handlers.scope import Scope
from llm_orc.services.operations import Operation

_HELD_IN = 'Which scope holds the item: "project" (default) or "global"'


class ListProfilesInput(BaseModel):
    provider: str | None = Field(None, description="Optional provider to filter by")


class CreateProfileInput(ProfileSettings):
    name: str = Field(description="Profile name")
    provider: str = Field(
        description="Provider name (llama-server, anthropic-api, etc.)"
    )
    model: str = Field(description="Model identifier")
    scope: Scope = Field(
        "project", description='Where to write: "project" (default) or "global"'
    )


class ProfileChanges(ProfileSettings):
    # A profile file may hold settings beyond the declared ones.
    model_config = ConfigDict(extra="allow")


class UpdateProfileInput(BaseModel):
    name: str = Field(description="Profile name to update")
    changes: ProfileChanges = Field(description="Changes to apply")
    scope: Scope = Field("project", description=_HELD_IN)


class DeleteProfileInput(BaseModel):
    name: str = Field(description="Profile name to delete")
    confirm: bool = Field(False, description="Must be True to actually delete")
    scope: Scope = Field("project", description=_HELD_IN)


PROFILE_OPERATIONS = (
    Operation(
        "list_profiles",
        "List all model profiles.",
        ListProfilesInput,
        lambda service, arguments: service.list_profiles_tool(arguments),
    ),
    Operation(
        "create_profile",
        "Create a new model profile.",
        CreateProfileInput,
        lambda service, arguments: service.create_profile(arguments),
    ),
    Operation(
        "update_profile",
        "Update an existing profile.",
        UpdateProfileInput,
        lambda service, arguments: service.update_profile(arguments),
    ),
    Operation(
        "delete_profile",
        "Delete a model profile.",
        DeleteProfileInput,
        lambda service, arguments: service.delete_profile(arguments),
    ),
)
