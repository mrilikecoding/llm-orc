"""The operations on model profiles."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm_orc.services.handlers.profile_settings import (
    MODEL_DESCRIPTION,
    PROVIDER_DESCRIPTION,
    ProfileSettings,
)
from llm_orc.services.handlers.scope import Scope
from llm_orc.services.operations import Operation

_HELD_IN = 'Which scope holds the item: "project" (default) or "global"'


class ListProfilesInput(BaseModel):
    provider: str | None = Field(None, description="Optional provider to filter by")


class CreateProfileInput(ProfileSettings):
    name: str = Field(description="Profile name")
    provider: str = Field(description=PROVIDER_DESCRIPTION)
    model: str = Field(description=MODEL_DESCRIPTION)
    scope: Scope = Field(
        "project", description='Where to write: "project" (default) or "global"'
    )


class ProfileChanges(ProfileSettings):
    # A profile file may hold settings beyond the declared ones.
    model_config = ConfigDict(extra="allow")


class UpdateProfileInput(BaseModel):
    name: str = Field(description="Profile name to update")
    changes: ProfileChanges = Field(
        description="Settings to change. A key beyond the declared settings is "
        "written as given, unless it names an argument of this call"
    )
    scope: Scope = Field("project", description=_HELD_IN)

    @field_validator("changes")
    @classmethod
    def _holds_no_argument_of_the_call(cls, changes: ProfileChanges) -> ProfileChanges:
        misplaced = cls.model_fields.keys() & (changes.model_extra or {}).keys()
        if misplaced:
            raise ValueError(
                "these are arguments of the call, to be passed beside changes, "
                f"not inside it: {', '.join(sorted(misplaced))}"
            )
        return changes


class DeleteProfileInput(BaseModel):
    name: str = Field(description="Profile name to delete")
    confirm: bool = Field(False, description="Must be True to actually delete")
    scope: Scope = Field("project", description=_HELD_IN)


PROFILE_OPERATIONS = (
    Operation(
        "list_profiles",
        "List the model profiles a run can use, each with the path of the file "
        "that defines it.",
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
