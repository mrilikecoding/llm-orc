"""The operations on scripts."""

from typing import Any

from pydantic import BaseModel, Field

from llm_orc.services.handlers.scope import Scope
from llm_orc.services.operations import Operation

_NAME = (
    "A script's name: what an ensemble writes in script:, with its folders "
    'and its ending, such as "cat/who.py"'
)
_SCOPE = 'Which scripts folder: "project" (default) or "global"'


class ListScriptsInput(BaseModel):
    category: str | None = Field(
        None, description="List only the names that start with this folder"
    )


class GetScriptInput(BaseModel):
    name: str = Field(description=_NAME)


class TestScriptInput(BaseModel):
    name: str = Field(description=_NAME)
    input: str = Field("", description="The input text a run would be given")
    parameters: dict[str, Any] | None = Field(
        None, description="The parameters the agent would declare"
    )


class CreateScriptInput(BaseModel):
    name: str = Field(description=f"{_NAME}; it must end in .py")
    template: str = Field("basic", description="Template: basic or extraction")
    scope: Scope = Field("project", description=_SCOPE)


class DeleteScriptInput(BaseModel):
    name: str = Field(description=_NAME)
    confirm: bool = Field(False, description="Must be True to actually delete")
    scope: Scope = Field("project", description=_SCOPE)


SCRIPT_OPERATIONS = (
    Operation(
        "list_scripts",
        "List the scripts in the scripts folders a run searches.",
        ListScriptsInput,
        lambda service, arguments: service.list_scripts(arguments),
    ),
    Operation(
        "get_script",
        "Read one script: the file a run would use, and its source.",
        GetScriptInput,
        lambda service, arguments: service.get_script(arguments),
    ),
    Operation(
        "test_script",
        "Run one script on the file and input a run would use.",
        TestScriptInput,
        lambda service, arguments: service.test_script(arguments),
    ),
    Operation(
        "create_script",
        "Create a new Python script from a template.",
        CreateScriptInput,
        lambda service, arguments: service.create_script(arguments),
    ),
    Operation(
        "delete_script",
        "Delete one script.",
        DeleteScriptInput,
        lambda service, arguments: service.delete_script(arguments),
    ),
)
