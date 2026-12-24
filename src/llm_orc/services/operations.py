"""An operation a caller can run, declared once."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from inspect import Parameter, Signature
from typing import Annotated, Any

from pydantic import BaseModel, Field
from pydantic.fields import FieldInfo

from llm_orc.services.orchestra_service import OrchestraService


@dataclass(frozen=True)
class Operation:
    """A name, what the caller fills in, and who does it.

    ``handler`` reads ``input``'s field names from a plain dict and raises
    ``ValueError`` for what the caller got wrong.
    """

    name: str
    description: str
    input: type[BaseModel]
    handler: Callable[[OrchestraService, dict[str, Any]], Awaitable[dict[str, Any]]]

    def check(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """The handler's arguments, or pydantic's ``ValidationError``. Both
        doors come through here, so ``input``'s rules are the same on each."""
        return self.input.model_validate(arguments).model_dump()


def parameter(name: str, field: FieldInfo) -> Parameter:
    """A signature parameter for ``field``.

    It carries the annotation, description and default only: a ``FieldInfo``
    with a ``default_factory`` cannot be passed on.
    """
    default = (
        Parameter.empty
        if field.is_required()
        else field.get_default(call_default_factory=True)
    )
    # Typed Any: the annotation is a value here, which mypy cannot read as a type.
    annotated: Any = Annotated
    annotation = annotated[field.annotation, Field(description=field.description)]
    return Parameter(
        name, Parameter.KEYWORD_ONLY, default=default, annotation=annotation
    )


def declare(
    function: Callable[..., Any],
    name: str,
    parameters: Sequence[Parameter],
    returns: Any,
) -> None:
    """Give a ``**kwargs`` function the name and signature a framework reads."""
    function.__name__ = name
    vars(function)["__signature__"] = Signature(parameters, return_annotation=returns)
