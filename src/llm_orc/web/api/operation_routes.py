"""REST routes built from operations."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from inspect import Parameter
from typing import Any, cast

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from pydantic.fields import FieldInfo
from starlette.routing import compile_path

from llm_orc.services.operations import Operation, declare, parameter
from llm_orc.services.orchestra_service import OrchestraService
from llm_orc.web.api.refusals import crud_result

_METHODS_WITH_A_BODY = ("POST", "PUT")


@dataclass(frozen=True)
class Route:
    """Where an operation answers.

    A field named in ``path`` comes from the path. ``returns`` answers with
    that key of the result alone. ``flatten`` takes that field's declared
    settings at the top level of the request. A DELETE is its own
    confirmation: ``confirm`` is passed as true and not offered.
    """

    method: str
    path: str
    operation: str
    returns: str | None = None
    flatten: str | None = None


def add_operation_routes(
    router: APIRouter,
    operations: Sequence[Operation],
    routes: Sequence[Route],
    service: Callable[[], OrchestraService],
) -> None:
    """Add each route's endpoint. ``service`` is called on every request."""
    by_name = {operation.name: operation for operation in operations}
    for route in routes:
        operation = by_name[route.operation]
        in_path = list(compile_path(route.path)[2])
        offered = _offered(operation, route, in_path)
        takes_body = route.method in _METHODS_WITH_A_BODY and bool(offered)
        parameters = [parameter(n, operation.input.model_fields[n]) for n in in_path]
        if takes_body:
            parameters.append(_body(operation, offered))
        else:
            parameters.extend(parameter(n, f) for n, f in offered.items())
        endpoint = _endpoint(operation, route, service)
        returns = list[dict[str, Any]] if route.returns else dict[str, Any]
        declare(endpoint, operation.name, parameters, returns)
        query = set() if takes_body else set(offered)
        router.add_api_route(
            route.path,
            endpoint,
            methods=[route.method],
            description=operation.description,
            dependencies=[Depends(_refuse_strays(query, takes_body))],
        )


def _offered(
    operation: Operation, route: Route, in_path: list[str]
) -> dict[str, FieldInfo]:
    """The fields a caller sends in the query or the body."""
    withheld = {*in_path, "confirm"} if route.method == "DELETE" else set(in_path)
    fields = {
        name: field
        for name, field in operation.input.model_fields.items()
        if name not in withheld
    }
    if route.flatten:
        fields.update(_settings(fields.pop(route.flatten)))
    return fields


def _settings(field: FieldInfo) -> dict[str, FieldInfo]:
    return cast(type[BaseModel], field.annotation).model_fields


def _body(operation: Operation, fields: dict[str, FieldInfo]) -> Parameter:
    title = operation.name.title().replace("_", "")
    definitions: dict[str, Any] = {n: (f.annotation, f) for n, f in fields.items()}
    model = create_model(
        f"{title}Request", __config__=ConfigDict(extra="forbid"), **definitions
    )
    return Parameter("body", Parameter.KEYWORD_ONLY, annotation=model)


def _endpoint(
    operation: Operation, route: Route, service: Callable[[], OrchestraService]
) -> Callable[..., Awaitable[Any]]:
    async def endpoint(**values: Any) -> Any:
        try:
            arguments = operation.check(_arguments(operation, route, values))
        except ValidationError as e:
            raise RequestValidationError(e.errors()) from e
        result = await crud_result(operation.handler(service(), arguments))
        return result[route.returns] if route.returns else result

    return endpoint


def _arguments(
    operation: Operation, route: Route, values: dict[str, Any]
) -> dict[str, Any]:
    """What the caller sent. A null in the body was not sent."""
    arguments = values
    if body := values.pop("body", None):
        arguments |= body.model_dump(exclude_none=True, exclude_unset=True)
    if route.flatten:
        names = _settings(operation.input.model_fields[route.flatten]).keys()
        arguments[route.flatten] = {
            name: arguments.pop(name) for name in names & arguments.keys()
        }
    if route.method == "DELETE":
        arguments["confirm"] = True
    return arguments


def _refuse_strays(
    query: set[str], takes_body: bool
) -> Callable[[Request], Awaitable[None]]:
    """Answer 422 to a query key or a body the route does not take, both of
    which FastAPI would ignore."""

    async def check(request: Request) -> None:
        strays: list[tuple[str, ...]] = [
            ("query", key) for key in request.query_params if key not in query
        ]
        if not takes_body and await request.body():
            strays.append(("body",))
        if strays:
            raise RequestValidationError(
                [
                    {
                        "type": "extra_forbidden",
                        "loc": location,
                        "msg": "Extra inputs are not permitted",
                    }
                    for location in strays
                ]
            )

    return check
