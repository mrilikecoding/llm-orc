"""MCP tools built from operations."""

from collections.abc import Callable, Sequence
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ContentBlock

from llm_orc.services.operations import Operation, declare, parameter
from llm_orc.services.orchestra_service import OrchestraService


class OperationMCP(FastMCP):
    """A FastMCP whose operation tools refuse an argument they do not
    declare, which FastMCP would drop. Other tools are unchanged."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._declared: dict[str, frozenset[str]] = {}

    def add_operation(
        self, operation: Operation, service: Callable[[], OrchestraService]
    ) -> None:
        """Register one operation. ``service`` is called on every call."""

        async def tool(**arguments: Any) -> dict[str, Any]:
            checked = operation.input.model_validate(arguments)
            sent = checked.model_dump(exclude_unset=True)
            return await operation.handler(service(), sent)

        fields = operation.input.model_fields
        parameters = [parameter(name, field) for name, field in fields.items()]
        declare(tool, operation.name, parameters, dict[str, Any])
        self._declared[operation.name] = frozenset(fields)
        self.add_tool(tool, description=operation.description)

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> Sequence[ContentBlock] | dict[str, Any]:
        declared = self._declared.get(name)
        if declared is not None and (unknown := arguments.keys() - declared):
            raise ToolError(f"Unknown argument: {', '.join(sorted(unknown))}")
        return await super().call_tool(name, arguments)
