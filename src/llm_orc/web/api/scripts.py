"""Scripts API endpoints.

The routes for the script operations.
"""

from fastapi import APIRouter
from starlette.convertors import PathConvertor, register_url_convertor

from llm_orc.services.script_operations import SCRIPT_OPERATIONS
from llm_orc.web.api import get_orchestra_service
from llm_orc.web.api.operation_routes import Route, add_operation_routes


class _ScriptName(PathConvertor):
    """A script's name keeps its slashes and is never empty."""

    regex = ".+"


register_url_convertor("script_name", _ScriptName())

router = APIRouter(prefix="/api/scripts", tags=["scripts"])

add_operation_routes(
    router,
    SCRIPT_OPERATIONS,
    [
        Route("GET", "", "list_scripts"),
        Route("GET", "/{name:script_name}", "get_script"),
        Route("POST", "/{name:script_name}/test", "test_script"),
    ],
    get_orchestra_service,
)
