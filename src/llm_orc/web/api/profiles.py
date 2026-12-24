"""Profiles API endpoints.

The routes for the profile operations.
"""

from fastapi import APIRouter

from llm_orc.services.profile_operations import PROFILE_OPERATIONS
from llm_orc.web.api import get_orchestra_service
from llm_orc.web.api.operation_routes import Route, add_operation_routes

router = APIRouter(prefix="/api/profiles", tags=["profiles"])

add_operation_routes(
    router,
    PROFILE_OPERATIONS,
    [
        Route("GET", "", "list_profiles", returns="profiles"),
        Route("POST", "", "create_profile"),
        Route("PUT", "/{name}", "update_profile", flatten="changes"),
        Route("DELETE", "/{name}", "delete_profile"),
    ],
    # Resolved on each request, through this module's name.
    lambda: get_orchestra_service(),
)
