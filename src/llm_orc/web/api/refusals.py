"""How a refused CRUD call is answered over REST."""

from collections.abc import Awaitable
from typing import Any

from fastapi import HTTPException

from llm_orc.services.handlers.scope import NotFoundInScopeError


async def crud_result(call: Awaitable[dict[str, Any]]) -> dict[str, Any]:
    """Await a CRUD call, mapping the caller's mistakes to client errors.

    The handlers refuse with ``ValueError``: a name that is nowhere is 404,
    anything else the caller got wrong (unknown key, invalid result,
    symlinked target, wrong scope, bad name) is 400. The message is kept.
    """
    try:
        return await call
    except NotFoundInScopeError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
