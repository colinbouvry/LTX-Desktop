"""Route handlers for /api/storyboard/inbox: a storyboard the MCP server sends to the app."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends

from api_types import StatusResponse
from app_handler import AppHandler
from state import get_state_service

router = APIRouter(prefix="/api", tags=["storyboard"])


@router.get("/storyboard/inbox", response_model=dict[str, Any] | None)
def route_get_storyboard_inbox(handler: AppHandler = Depends(get_state_service)) -> dict[str, Any] | None:
    return handler.storyboard_inbox.get()


@router.put("/storyboard/inbox", response_model=StatusResponse)
def route_put_storyboard_inbox(
    doc: dict[str, Any] = Body(...),
    handler: AppHandler = Depends(get_state_service),
) -> StatusResponse:
    handler.storyboard_inbox.put(doc)
    return StatusResponse(status="saved")


@router.delete("/storyboard/inbox", response_model=StatusResponse)
def route_delete_storyboard_inbox(handler: AppHandler = Depends(get_state_service)) -> StatusResponse:
    handler.storyboard_inbox.clear()
    return StatusResponse(status="cleared")
