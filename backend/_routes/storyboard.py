"""Route handlers for /api/storyboard: the inbox the MCP server sends a storyboard to, and finishing."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends

from api_types import StatusResponse, StoryboardFinishRequest, StoryboardFinishResponse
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


@router.post("/storyboard/finish", response_model=StoryboardFinishResponse)
def route_storyboard_finish(
    req: StoryboardFinishRequest,
    handler: AppHandler = Depends(get_state_service),
) -> StoryboardFinishResponse:
    """RIFE, Real-ESRGAN and an HDR10 encode of one 1080p clip, on this computer."""
    return handler.storyboard_finish.finish(req)
