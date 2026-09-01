"""Route handlers for /api/hdr."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api_types import HdrConvertRequest, HdrConvertResponse
from app_handler import AppHandler
from state import get_state_service

router = APIRouter(prefix="/api", tags=["hdr"])


@router.post("/hdr/convert", response_model=HdrConvertResponse)
def route_hdr_convert(
    req: HdrConvertRequest,
    handler: AppHandler = Depends(get_state_service),
) -> HdrConvertResponse:
    return handler.hdr.convert(req)
