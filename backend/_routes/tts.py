"""Route handlers for /api/speech."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api_types import (
    SpeechVoicesResponse,
    SynthesizeSpeechRequest,
    SynthesizeSpeechResponse,
)
from app_handler import AppHandler
from state import get_state_service

router = APIRouter(prefix="/api", tags=["speech"])


@router.get("/speech/voices", response_model=SpeechVoicesResponse)
def route_speech_voices(
    handler: AppHandler = Depends(get_state_service),
) -> SpeechVoicesResponse:
    return handler.tts.voices()


@router.post("/speech/synthesize", response_model=SynthesizeSpeechResponse)
def route_speech_synthesize(
    req: SynthesizeSpeechRequest,
    handler: AppHandler = Depends(get_state_service),
) -> SynthesizeSpeechResponse:
    return handler.tts.synthesize(req)
