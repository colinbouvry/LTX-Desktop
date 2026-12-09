"""POST /api/assets/{id}/extract-frame: one frame of a video as a new image asset."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from tests.http_error_assertions import assert_http_error


def _mp4(path: Path) -> Path:
    """One second at 8 fps: the frames go from black to white, so each time has its own shade."""
    writer = imageio.get_writer(str(path), fps=8, codec="libx264", macro_block_size=None)
    for index in range(8):
        writer.append_data(np.full((16, 16, 3), index * 32, dtype=np.uint8))
    writer.close()
    return path


def _brightness(path: str) -> float:
    return float(np.asarray(imageio.imread(path), dtype=np.float32).mean())


def test_extract_frame_returns_a_new_image_and_takes_the_last_frame_by_default(
    client, tmp_path: Path
) -> None:
    video = client.post("/api/assets", json={"path": str(_mp4(tmp_path / "clip.mp4"))})
    assert video.status_code == 200
    video_id = video.json()["id"]

    early = client.post(f"/api/assets/{video_id}/extract-frame", json={"atSec": 0.1})
    last = client.post(f"/api/assets/{video_id}/extract-frame", json={})
    assert early.status_code == 200
    assert last.status_code == 200
    for frame in (early.json(), last.json()):
        assert frame["id"] != video_id
        assert frame["media_kind"] == "image"
    # The last frame is the brightest one, the early one among the darkest.
    assert _brightness(last.json()["path"]) > _brightness(early.json()["path"]) + 100


def test_extract_frame_refuses_a_time_past_the_end(client, tmp_path: Path) -> None:
    video = client.post("/api/assets", json={"path": str(_mp4(tmp_path / "clip.mp4"))})
    response = client.post(
        f"/api/assets/{video.json()['id']}/extract-frame", json={"atSec": 5.0}
    )
    assert_http_error(
        response,
        status_code=422,
        code="INVALID_FRAME_TIME",
        message="time is past the end of the video",
    )


def test_extract_frame_refuses_a_negative_time(client, tmp_path: Path) -> None:
    video = client.post("/api/assets", json={"path": str(_mp4(tmp_path / "clip.mp4"))})
    response = client.post(
        f"/api/assets/{video.json()['id']}/extract-frame", json={"atSec": -1.0}
    )
    assert response.status_code == 422
