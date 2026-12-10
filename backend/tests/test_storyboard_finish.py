"""The Storyboard's finishing step: RIFE, Real-ESRGAN and an HDR10 encode, run on this computer."""

from __future__ import annotations

from pathlib import Path

from services import finish_pipeline
from services.finish_pipeline import FinishSettings, FinishTools

_TOOLS = FinishTools(rife=Path("C:/rife/rife.exe"), realesrgan=Path("C:/rife/esrgan.exe"), ffmpeg="ffmpeg", ffprobe="ffprobe")


def _commands(settings: FinishSettings) -> list[list[str]]:
    return finish_pipeline.commands(
        Path("C:/clips/05.mp4"), Path("C:/out/05.mp4"), Path("C:/work"),
        width=1920, height=1088, rate="24/1", settings=settings, tools=_TOOLS,
    )


def test_doubles_the_frames_and_the_size_into_an_hdr10_file():
    extract, rife, esrgan, encode = _commands(FinishSettings())
    assert extract[-2] == "-an"
    assert "rife-v4.6" in rife
    # The photo model works at x4; Lanczos brings it back to twice the size.
    assert esrgan[esrgan.index("-n") + 1] == "realesrgan-x4plus" and esrgan[esrgan.index("-s") + 1] == "4"
    filters = encode[encode.index("-vf") + 1]
    assert filters.startswith("scale=3840:2176:flags=lanczos,") and "smpte2084" in filters
    assert encode[encode.index("-framerate") + 1] == "48/1"
    assert "-x265-params" in encode


def test_each_stage_can_be_left_out():
    steps = _commands(FinishSettings(interpolate=False, upscale=1, hdr10=False))
    assert len(steps) == 2
    encode = steps[-1]
    assert encode[encode.index("-framerate") + 1] == "24/1" and "-vf" not in encode
    anime = _commands(FinishSettings(model="realesr-animevideov3"))[2]
    assert anime[anime.index("-s") + 1] == "2"


def test_a_clip_past_1080p_keeps_its_size(tmp_path, monkeypatch):
    """A clip generated at 4K gets the frame rate and HDR10, not Real-ESRGAN."""
    ran: list[list[str]] = []
    monkeypatch.setattr(finish_pipeline, "probe", lambda source, tools: (3840, 2176, "24/1"))

    def run(command, **_kwargs):
        ran.append([str(part) for part in command])
        if command[0] == "ffmpeg" and "-framerate" in command:
            Path(command[-1]).write_bytes(b"mp4")
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(finish_pipeline.subprocess, "run", run)
    clip = finish_pipeline.finish_clip(
        tmp_path / "05.mp4", tmp_path / "out.mp4", FinishSettings(), _TOOLS, tmp_path / "finish.log"
    )

    assert (clip.width, clip.height, clip.fps) == (3840, 2176, 48.0)
    assert not any("esrgan" in command[0] for command in ran)


def test_finish_says_which_tool_is_missing(client, tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")
    monkeypatch.setenv("LTX_RIFE_DIR", str(tmp_path / "nowhere"))

    response = client.post("/api/storyboard/finish", json={"video_path": str(clip)})

    assert response.status_code == 409
    assert "rife-ncnn-vulkan.exe" in response.json()["message"]


def test_finish_returns_the_new_file(client, tmp_path, monkeypatch, test_state):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")
    ran: list[FinishSettings] = []

    def fake_finish(source, dest, settings, tools, log):
        ran.append(settings)
        dest.write_bytes(b"finished")
        return finish_pipeline.FinishedClip(path=dest, width=3840, height=2176, fps=48.0)

    monkeypatch.setattr(finish_pipeline, "find_tools", lambda: _TOOLS)
    monkeypatch.setattr(finish_pipeline, "finish_clip", fake_finish)

    response = client.post("/api/storyboard/finish", json={"video_path": str(clip), "hdr10": False})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "complete" and (body["width"], body["height"], body["fps"]) == (3840, 2176, 48.0)
    assert Path(body["video_path"]).parent == test_state.config.outputs_dir
    assert ran == [FinishSettings(hdr10=False)]


def test_finish_refuses_a_missing_clip(client, tmp_path):
    response = client.post("/api/storyboard/finish", json={"video_path": str(tmp_path / "none.mp4")})
    assert response.status_code == 400


def test_grain_goes_on_before_the_hdr10_encode():
    encode = _commands(FinishSettings(grain=6))[-1]
    filters = encode[encode.index("-vf") + 1]
    assert "noise=c0s=6:c0f=t" in filters and filters.index("noise") < filters.index("smpte2084")
    plain = _commands(FinishSettings())[-1]
    assert "noise" not in plain[plain.index("-vf") + 1]
