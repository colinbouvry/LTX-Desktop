"""The finishing step: RIFE, Real-ESRGAN and the HDR10 encode, run on this computer."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from ltx_desktop_mcp import finish, server
from tests.test_tools import _EXAMPLE, _call, _reset_active_generation, backend  # noqa: F401 (fixtures)

TOOLS = finish.Tools(
    rife=Path("C:/rife/rife.exe"), realesrgan=Path("C:/rife/esrgan.exe"), ffmpeg="ffmpeg", ffprobe="ffprobe",
    seedvr2_python=Path("C:/seedvr2/src/.venv/Scripts/python.exe"),
    seedvr2_cli=Path("C:/seedvr2/src/inference_cli.py"),
    seedvr2_models=Path("C:/seedvr2/models"),
)
SEEDVR2 = finish.Settings(model="seedvr2-7b")


def _commands(settings: finish.Settings, width: int = 1920, height: int = 1088) -> list[list[str]]:
    return finish.commands(
        Path("C:/clips/05.mp4"), Path("C:/out/plan05.mp4"), Path("C:/work"),
        width=width, height=height, rate="24/1", settings=settings, tools=TOOLS,
    )


def test_doubles_the_frames_and_the_size_into_an_hdr10_file():
    extract, rife, esrgan, encode = _commands(finish.Settings())
    assert extract[-2:] == ["-an", str(Path("C:/work/in/%08d.png"))]
    assert rife[0] == str(TOOLS.rife) and "rife-v4.6" in rife
    # The photo model scales by 4; Lanczos brings it to twice the size.
    assert esrgan[esrgan.index("-n") + 1] == "realesrgan-x4plus" and esrgan[esrgan.index("-s") + 1] == "4"
    filters = encode[encode.index("-vf") + 1]
    assert filters.startswith("scale=3840:2176:flags=lanczos,") and "smpte2084" in filters
    assert encode[encode.index("-framerate") + 1] == "48/1"
    assert "-x265-params" in encode and encode[-1] == str(Path("C:/out/plan05.mp4"))


def test_settings_can_skip_a_stage():
    steps = _commands(finish.Settings(interpolate=False, upscale=2, hdr10=False, model="realesr-animevideov3"))
    assert len(steps) == 3
    encode = steps[-1]
    assert encode[encode.index("-framerate") + 1] == "24/1"
    assert "-vf" not in encode and "smpte2084" not in " ".join(encode)
    assert finish.output_name("05", 1920, 1088, 24, finish.Settings()) == "plan05_3840x2176_48fps_HDR10.mp4"
    with pytest.raises(finish.FinishError):
        finish.settings_from({"upscale": 4})


def test_finishes_the_last_1080p_effect_never_the_4k():
    entry = {
        "clip": {"output": "C:/a/clip.mp4"},
        "effects": [{"effect": "refine-details", "output": "C:/a/refined.mp4"}, {"effect": "upscale-4k", "output": "C:/a/4k.mp4"}],
    }
    assert finish.source_clip(entry) == Path("C:/a/refined.mp4")
    assert finish.source_clip({"clip": {"output": "C:/a/clip.mp4"}}) == Path("C:/a/clip.mp4")
    assert finish.source_clip({"clip": {"output": None}}) is None


@pytest.mark.anyio
async def test_finish_step_marks_the_shots_and_starts_one_worker(backend, tmp_path, monkeypatch):
    manifest = {**_EXAMPLE["manifest"], "ingredients": [{**i, "photos": []} for i in _EXAMPLE["manifest"]["ingredients"]]}
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "ingredients.state.json").write_text(
        json.dumps({"03": {"clip": {"generation_id": "c", "output": "C:/assets/03.mp4", "status": "succeeded"}}}),
        encoding="utf-8",
    )
    started: list[Path] = []

    def start(path: Path) -> None:
        # As the real one does: the started worker's pid, here a live process.
        started.append(path)
        finish.finish_dir(path).mkdir(exist_ok=True)
        (finish.finish_dir(path) / "worker.pid").write_text(str(os.getpid()), encoding="utf-8")

    monkeypatch.setattr(finish, "find_tools", lambda settings=None: TOOLS)
    monkeypatch.setattr(finish, "start_worker", start)

    text = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="finish")

    assert "02: skipped: no clip yet" in text and "03: queued (03.mp4)" in text
    assert started == [manifest_path.resolve()]
    finishing = json.loads((tmp_path / "ingredients.finish.json").read_text(encoding="utf-8"))
    assert finishing == {"03": {"status": "queued", "source": str(Path("C:/assets/03.mp4")), "output": None, "error": None}}

    # A worker waiting for the LTX queue is at work: no second one.
    again = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="finish")
    assert "03: already queued" in again and len(started) == 1
    # It is gone with the shot still queued: asking again starts one.
    (finish.finish_dir(manifest_path) / "worker.pid").write_text("999999", encoding="utf-8")
    await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="finish")
    assert len(started) == 2

    collected = await _call("ltx_storyboard_collect", manifest_path=str(manifest_path))
    assert "## Finish" in collected and "- 03: queued" in collected


@pytest.mark.anyio
async def test_finish_step_says_which_tool_is_missing(backend, tmp_path, monkeypatch):
    manifest_path = tmp_path / "ingredients.json"
    manifest_path.write_text(json.dumps(_EXAMPLE["manifest"]), encoding="utf-8")
    monkeypatch.setenv("LTX_RIFE_DIR", str(tmp_path / "nowhere"))

    text = await _call("ltx_storyboard_run", manifest_path=str(manifest_path), step="finish")

    assert "cannot run" in text and "rife-ncnn-vulkan.exe" in text
    assert server is not None


def test_grain_goes_on_before_the_hdr10_encode():
    encode = _commands(finish.Settings(grain=6))[-1]
    filters = encode[encode.index("-vf") + 1]
    assert "noise=c0s=6:c0f=t" in filters and filters.index("noise") < filters.index("smpte2084")
    plain = _commands(finish.Settings())[-1]
    assert "noise" not in plain[plain.index("-vf") + 1]


def test_seedvr2_restores_a_1088p_clip_to_4k_then_doubles_its_frames():
    prepare, upscale, rife, encode = _commands(SEEDVR2)
    # A 1088p clip goes in as it is.
    assert prepare[-3:] == ["-c:v", "copy", str(Path("C:/work/src.mp4"))]
    assert upscale[:3] == [str(TOOLS.seedvr2_python), str(TOOLS.seedvr2_cli), str(Path("C:/work/src.mp4"))]
    assert upscale[upscale.index("--dit_model") + 1] == "seedvr2_ema_7b_fp16.safetensors"
    assert upscale[upscale.index("--resolution") + 1] == "2176"
    assert upscale[upscale.index("--output_format") + 1] == "png"
    # RIFE runs on SeedVR2's 4K frames: SeedVR2 restores the source's 24 fps, half the frames.
    assert rife[rife.index("-i") + 1] == str(Path("C:/work/sv/src"))
    assert encode[encode.index("-framerate") + 1] == "48/1"
    assert encode[encode.index("-i") + 1] == str(Path("C:/work/out/%08d.png"))
    # SeedVR2 already makes the 4K: no Lanczos scale before the HDR10 conversion.
    assert "flags=lanczos" not in encode[encode.index("-vf") + 1]


def test_seedvr2_halves_a_4k_clip_first_and_keeps_24_fps_without_rife():
    settings = finish.Settings(model="seedvr2-7b", interpolate=False, grain=6)
    prepare, upscale, encode = _commands(settings, width=3840, height=2176)
    assert prepare[prepare.index("-vf") + 1] == "scale=1920:1088:flags=lanczos" and "-crf" in prepare
    assert upscale[upscale.index("--resolution") + 1] == "2176"
    assert encode[encode.index("-i") + 1] == str(Path("C:/work/sv/src/src_%06d.png"))
    assert encode[encode.index("-start_number") + 1] == "0" and encode[encode.index("-framerate") + 1] == "24/1"
    assert "noise=c0s=6" in encode[encode.index("-vf") + 1]
    width, height = finish.upscaler_input_size(3840, 2176, settings)
    assert finish.output_name("05", width, height, 24, settings) == "plan05_3840x2176_24fps_HDR10.mp4"
    # Real-ESRGAN leaves a 4K clip at its size; SeedVR2 is the one that halves it.
    assert finish.upscaler_input_size(3840, 2176, finish.Settings()) == (3840, 2176)


def test_seedvr2_names_the_missing_weights(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / ".venv" / "Scripts").mkdir(parents=True)
    (src / ".venv" / "bin").mkdir(parents=True)
    (src / ".venv" / "Scripts" / "python.exe").write_text("")
    (src / ".venv" / "bin" / "python").write_text("")
    (src / "inference_cli.py").write_text("")
    models = tmp_path / "models"
    models.mkdir()
    (models / "ema_vae_fp16.safetensors").write_text("")
    monkeypatch.setenv("LTX_SEEDVR2_DIR", str(src))
    monkeypatch.setenv("LTX_SEEDVR2_MODELS", str(models))
    with pytest.raises(finish.FinishError) as error:
        finish.find_tools(finish.Settings(model="seedvr2-7b", interpolate=False))
    assert "seedvr2_ema_7b_fp16.safetensors" in str(error.value)
    assert "esrgan" not in str(error.value)
    assert finish.settings_from({"model": "seedvr2-7b"}).model == "seedvr2-7b"


def test_the_finished_clip_keeps_the_sound_ltx_made():
    for settings in (finish.Settings(), SEEDVR2):
        encode = _commands(settings)[-1]
        assert encode[encode.index("-i", encode.index("-framerate")) + 3] == str(Path("C:/clips/05.mp4"))
        assert encode[encode.index("-map") : encode.index("-map") + 6] == ["-map", "0:v", "-map", "1:a?", "-c:a", "copy"]


def test_a_second_worker_leaves_the_work_to_the_first(tmp_path, monkeypatch):
    manifest_path = tmp_path / "ingredients.json"
    folder = finish.finish_dir(manifest_path)
    folder.mkdir()
    (folder / "worker.pid").write_text("4242", encoding="utf-8")
    monkeypatch.setattr(finish, "_pid_exists", lambda pid: pid == 4242)
    monkeypatch.setattr(finish, "_work", lambda *args: pytest.fail("a second worker ran"))

    finish.work(manifest_path)

    assert (folder / "worker.pid").read_text(encoding="utf-8") == "4242"
    assert finish.worker_alive({}, folder)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_the_hdr10_grain_encode_runs_on_real_frames_and_keeps_the_sound(tmp_path):
    """ffmpeg itself: the untagged PNG frames reach HDR10 with grain, and the clip's sound comes along."""
    frames, source, dest = tmp_path / "frames", tmp_path / "clip.mp4", tmp_path / "final.mp4"
    frames.mkdir()
    quiet = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    subprocess.run([*quiet, "-f", "lavfi", "-i", "testsrc=size=128x72:rate=24:duration=0.25", str(frames / "%08d.png")], check=True)
    subprocess.run(
        [*quiet, "-f", "lavfi", "-i", "testsrc=size=128x72:rate=24:duration=0.25", "-f", "lavfi",
         "-i", "sine=frequency=440:duration=0.25", "-c:v", "libx264", "-c:a", "aac", "-shortest", str(source)],
        check=True,
    )

    subprocess.run(finish._encode(quiet, frames, "%08d.png", "1", "24/1", [], dest, finish.Settings(grain=6), source), check=True)

    streams = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,color_transfer,color_primaries",
         "-of", "json", str(dest)], capture_output=True, text=True, check=True,
    )
    found = {s["codec_type"]: s for s in json.loads(streams.stdout)["streams"]}
    assert found["video"]["codec_name"] == "hevc" and found["video"]["color_transfer"] == "smpte2084"
    assert found["video"]["color_primaries"] == "bt2020" and found["audio"]["codec_name"] == "aac"
