"""The film's finishing step, on this computer: more frames, more pixels, an HDR10 file.

Each shot's final clip goes through an upscaler (twice the size), RIFE (twice the frame rate)
and an HEVC 10-bit encode tagged HDR10 (PQ, BT.2020). The upscaler is Real-ESRGAN (the
ncnn-vulkan build, frame by frame) or SeedVR2 (``"model": "seedvr2-7b"``), a diffusion
restorer that makes real 4K detail, the same from one frame to the next, at about 22 minutes
for 6 s on an RTX 5090. SeedVR2 starts from a 1080p frame: a clip past 1080p (a 4K run holds
about 1080p of detail) is brought down to half its size first. The other tools are the
ncnn-vulkan build of RIFE and ffmpeg with zscale. The HDR10 file holds the SDR picture
placed for an HDR screen (white at 100 nits): it does not widen the picture's range.

It runs outside LTX Desktop, so a worker process does the shots one after another and
writes each one's progress to ``<name>.finish.json`` next to the manifest. ``python -m
ltx_desktop_mcp.finish <manifest> [shot ...]`` is that worker. It waits while the LTX queue
is busy, so the two do not fight over the GPU.

The manifest may set, all optional::

    "finish": {"interpolate": true, "upscale": 2, "hdr10": true,
               "model": "realesrgan-x4plus", "rife_model": "rife-v4.6", "crf": 18, "grain": 0}

SeedVR2 is the standalone CLI of the numz SeedVR2 project, in its own Python environment:
LTX_SEEDVR2_DIR (default C:\\seedvr2\\src, with inference_cli.py and .venv) and
LTX_SEEDVR2_MODELS (default C:\\seedvr2\\models).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

# Photo model by default: the anime one (realesr-animevideov3) is much faster but smooths skin.
MODELS = {"realesrgan-x4plus": 4, "realesr-animevideov3": 2}
# SeedVR2 models and their weights: 7B at full precision, the sharpest the 5090 runs.
SEEDVR2_MODELS = {"seedvr2-7b": "seedvr2_ema_7b_fp16.safetensors"}
_SEEDVR2_VAE = "ema_vae_fp16.safetensors"
# Fits 32 GB at 4K: 13 frames a batch (4n+1), 3 shared between batches against seams, the VAE
# and 24 of the 36 DiT blocks in RAM while they are not used. 21 frames a batch ran out of memory.
_SEEDVR2_FLAGS = (
    "--batch_size", "13", "--uniform_batch_size", "--temporal_overlap", "3",
    "--vae_encode_tiled", "--vae_decode_tiled",
    "--vae_offload_device", "cpu", "--dit_offload_device", "cpu", "--blocks_to_swap", "24",
)
# A clip larger than this is already past 1080p (the app's 4K): doubling it is not the plan.
MAX_SOURCE_WIDTH = 2000
_XP = (
    "hdr10=1:hdr10-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
    "master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50):max-cll=1000,400"
)
# The frames are untagged RGB PNGs: made Rec.709 video first, and said so (setparams), or
# zscale finds "no path between colorspaces".
_TO_709 = "scale=out_color_matrix=bt709:out_range=tv,format=yuv444p"
_HDR_FILTER = (
    "format=yuv444p10le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,"
    "zscale=t=linear:npl=100,format=gbrpf32le,"
    "zscale=p=bt2020:t=smpte2084:m=bt2020nc:r=tv,format=yuv420p10le"
)
# Effects whose output is not a 1080p clip to finish.
_NOT_A_SOURCE = {"upscale-4k"}
_DONE = "succeeded"


class FinishError(Exception):
    """The finishing step cannot run: a tool, a setting or a file is missing."""


@dataclass(frozen=True)
class Settings:
    interpolate: bool = True
    upscale: int = 2
    hdr10: bool = True
    model: str = "realesrgan-x4plus"
    rife_model: str = "rife-v4.6"
    crf: int = 18
    # Film grain on the brightness, new every frame: 0 for none, about 6 for subtle 35 mm.
    grain: int = 0


@dataclass(frozen=True)
class Tools:
    rife: Path
    realesrgan: Path
    ffmpeg: str
    ffprobe: str
    # SeedVR2's Python, its CLI script and its weights folder.
    seedvr2_python: Path | None = None
    seedvr2_cli: Path | None = None
    seedvr2_models: Path | None = None


def settings_from(raw: Any) -> Settings:
    if raw is None:
        return Settings()
    if not isinstance(raw, dict):
        raise FinishError("'finish' must be an object.")
    settings = Settings(
        interpolate=bool(raw.get("interpolate", True)),
        upscale=int(raw.get("upscale", 2)),
        hdr10=bool(raw.get("hdr10", True)),
        model=str(raw.get("model", "realesrgan-x4plus")),
        rife_model=str(raw.get("rife_model", "rife-v4.6")),
        crf=int(raw.get("crf", 18)),
        grain=int(raw.get("grain", 0)),
    )
    if not 0 <= settings.grain <= 20:
        raise FinishError("'finish.grain' is 0 (none) to 20; about 6 is a subtle 35 mm grain.")
    if settings.upscale not in (1, 2):
        raise FinishError("'finish.upscale' is 1 (keep the size) or 2.")
    if settings.model not in MODELS and settings.model not in SEEDVR2_MODELS:
        raise FinishError(f"'finish.model' is one of {sorted([*MODELS, *SEEDVR2_MODELS])}.")
    return settings


def manifest_settings(manifest_path: Path) -> Settings:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return settings_from(raw.get("finish"))


def uses_seedvr2(settings: Settings) -> bool:
    return settings.upscale == 2 and settings.model in SEEDVR2_MODELS


def find_tools(settings: Settings | None = None) -> Tools:
    """The tools ``settings`` needs (default: RIFE and Real-ESRGAN).

    From LTX_RIFE_DIR and LTX_REALESRGAN_DIR (default C:\\rife and its realesrgan), and for
    SeedVR2 from LTX_SEEDVR2_DIR and LTX_SEEDVR2_MODELS (default C:\\seedvr2\\src and models).
    """
    settings = settings or Settings()
    rife_dir = Path(os.environ.get("LTX_RIFE_DIR", r"C:\rife"))
    esrgan_dir = Path(os.environ.get("LTX_REALESRGAN_DIR", str(rife_dir / "realesrgan")))
    seedvr2_dir = Path(os.environ.get("LTX_SEEDVR2_DIR", r"C:\seedvr2\src"))
    seedvr2_models = Path(os.environ.get("LTX_SEEDVR2_MODELS", r"C:\seedvr2\models"))
    cli = seedvr2_dir / "inference_cli.py"
    python = seedvr2_dir / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    tools = Tools(
        rife=rife_dir / "rife-ncnn-vulkan.exe",
        realesrgan=esrgan_dir / "realesrgan-ncnn-vulkan.exe",
        ffmpeg=shutil.which("ffmpeg") or "",
        ffprobe=shutil.which("ffprobe") or "",
        seedvr2_python=python,
        seedvr2_cli=cli,
        seedvr2_models=seedvr2_models,
    )
    needed: list[tuple[str, bool]] = [
        ("ffmpeg on the PATH", bool(tools.ffmpeg)),
        ("ffprobe on the PATH", bool(tools.ffprobe)),
    ]
    if settings.interpolate:
        needed.append((str(tools.rife), tools.rife.exists()))
    if uses_seedvr2(settings):
        weights = (SEEDVR2_MODELS[settings.model], _SEEDVR2_VAE)
        needed += [(str(python), python.exists()), (str(cli), cli.exists())]
        needed += [(str(seedvr2_models / name), (seedvr2_models / name).exists()) for name in weights]
    elif settings.upscale == 2:
        needed.append((str(tools.realesrgan), tools.realesrgan.exists()))
    missing = [name for name, present in needed if not present]
    if missing:
        raise FinishError("Missing for the finishing step: " + ", ".join(missing) + ".")
    return tools


def source_clip(entry: dict[str, Any]) -> Path | None:
    """The shot's final clip to finish: its last 1080p effect, else its clip (never the 4K)."""
    for effect in reversed(entry.get("effects") or []):
        if effect.get("effect") not in _NOT_A_SOURCE and effect.get("output"):
            return Path(effect["output"])
    output = (entry.get("clip") or {}).get("output")
    return Path(output) if output else None


def finish_dir(manifest_path: Path) -> Path:
    return manifest_path.with_name(f"{manifest_path.stem}.finish")


def finish_state_path(manifest_path: Path) -> Path:
    return manifest_path.with_name(f"{manifest_path.stem}.finish.json")


def read_finish_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def write_finish_state(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def upscaler_input_size(width: int, height: int, settings: Settings) -> tuple[int, int]:
    """The size the upscaler starts from: SeedVR2 takes a clip past 1080p at half its size."""
    if uses_seedvr2(settings) and width > MAX_SOURCE_WIDTH:
        return width // 2, height // 2
    return width, height


def output_name(shot_id: str, width: int, height: int, fps: float, settings: Settings) -> str:
    scale = settings.upscale
    rate = fps * (2 if settings.interpolate else 1)
    rate_text = f"{rate:g}".replace(".", "_")
    return f"plan{shot_id}_{width * scale}x{height * scale}_{rate_text}fps{'_HDR10' if settings.hdr10 else ''}.mp4"


def commands(
    source: Path,
    dest: Path,
    work: Path,
    *,
    width: int,
    height: int,
    rate: str,
    settings: Settings,
    tools: Tools,
) -> list[list[str]]:
    """The commands that finish one clip, in order. ``rate`` is the source's "num/den"."""
    num, _, den = rate.partition("/")
    out_rate = f"{int(num) * (2 if settings.interpolate else 1)}/{den or 1}"
    frames_in, frames_mid, frames_up = work / "in", work / "out", work / "up"
    ffmpeg = [tools.ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    filters: list[str] = []
    if uses_seedvr2(settings):
        # SeedVR2 first, at the source frame rate (half the frames to restore), then RIFE on its 4K.
        steps = _seedvr2_steps(source, work, width=width, height=height, settings=settings, tools=tools)
        last, pattern, first = work / "sv" / "src", "src_%06d.png", "0"
        if settings.interpolate:
            steps.append([str(tools.rife), "-i", str(last), "-o", str(frames_mid), "-m", settings.rife_model, "-g", "0"])
            last, pattern, first = frames_mid, "%08d.png", "1"
        return [*steps, _encode(ffmpeg, last, pattern, first, out_rate, filters, dest, settings, source)]
    steps = [[*ffmpeg, "-i", str(source), "-an", str(frames_in / "%08d.png")]]
    last = frames_in
    if settings.interpolate:
        steps.append([str(tools.rife), "-i", str(frames_in), "-o", str(frames_mid), "-m", settings.rife_model, "-g", "0"])
        last = frames_mid
    if settings.upscale == 2:
        model_scale = MODELS[settings.model]
        steps.append(
            [str(tools.realesrgan), "-i", str(last), "-o", str(frames_up), "-n", settings.model,
             "-s", str(model_scale), "-f", "png", "-g", "0"]
        )
        last = frames_up
        if model_scale != 2:
            filters.append(f"scale={width * 2}:{height * 2}:flags=lanczos")
    steps.append(_encode(ffmpeg, last, "%08d.png", "1", out_rate, filters, dest, settings, source))
    return steps


def _seedvr2_steps(
    source: Path, work: Path, *, width: int, height: int, settings: Settings, tools: Tools
) -> list[list[str]]:
    """The source as work/src.mp4 (halved, losslessly, when past 1080p), then SeedVR2 to PNG frames."""
    assert tools.seedvr2_python and tools.seedvr2_cli and tools.seedvr2_models
    ffmpeg = [tools.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source), "-an"]
    src = work / "src.mp4"
    in_width, in_height = upscaler_input_size(width, height, settings)
    if (in_width, in_height) != (width, height):
        prepare = [*ffmpeg, "-vf", f"scale={in_width}:{in_height}:flags=lanczos",
                   "-c:v", "libx264", "-crf", "0", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(src)]
    else:
        prepare = [*ffmpeg, "-c:v", "copy", str(src)]
    upscale = [
        str(tools.seedvr2_python), str(tools.seedvr2_cli), str(src),
        "--output", str(work / "sv"), "--output_format", "png",
        "--model_dir", str(tools.seedvr2_models), "--dit_model", SEEDVR2_MODELS[settings.model],
        # SeedVR2 takes the target's short side.
        "--resolution", str(2 * min(in_width, in_height)),
        *_SEEDVR2_FLAGS,
    ]
    return [prepare, upscale]


def _encode(
    ffmpeg: list[str], frames: Path, pattern: str, first: str, rate: str, filters: list[str], dest: Path,
    settings: Settings, source: Path,
) -> list[str]:
    """The HEVC 10-bit encode of the frames, with the grain and the HDR10 tags the settings ask for.

    The source's sound (LTX makes one with every clip) is copied as it is, when it has one.
    """
    filters = list(filters)
    if settings.grain or settings.hdr10:
        filters.append(_TO_709)
    if settings.grain:
        filters.append(f"noise=c0s={settings.grain}:c0f=t")
    if settings.hdr10:
        filters.append(_HDR_FILTER)
        color = ["-pix_fmt", "yuv420p10le", "-color_primaries", "bt2020", "-color_trc", "smpte2084",
                 "-colorspace", "bt2020nc", "-x265-params", _XP]
    else:
        color = ["-pix_fmt", "yuv420p10le"]
    encode = [*ffmpeg, "-framerate", rate, "-start_number", first, "-i", str(frames / pattern), "-i", str(source)]
    encode += ["-map", "0:v", "-map", "1:a?", "-c:a", "copy"]
    if filters:
        encode += ["-vf", ",".join(filters)]
    return [*encode, "-c:v", "libx265", "-crf", str(settings.crf), "-preset", "slow", *color, "-tag:v", "hvc1", str(dest)]


def probe(source: Path, tools: Tools) -> tuple[int, int, str]:
    out = subprocess.run(
        [tools.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate", "-of", "json", str(source)],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(out.stdout)["streams"][0]
    return int(stream["width"]), int(stream["height"]), str(stream["r_frame_rate"])


def finish_clip(shot_id: str, source: Path, folder: Path, settings: Settings, tools: Tools, log: Path) -> Path:
    """Finish one clip into ``folder``. Returns the file. Raises FinishError on a failed step."""
    width, height, rate = probe(source, tools)
    if width > MAX_SOURCE_WIDTH and not uses_seedvr2(settings):
        # Already past 1080p (generated at 1440p or 4K): Real-ESRGAN would only enlarge its softness.
        settings = replace(settings, upscale=1)
    num, _, den = rate.partition("/")
    out_width, out_height = upscaler_input_size(width, height, settings)
    dest = folder / output_name(shot_id, out_width, out_height, int(num) / int(den or 1), settings)
    work = folder / "_work" / shot_id
    shutil.rmtree(work, ignore_errors=True)
    for sub in ("in", "out", "up"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    # SeedVR2 prints emoji: its Python must write UTF-8 into the log, not the console's code page.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        with log.open("a", encoding="utf-8") as handle:
            for command in commands(source, dest, work, width=width, height=height, rate=rate,
                                    settings=settings, tools=tools):
                handle.write(f"$ {' '.join(command)}\n")
                handle.flush()
                result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False, env=env)
                if result.returncode != 0:
                    raise FinishError(f"{Path(command[0]).name} failed (exit {result.returncode}); see {log}.")
        if not dest.exists():
            raise FinishError(f"No file at {dest}; see {log}.")
        return dest
    finally:
        shutil.rmtree(work, ignore_errors=True)


async def _ltx_queue_busy() -> bool:
    """True while LTX Desktop runs or waits on a generation (unknown counts as free)."""
    from ltx_desktop_mcp import client

    try:
        snapshot = await client.request("GET", "/api/generation-queue")
    except Exception:  # backend closed or restarting: nothing to wait for
        return False
    return bool(snapshot.get("active") or snapshot.get("queued"))


def work(manifest_path: Path, wait_seconds: float = 30.0) -> None:
    """The worker: finish every shot marked "queued" in the finish state, one at a time."""
    state_path = finish_state_path(manifest_path)
    folder = finish_dir(manifest_path)
    folder.mkdir(exist_ok=True)
    log = folder / "finish.log"
    lock = folder / _WORKER_PID
    holder = _read_pid(lock)
    # start_worker wrote the pid it started; on Windows that may be a launcher, our parent.
    if holder is not None and holder not in (os.getpid(), os.getppid()) and _pid_exists(holder):
        return  # another worker is at work, or waiting for the LTX queue
    lock.write_text(str(os.getpid()), encoding="utf-8")
    try:
        _work(manifest_path, state_path, folder, log, wait_seconds)
    finally:
        if _read_pid(lock) == os.getpid():
            lock.unlink(missing_ok=True)


_WORKER_PID = "worker.pid"


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _work(manifest_path: Path, state_path: Path, folder: Path, log: Path, wait_seconds: float) -> None:
    settings = manifest_settings(manifest_path)
    tools = find_tools(settings)
    while True:
        state = read_finish_state(state_path)
        waiting = sorted(shot for shot, entry in state.items() if entry.get("status") == "queued")
        if not waiting:
            return
        if asyncio.run(_ltx_queue_busy()):
            time.sleep(wait_seconds)
            continue
        shot_id = waiting[0]
        state[shot_id].update(status="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid())
        write_finish_state(state_path, state)
        began = time.time()
        try:
            output = finish_clip(shot_id, Path(state[shot_id]["source"]), folder, settings, tools, log)
            update = {"status": _DONE, "output": str(output), "error": None}
        except (FinishError, OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            update = {"status": "failed", "output": None, "error": str(exc)}
        state = read_finish_state(state_path)
        state.setdefault(shot_id, {}).update(update, minutes=round((time.time() - began) / 60, 1))
        write_finish_state(state_path, state)


def worker_alive(state: dict[str, Any], folder: Path | None = None) -> bool:
    """A worker exists: its pid file in ``folder`` names a live process (it may be waiting for
    the LTX queue), or a shot is running under a process that still exists."""
    holder = _read_pid(folder / _WORKER_PID) if folder is not None else None
    if holder is not None and _pid_exists(holder):
        return True
    for entry in state.values():
        pid = entry.get("pid")
        if entry.get("status") == "running" and isinstance(pid, int) and _pid_exists(pid):
            return True
    return False


def _pid_exists(pid: int) -> bool:
    if sys.platform == "win32":
        # CSV names the pid in quotes: an exact match. The console's code page may not be UTF-8.
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
        return f'"{pid}"' in (out.stdout or "")
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def start_worker(manifest_path: Path) -> None:
    """Start the worker in its own process: it outlives the tool call."""
    folder = finish_dir(manifest_path)
    folder.mkdir(exist_ok=True)
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    with (folder / "worker.log").open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            [sys.executable, "-m", "ltx_desktop_mcp.finish", str(manifest_path)],
            stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=flags, close_fds=True,
        )
    # Written now, so a second call before the worker writes its own sees it.
    (folder / _WORKER_PID).write_text(str(process.pid), encoding="utf-8")


if __name__ == "__main__":
    work(Path(sys.argv[1]).resolve())
