"""Finishing a clip on this computer: RIFE frames, Real-ESRGAN size, an HDR10 HEVC encode.

The tools are the ncnn-vulkan builds of RIFE and Real-ESRGAN, found in LTX_RIFE_DIR and
LTX_REALESRGAN_DIR (default ``C:\\rife`` and its ``realesrgan`` folder), and ffmpeg with zscale
on the PATH. The HDR10 file holds the SDR picture placed for an HDR screen (PQ, BT.2020, white
at 100 nits): it does not widen the picture's range, the HDR IC-LoRA does that.

The MCP server's ``finish`` step runs the same commands (mcp-server/ltx_desktop_mcp/finish.py).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

# The scale each Real-ESRGAN model works at. A x4 model is brought back to x2 with Lanczos.
MODEL_SCALES = {"realesrgan-x4plus": 4, "realesr-animevideov3": 2}
# Past this width the clip is already beyond 1080p (generated at 1440p or 4K, or the 4K effect):
# it keeps its size and only gets the frame rate and HDR10.
MAX_SOURCE_WIDTH = 2000
RIFE_MODEL = "rife-v4.6"
CRF = 18
_X265_HDR10 = (
    "hdr10=1:hdr10-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
    "master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50):max-cll=1000,400"
)
_HDR10_FILTER = (
    "format=rgb48,zscale=tin=bt709:pin=bt709:t=linear:npl=100,"
    "zscale=p=bt2020:t=smpte2084:m=bt2020nc:r=tv,format=yuv420p10le"
)


class FinishToolsMissingError(Exception):
    """A tool the finishing step needs is not on this computer."""


class FinishFailedError(Exception):
    """One of the finishing commands failed."""


@dataclass(frozen=True)
class FinishSettings:
    interpolate: bool = True
    upscale: int = 2
    hdr10: bool = True
    model: str = "realesrgan-x4plus"
    # Film grain on the brightness, new every frame: 0 for none, about 6 for subtle 35 mm.
    grain: int = 0


@dataclass(frozen=True)
class FinishTools:
    rife: Path
    realesrgan: Path
    ffmpeg: str
    ffprobe: str


@dataclass(frozen=True)
class FinishedClip:
    path: Path
    width: int
    height: int
    fps: float


def find_tools() -> FinishTools:
    rife_dir = Path(os.environ.get("LTX_RIFE_DIR", r"C:\rife"))
    esrgan_dir = Path(os.environ.get("LTX_REALESRGAN_DIR", str(rife_dir / "realesrgan")))
    tools = FinishTools(
        rife=rife_dir / "rife-ncnn-vulkan.exe",
        realesrgan=esrgan_dir / "realesrgan-ncnn-vulkan.exe",
        ffmpeg=shutil.which("ffmpeg") or "",
        ffprobe=shutil.which("ffprobe") or "",
    )
    missing = [
        name
        for name, present in (
            (str(tools.rife), tools.rife.is_file()),
            (str(tools.realesrgan), tools.realesrgan.is_file()),
            ("ffmpeg on the PATH", bool(tools.ffmpeg)),
            ("ffprobe on the PATH", bool(tools.ffprobe)),
        )
        if not present
    ]
    if missing:
        raise FinishToolsMissingError("Missing to finish clips: " + ", ".join(missing) + ".")
    return tools


def commands(
    source: Path,
    dest: Path,
    work: Path,
    *,
    width: int,
    height: int,
    rate: str,
    settings: FinishSettings,
    tools: FinishTools,
) -> list[list[str]]:
    """The commands that finish one clip, in order. ``rate`` is the source's "num/den"."""
    num, _, den = rate.partition("/")
    out_rate = f"{int(num) * (2 if settings.interpolate else 1)}/{den or 1}"
    frames_in, frames_mid, frames_up = work / "in", work / "out", work / "up"
    quiet = ["-y", "-hide_banner", "-loglevel", "error"]
    steps = [[tools.ffmpeg, *quiet, "-i", str(source), "-an", str(frames_in / "%08d.png")]]
    last = frames_in
    if settings.interpolate:
        steps.append([str(tools.rife), "-i", str(frames_in), "-o", str(frames_mid), "-m", RIFE_MODEL, "-g", "0"])
        last = frames_mid
    filters: list[str] = []
    if settings.upscale == 2:
        model_scale = MODEL_SCALES[settings.model]
        steps.append(
            [str(tools.realesrgan), "-i", str(last), "-o", str(frames_up), "-n", settings.model,
             "-s", str(model_scale), "-f", "png", "-g", "0"]
        )
        last = frames_up
        if model_scale != 2:
            filters.append(f"scale={width * 2}:{height * 2}:flags=lanczos")
    if settings.grain:
        filters.append(f"format=yuv444p,noise=c0s={settings.grain}:c0f=t")
    if settings.hdr10:
        filters.append(_HDR10_FILTER)
        color = ["-pix_fmt", "yuv420p10le", "-color_primaries", "bt2020", "-color_trc", "smpte2084",
                 "-colorspace", "bt2020nc", "-x265-params", _X265_HDR10]
    else:
        color = ["-pix_fmt", "yuv420p10le"]
    encode = [tools.ffmpeg, *quiet, "-framerate", out_rate, "-start_number", "1", "-i", str(last / "%08d.png")]
    if filters:
        encode += ["-vf", ",".join(filters)]
    encode += ["-c:v", "libx265", "-crf", str(CRF), "-preset", "slow", *color, "-tag:v", "hvc1", str(dest)]
    steps.append(encode)
    return steps


def probe(source: Path, tools: FinishTools) -> tuple[int, int, str]:
    out = subprocess.run(
        [tools.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate", "-of", "json", str(source)],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(out.stdout)["streams"][0]
    return int(stream["width"]), int(stream["height"]), str(stream["r_frame_rate"])


def finish_clip(source: Path, dest: Path, settings: FinishSettings, tools: FinishTools, log: Path) -> FinishedClip:
    """Finish ``source`` into ``dest``. The frames go through a folder next to ``dest``, then go."""
    width, height, rate = probe(source, tools)
    if width > MAX_SOURCE_WIDTH:
        settings = replace(settings, upscale=1)
    num, _, den = rate.partition("/")
    fps = int(num) / int(den or 1) * (2 if settings.interpolate else 1)
    work = dest.with_name(f"{dest.stem}_frames")
    shutil.rmtree(work, ignore_errors=True)
    for sub in ("in", "out", "up"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    try:
        with log.open("a", encoding="utf-8") as handle:
            for command in commands(source, dest, work, width=width, height=height, rate=rate,
                                    settings=settings, tools=tools):
                handle.write(f"$ {' '.join(command)}\n")
                handle.flush()
                result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
                if result.returncode != 0:
                    raise FinishFailedError(f"{Path(command[0]).name} failed (exit {result.returncode}); see {log}.")
        if not dest.is_file():
            raise FinishFailedError(f"No file was written; see {log}.")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    scale = settings.upscale
    return FinishedClip(path=dest, width=width * scale, height=height * scale, fps=fps)
