"""FFmpeg helpers: raw-frame encoding, concatenation, probing and full-decode checks.

FFmpeg is an external tool (not a Python dependency). It is found on PATH or through the
``CAD_GNN_FFMPEG`` / ``CAD_GNN_FFPROBE`` environment variables.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

CRF = 18
PRESET = "slow"
GOP = 60


def tool(name: str) -> str:
    env = os.environ.get(f"CAD_GNN_{name.upper()}")
    path = env or shutil.which(name)
    if not path:
        raise FileNotFoundError(f"{name} not found; install FFmpeg or set CAD_GNN_{name.upper()}")
    return path


def h264_args(fps: int, crf: int = CRF, preset: str = PRESET) -> list[str]:
    """Identical settings for every segment so they can be concatenated by stream copy."""
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-level", "4.1", "-g", str(GOP), "-keyint_min", str(GOP),
            "-sc_threshold", "0", "-r", str(fps), "-fps_mode", "cfr",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-an"]


class FrameWriter:
    """Streams RGB frames into an H.264 file through a pipe (no intermediate images)."""

    def __init__(self, path: Path, width: int, height: int, fps: int, crf: int = CRF,
                 preset: str = PRESET) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (width, height)
        cmd = [tool("ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               *h264_args(fps, crf, preset), "-movflags", "+faststart", str(self.path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.count = 0

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[:2] != (self.size[1], self.size[0]):
            raise ValueError(f"frame {frame.shape} does not match {self.size}")
        self.proc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())
        self.count += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}")

    def __enter__(self) -> FrameWriter:
        return self

    def __exit__(self, *exc) -> None:
        if exc[0] is None:
            self.close()
        else:
            self.proc.kill()


def concat(segments: list[Path], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = out.with_suffix(".concat.txt")
    listing.write_text("".join(f"file '{Path(s).resolve().as_posix()}'\n" for s in segments),
                       encoding="utf-8")
    try:
        subprocess.run([tool("ffmpeg"), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out)],
                       check=True)
    finally:
        listing.unlink(missing_ok=True)


def probe(path: Path, count: bool = True) -> dict[str, Any]:
    cmd = [tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
           *(["-count_frames"] if count else []),
           "-show_entries", "stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,"
           "avg_frame_rate,nb_frames,nb_read_frames,duration:format=duration,size,format_name"
           ":stream_tags:format_tags", "-of", "json", str(path)]
    info = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    st, fm = info["streams"][0], info["format"]
    audio = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "a",
                            "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                           check=True, capture_output=True, text=True).stdout.strip()
    num, den = (int(v) for v in st["r_frame_rate"].split("/"))
    return {
        "codec": st.get("codec_name"), "profile": st.get("profile"),
        "width": st.get("width"), "height": st.get("height"), "pix_fmt": st.get("pix_fmt"),
        "fps": num / den, "avg_frame_rate": st.get("avg_frame_rate"),
        "frames": int(st.get("nb_read_frames") or st.get("nb_frames") or 0),
        "duration_s": float(fm.get("duration", 0.0)), "size_bytes": int(fm.get("size", 0)),
        "format": fm.get("format_name"), "audio_streams": len(audio.splitlines()) if audio else 0,
    }


def faststart(path: Path) -> bool:
    """True when the 'moov' atom precedes 'mdat' (progressive playback)."""
    head = Path(path).read_bytes()[:1 << 20]
    moov, mdat = head.find(b"moov"), head.find(b"mdat")
    return moov != -1 and (mdat == -1 or moov < mdat)


def decode_check(path: Path, black_level: float = 8.0, frozen_eps: float = 0.02,
                 frozen_run: int = 45) -> dict[str, Any]:
    """Decode every frame (downscaled) and report black and frozen stretches."""
    w, h = 192, 108
    cmd = [tool("ffmpeg"), "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    means = frames.mean(axis=(1, 2))
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2)) if len(frames) > 1 else np.zeros(0)
    black = np.flatnonzero(means < black_level)
    runs, start = [], None
    for i, dv in enumerate(diffs):
        if dv < frozen_eps:
            start = i if start is None else start
        else:
            if start is not None and i - start >= frozen_run:
                runs.append((start, i))
            start = None
    if start is not None and len(diffs) - start >= frozen_run:
        runs.append((start, len(diffs)))
    return {"decoded_frames": int(len(frames)), "black_frames": black.tolist(),
            "frozen_runs": runs, "mean_luma_min": float(means.min()),
            "mean_luma_max": float(means.max()),
            "min_frame_diff": float(diffs.min()) if len(diffs) else 0.0,
            "median_frame_diff": float(np.median(diffs)) if len(diffs) else 0.0}


def extract_frame(path: Path, frame: int, fps: int, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-i", str(path), "-vf",
                    f"select=eq(n\\,{frame})", "-frames:v", "1", "-fps_mode", "passthrough",
                    str(out)], check=True)


def read_frame(path: Path, frame: int, width: int, height: int) -> np.ndarray:
    raw = subprocess.run([tool("ffmpeg"), "-v", "error", "-i", str(path), "-vf",
                          f"select=eq(n\\,{frame})", "-frames:v", "1", "-fps_mode",
                          "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3)


def teaser(src: Path, out: Path, ranges: list[tuple[int, int]], fps: int,
           fade: float = 0.3) -> None:
    """Cut [start, end) frame ranges from ``src``, fade each in/out, re-encode as one file."""
    parts, labels = [], []
    for i, (a, b) in enumerate(ranges):
        dur = (b - a) / fps
        parts.append(f"[0:v]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,"
                     f"fade=t=in:st=0:d={fade},fade=t=out:st={dur - fade:.4f}:d={fade}[v{i}]")
        labels.append(f"[v{i}]")
    graph = ";".join(parts) + f";{''.join(labels)}concat=n={len(ranges)}:v=1:a=0[out]"
    subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-i", str(src), "-filter_complex",
                    graph, "-map", "[out]", *h264_args(fps), "-movflags", "+faststart",
                    str(out)], check=True)


def gif_from_frames(pattern: str, out: Path, fps: int, width: int) -> None:
    """Two-pass palette GIF (one global palette, mild Bayer dithering), infinite loop."""
    palette = out.with_suffix(".palette.png")
    try:
        subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-framerate", str(fps), "-i",
                        pattern, "-vf", f"scale={width}:-1:flags=lanczos,"
                        "palettegen=max_colors=192:stats_mode=full", str(palette)], check=True)
        subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-framerate", str(fps), "-i",
                        pattern, "-i", str(palette), "-lavfi",
                        f"scale={width}:-1:flags=lanczos[x];[x][1:v]paletteuse="
                        "dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0",
                        str(out)], check=True)
    finally:
        palette.unlink(missing_ok=True)


def gif_info(path: Path) -> dict[str, Any]:
    from PIL import Image

    with Image.open(path) as im:
        n, durations = 0, []
        try:
            while True:
                durations.append(im.info.get("duration", 0))
                n += 1
                im.seek(im.tell() + 1)
        except EOFError:
            pass
        im.seek(0)
        return {"frames": n, "width": im.width, "height": im.height,
                "loop": im.info.get("loop"), "duration_s": sum(durations) / 1000.0,
                "size_bytes": Path(path).stat().st_size}
