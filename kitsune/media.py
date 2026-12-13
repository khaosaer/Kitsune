"""Video and image reader via ffmpeg/ffprobe, ported from Rhodes.Core/Media/VideoReader.cs.

Supports:
- Probing video metadata (duration, resolution, codec, audio stream) via ffprobe
- Extracting evenly-spread JPEG stills from any video (MP4/MKV/WebM/MOV/AVI/...) for vision models
- Optional audio transcription via a configured shell command (`{wav}` placeholder)
- Converting and optionally cropping/zooming image files (PNG/JPG/WebP/BMP/GIF/TIFF) to JPEG
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg", ".ts"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
FRAME_WIDTH = 768
MAX_FRAMES = 12
DEFAULT_FRAMES = 6
MAX_IMAGE_SIDE = 1600
PRUNE_KEEP = 40


class MediaError(RuntimeError):
    pass


def is_video(name: str) -> bool:
    return Path(name or "").suffix.lower() in VIDEO_EXTS


def is_image(name: str) -> bool:
    return Path(name or "").suffix.lower() in IMAGE_EXTS


def format_time(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _find_bin(name: str) -> str:
    path = shutil.which(name)
    if path:
        return path
    # Also check alongside ffmpeg if ffprobe lives in the same dir
    if name == "ffprobe":
        ff = shutil.which("ffmpeg")
        if ff:
            sibling = Path(ff).parent / "ffprobe"
            if sibling.is_file():
                return str(sibling)
    raise MediaError(
        f"'{name}' is not installed. Install ffmpeg (Fedora: `sudo dnf install ffmpeg-free` or RPM Fusion `ffmpeg`)."
    )


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return lines[-1] if lines else "no details"


def _prune(captures_dir: Path, keep: int = PRUNE_KEEP) -> None:
    try:
        files = sorted(
            [p for p in captures_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")],
            key=lambda p: p.stat().st_mtime,
        )
        for old in files[:-keep]:
            old.unlink(missing_ok=True)
    except OSError:
        pass


def probe_video(video_path: Path) -> dict[str, Any]:
    """Read video metadata (duration, dimensions, codec, audio presence) via ffprobe."""
    vp = Path(video_path)
    if not vp.is_file():
        raise MediaError(f"Video file not found: {vp.name}")
    ffprobe = _find_bin("ffprobe")
    try:
        proc = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,codec_name,width,height",
                "-of", "json", str(vp),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as e:
        raise MediaError("ffprobe timed out reading video metadata.") from e

    if proc.returncode != 0:
        raise MediaError(f"ffprobe couldn't read video: {_last_line(proc.stderr)}")
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as e:
        raise MediaError("ffprobe returned invalid JSON.") from e

    streams = data.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not vstream:
        raise MediaError("File has no video stream.")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    try:
        duration_s = float((data.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration_s = 0.0
    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    codec = str(vstream.get("codec_name") or "unknown")
    desc = f"{format_time(duration_s)} long, {width}×{height}, {codec}, {'with sound' if has_audio else 'no sound'}"
    return {
        "duration_s": round(duration_s, 3),
        "width": width,
        "height": height,
        "codec": codec,
        "has_audio": has_audio,
        "description": desc,
    }


def spread_times(start_s: float, end_s: float, count: int) -> list[float]:
    """Evenly spread `count` timestamps inside [start_s, end_s], avoiding pure-black ends."""
    count = max(1, min(MAX_FRAMES, int(count)))
    length = max(0.0, end_s - start_s)
    if length <= 0.05:
        return [max(0.0, start_s)]
    return [round(start_s + length * (i + 0.5) / count, 3) for i in range(count)]


def extract_video_frames(
    video_path: Path,
    captures_dir: Path,
    start_s: float = 0.0,
    end_s: float | None = None,
    count: int = DEFAULT_FRAMES,
) -> dict[str, Any]:
    """Probe a video and extract evenly-spread JPEG stills into `captures_dir`."""
    vp = Path(video_path)
    info = probe_video(vp)
    ffmpeg = _find_bin("ffmpeg")

    dur = float(info["duration_s"])
    s0 = max(0.0, float(start_s or 0.0))
    s1 = dur if end_s is None else min(dur if dur > 0 else float(end_s), float(end_s))
    if s1 < s0:
        s0, s1 = 0.0, dur
    times = spread_times(s0, s1, count)

    captures_dir = Path(captures_dir).resolve()
    captures_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"

    frames: list[dict[str, Any]] = []
    for idx, t in enumerate(times):
        fname = f"vframe-{stamp}-{idx:02d}.jpg"
        out_path = captures_dir / fname
        try:
            proc = subprocess.run(
                [
                    ffmpeg, "-v", "error", "-y",
                    "-ss", f"{t:.3f}",
                    "-i", str(vp),
                    "-frames:v", "1",
                    "-vf", f"scale=min({FRAME_WIDTH}\\,iw):-2",
                    "-q:v", "4",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                timeout=45,
            )
        except subprocess.TimeoutExpired as e:
            raise MediaError(f"ffmpeg timed out taking still at {format_time(t)}.") from e
        if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            out_path.unlink(missing_ok=True)
            raise MediaError(f"ffmpeg couldn't extract frame at {format_time(t)}: {_last_line(proc.stderr)}")
        frames.append({
            "filename": fname,
            "path": str(out_path),
            "url": f"/api/screen/captures/{fname}",
            "time_s": t,
            "time_label": format_time(t),
            "bytes": out_path.stat().st_size,
            "mode": f"video @ {format_time(t)}",
            "backend": "ffmpeg",
        })

    _prune(captures_dir)
    return {"info": info, "frames": frames}


def transcribe_video(video_path: Path, transcribe_command: str = "") -> str | None:
    """Extract 16 kHz mono WAV via ffmpeg and run optional `transcribe_command` (`{wav}` placeholder)."""
    cmd_tpl = (transcribe_command or "").strip()
    if not cmd_tpl:
        return None
    info = probe_video(video_path)
    if not info["has_audio"]:
        return None
    ffmpeg = _find_bin("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="kitsune-audio-") as tmp:
        wav_path = Path(tmp) / "audio.wav"
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav_path)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0 or not wav_path.is_file():
            raise MediaError(f"ffmpeg couldn't extract audio: {_last_line(proc.stderr)}")
        shell_cmd = cmd_tpl.replace("{wav}", f"'{wav_path}'")
        tproc = subprocess.run(
            ["bash", "-c", shell_cmd],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if tproc.returncode != 0:
            raise MediaError(f"Transcribe command failed: {_last_line(tproc.stderr or tproc.stdout)}")
        return (tproc.stdout or "").strip() or None


def prepare_image(
    image_path: Path,
    captures_dir: Path,
    crop: tuple[float, float, float, float] | None = None,
    max_side: int = MAX_IMAGE_SIDE,
    prefix: str = "upload",
) -> dict[str, Any]:
    """Convert any image (PNG/JPG/WebP/BMP/GIF/TIFF) to crisp JPEG in `captures_dir` (optional normalized crop)."""
    ip = Path(image_path)
    if not ip.is_file():
        raise MediaError(f"Image file not found: {ip.name}")

    captures_dir = Path(captures_dir).resolve()
    captures_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    fname = f"{prefix}-{stamp}.jpg"
    out_path = captures_dir / fname

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe") or (str(Path(ffmpeg).parent / "ffprobe") if ffmpeg and (Path(ffmpeg).parent / "ffprobe").is_file() else None)

    orig_w = orig_h = None
    if ffprobe:
        p = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(ip)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        parts = (p.stdout or "").strip().splitlines()[0].split("x") if (p.stdout or "").strip() else []
        if p.returncode == 0 and len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            orig_w, orig_h = int(parts[0]), int(parts[1])

    if ffmpeg:
        if crop is not None:
            cx, cy, cw, ch = crop
            cx = max(0.0, min(0.99, float(cx)))
            cy = max(0.0, min(0.99, float(cy)))
            cw = max(0.02, min(1.0 - cx, float(cw)))
            ch = max(0.02, min(1.0 - cy, float(ch)))
            vf = (
                f"crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{cx:.4f}:ih*{cy:.4f},"
                f"scale=w={max_side}:h={max_side}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                "format=yuvj420p"
            )
        else:
            vf = (
                f"scale=w='min({max_side},iw)':h='min({max_side},ih)':"
                "force_original_aspect_ratio=decrease:force_divisible_by=2,format=yuvj420p"
            )
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(ip), "-frames:v", "1", "-vf", vf, "-q:v", "3", str(out_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            out_path.unlink(missing_ok=True)
            raise MediaError(f"ffmpeg couldn't convert image: {_last_line(proc.stderr)}")
        out_w = orig_w
        out_h = orig_h
        if ffprobe:
            p2 = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(out_path)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            parts2 = (p2.stdout or "").strip().splitlines()[0].split("x") if (p2.stdout or "").strip() else []
            if p2.returncode == 0 and len(parts2) == 2 and parts2[0].isdigit() and parts2[1].isdigit():
                out_w, out_h = int(parts2[0]), int(parts2[1])
    else:
        if crop is not None:
            raise MediaError("ffmpeg is required for cropping images.")
        ext = ip.suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp"):
            raise MediaError("ffmpeg is required to convert this image format.")
        fname = f"{prefix}-{stamp}{ext}"
        out_path = captures_dir / fname
        shutil.copy2(ip, out_path)
        out_w, out_h = orig_w, orig_h

    _prune(captures_dir)
    return {
        "filename": out_path.name,
        "path": str(out_path),
        "url": f"/api/screen/captures/{out_path.name}",
        "width": out_w,
        "height": out_h,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "bytes": out_path.stat().st_size,
        "mode": "cropped image" if crop else "image",
        "backend": "ffmpeg" if ffmpeg else "direct",
    }
