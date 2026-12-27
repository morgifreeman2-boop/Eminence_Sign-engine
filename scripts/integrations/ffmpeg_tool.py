"""
FFmpeg Integration
Controls FFmpeg and FFprobe for video production.
"""

import shutil
import subprocess
from pathlib import Path


class FFmpegError(RuntimeError):
    pass


def check_ffmpeg():
    """Verify FFmpeg and FFprobe are installed."""

    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")

    if not ffmpeg_path:
        raise FFmpegError(
            "FFmpeg is not installed or is not on PATH."
        )

    if not ffprobe_path:
        raise FFmpegError(
            "FFprobe is not installed or is not on PATH."
        )

    return {
        "ffmpeg": ffmpeg_path,
        "ffprobe": ffprobe_path,
        "status": "available",
    }


def run_ffmpeg(arguments):
    """Execute an FFmpeg command safely."""

    tools = check_ffmpeg()

    if not isinstance(arguments, list):
        raise ValueError(
            "FFmpeg arguments must be supplied as a list."
        )

    command = [tools["ffmpeg"], "-y"] + [
        str(argument) for argument in arguments
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise FFmpegError(
            "FFmpeg processing failed:\n"
            + result.stderr[-4000:]
        )

    return {
        "command": command,
        "status": "success",
        "output": result.stdout,
    }


def get_media_duration(file_path):
    """Return media duration in seconds."""

    tools = check_ffmpeg()

    file_path = Path(file_path)

    if not file_path.exists():
        raise FFmpegError(
            f"Media file does not exist: {file_path}"
        )

    command = [
        tools["ffprobe"],
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise FFmpegError(
            "FFprobe failed:\n" + result.stderr[-2000:]
        )

    try:
        return float(result.stdout.strip())
    except ValueError as exc:
        raise FFmpegError(
            "FFprobe returned an invalid duration."
        ) from exc


def verify_video(file_path):
    """Check that a rendered video exists and has duration."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FFmpegError(
            f"Rendered video was not created: {file_path}"
        )

    if file_path.stat().st_size == 0:
        raise FFmpegError(
            "Rendered video is empty."
        )

    duration = get_media_duration(file_path)

    if duration <= 0:
        raise FFmpegError(
            "Rendered video has an invalid duration."
        )

    return {
        "file": str(file_path),
        "size_bytes": file_path.stat().st_size,
        "duration_seconds": duration,
        "status": "verified",
    }
