#!/usr/bin/env python3
"""Eminence Sign Voiceover Agent: Scriptwriter -> ElevenLabs -> Editor."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.ai_models import get_stage_config, get_model_config, get_api_key


OUTPUT_DIR = Path(os.getenv("VOICEOVER_OUTPUT_DIR", str(ROOT / "output" / "voiceover")))
REQUEST_TIMEOUT = int(os.getenv("ELEVENLABS_TIMEOUT", "180"))
MAX_RETRIES = int(os.getenv("ELEVENLABS_MAX_RETRIES", "3"))
RETRY_DELAY = float(os.getenv("ELEVENLABS_RETRY_DELAY", "3"))
OUTPUT_FORMAT = os.getenv("ELEVENLABS_OUTPUT_FORMAT", "mp3_44100_128")

STABILITY = float(os.getenv("ELEVENLABS_STABILITY", "0.48"))
SIMILARITY_BOOST = float(os.getenv("ELEVENLABS_SIMILARITY_BOOST", "0.78"))
STYLE = float(os.getenv("ELEVENLABS_STYLE", "0.20"))
USE_SPEAKER_BOOST = os.getenv("ELEVENLABS_SPEAKER_BOOST", "true").lower() in {
    "1", "true", "yes", "on"
}

SUPPORTED_FORMATS = {
    "mp3_22050_32", "mp3_44100_32", "mp3_44100_64",
    "mp3_44100_96", "mp3_44100_128", "mp3_44100_192",
}

for name, value in (
    ("ELEVENLABS_STABILITY", STABILITY),
    ("ELEVENLABS_SIMILARITY_BOOST", SIMILARITY_BOOST),
    ("ELEVENLABS_STYLE", STYLE),
):
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")

if OUTPUT_FORMAT not in SUPPORTED_FORMATS:
    raise ValueError(f"Unsupported ElevenLabs output format: {OUTPUT_FORMAT}")


def log(message: str) -> None:
    print(f"[Voiceover Agent] {message}", flush=True)


def _write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _extract_narration(script: dict) -> tuple[str, str]:
    if not isinstance(script, dict):
        raise TypeError("Voiceover Agent requires a script dictionary.")

    narration = script.get("final_narration")
    title = script.get("video_title") or "Eminence Sign video"

    if not isinstance(narration, str) or not narration.strip():
        raise ValueError("Scriptwriter output has no valid 'final_narration'.")

    narration = narration.strip()
    if len(narration) > 5000:
        raise ValueError("Narration exceeds 5,000 characters.")
    return narration, str(title).strip()


def _configuration() -> tuple[str, str, str]:
    stage = get_stage_config("voiceover")
    if not stage.get("enabled"):
        raise RuntimeError("Voiceover is disabled in config/ai_models.py.")

    model_name = stage.get("model")
    if not model_name:
        raise RuntimeError("Voiceover has no model assignment.")

    model = get_model_config(model_name)
    if model.get("provider") != "elevenlabs":
        raise RuntimeError("The voiceover stage must use an ElevenLabs model.")

    api_key = get_api_key("elevenlabs")
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
    model_id = model.get("model_id")

    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is missing.")
    if not voice_id:
        raise RuntimeError("ELEVENLABS_VOICE_ID is missing.")
    if not model_id:
        raise RuntimeError("ElevenLabs model_id is missing from ai_models.py.")

    return api_key, voice_id, str(model_id)


def _request_audio(text: str, api_key: str, voice_id: str, model_id: str) -> tuple[bytes, int]:
    url = (
        "https://api.elevenlabs.io/v1/text-to-speech/"
        f"{voice_id}?output_format={OUTPUT_FORMAT}"
    )
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": STABILITY,
            "similarity_boost": SIMILARITY_BOOST,
            "style": STYLE,
            "use_speaker_boost": USE_SPEAKER_BOOST,
        },
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error = "Unknown ElevenLabs error."

    for attempt in range(1, MAX_RETRIES + 1):
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "audio/mpeg",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                audio = response.read()
                content_type = response.headers.get("Content-Type", "")

            if not audio:
                raise RuntimeError("ElevenLabs returned empty audio.")
            is_mp3 = audio.startswith(b"ID3") or (
                len(audio) >= 2 and audio[0] == 0xFF and (audio[1] & 0xE0) == 0xE0
            )
            if not is_mp3:
                raise RuntimeError(
                    "ElevenLabs response is not a recognisable MP3 "
                    f"(Content-Type: {content_type or 'unknown'})."
                )
            return audio, attempt

        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:2000]
            last_error = f"ElevenLabs HTTP {exc.code}: {body or exc.reason}"
            if exc.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt == MAX_RETRIES:
                raise RuntimeError(last_error) from exc

        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            last_error = str(exc)
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"ElevenLabs failed after {attempt} attempts: {last_error}"
                ) from exc

        delay = RETRY_DELAY * attempt
        log(f"Temporary request failure; retrying in {delay:.1f}s.")
        time.sleep(delay)

    raise RuntimeError(last_error)


def _audio_duration(path: Path) -> float | None:
    """Use ffprobe when available; audio generation itself does not depend on it."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        result = subprocess.run(
            [
                ffprobe, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            capture_output=True, text=True, timeout=30, check=True,
        )
        duration = float(result.stdout.strip())
        return round(duration, 3) if duration > 0 else None
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


def _editor_payload(script: dict, narration: str, audio_path: Path,
                    duration: float | None) -> dict:
    return {
        "audio_path": str(audio_path.resolve()),
        "audio_filename": audio_path.name,
        "audio_format": "mp3",
        "duration_seconds": duration,
        "narration_text": narration,
        "video_title": script.get("video_title", "Eminence Sign video"),
        "word_count": len(narration.split()),
        "audio_role": "primary_narration",
        "editing_instructions": {
            "use_as_primary_voice_track": True,
            "preserve_complete_narration": True,
            "do_not_generate_replacement_speech": True,
            "align_visual_scenes_to_narration": True,
            "keep_voice_clear_above_background_audio": True,
        },
    }


def generate_voiceover(script: dict, output_dir: str | Path | None = None) -> dict:
    """Generate narration from Scriptwriter output and return an Editor handoff."""
    narration, title = _extract_narration(script)
    api_key, voice_id, model_id = _configuration()

    destination = Path(output_dir) if output_dir else OUTPUT_DIR
    destination.mkdir(parents=True, exist_ok=True)
    audio_path = destination / "voiceover.mp3"
    text_path = destination / "narration.txt"
    manifest_path = destination / "voiceover-assets.json"

    log(f"Generating '{title}' ({len(narration.split())} words).")
    audio, attempts = _request_audio(narration, api_key, voice_id, model_id)

    temporary_audio = audio_path.with_suffix(".mp3.tmp")
    temporary_audio.write_bytes(audio)
    temporary_audio.replace(audio_path)
    text_path.write_text(narration + "\n", encoding="utf-8")

    duration = _audio_duration(audio_path)
    editor_payload = _editor_payload(script, narration, audio_path, duration)

    manifest = {
        "project": "Eminence Sign",
        "status": "COMPLETED",
        "video_title": title,
        "provider": "ElevenLabs",
        "model_id": model_id,
        "voice_id": voice_id,
        "audio": {
            "path": str(audio_path.resolve()),
            "filename": audio_path.name,
            "format": "mp3",
            "output_format": OUTPUT_FORMAT,
            "size_bytes": audio_path.stat().st_size,
            "duration_seconds": duration,
            "generation_attempts": attempts,
        },
        "narration": {
            "path": str(text_path.resolve()),
            "word_count": len(narration.split()),
            "character_count": len(narration),
            "text": narration,
        },
        "voice_settings": {
            "stability": STABILITY,
            "similarity_boost": SIMILARITY_BOOST,
            "style": STYLE,
            "use_speaker_boost": USE_SPEAKER_BOOST,
        },
        "editor_payload": editor_payload,
        "manifest_path": str(manifest_path.resolve()),
    }
    _write_json(manifest, manifest_path)

    log(f"Audio saved: {audio_path}")
    log(f"Editor handoff saved: {manifest_path}")
    return manifest


# Alias for pipeline naming consistency.
def create_voiceover(script: dict, output_dir: str | Path | None = None) -> dict:
    return generate_voiceover(script, output_dir=output_dir)


if __name__ == "__main__":
    raise SystemExit(
        "Import generate_voiceover(script) from run_pipeline.py; "
        "the agent requires an approved Scriptwriter output dictionary."
    )
