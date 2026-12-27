"""
ElevenLabs Voiceover Connector
Converts narration text into an MP3 audio file.
"""

import os
import json
import urllib.request
import urllib.error
from pathlib import Path
from urllib.parse import urlencode


BASE_URL = "https://api.elevenlabs.io/v1"

DEFAULT_MODEL = "eleven_multilingual_v2"
DEFAULT_FORMAT = "mp3_44100_128"


class ElevenLabsError(RuntimeError):
    pass


def generate_voiceover(
    text,
    output_path,
    voice_id=None,
    model_id=DEFAULT_MODEL,
    output_format=DEFAULT_FORMAT,
):
    """Convert narration text into an MP3 file."""

    api_key = os.getenv("ELEVENLABS_API_KEY")

    voice_id = (
        voice_id or os.getenv("ELEVENLABS_VOICE_ID")
    )

    if not api_key:
        raise ElevenLabsError(
            "ELEVENLABS_API_KEY is missing."
        )

    if not voice_id:
        raise ElevenLabsError(
            "ELEVENLABS_VOICE_ID is missing."
        )

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Narration text cannot be empty.")

    query = urlencode({
        "output_format": output_format
    })

    url = (
        f"{BASE_URL}/text-to-speech/"
        f"{voice_id}?{query}"
    )

    payload = {
        "text": text.strip(),
        "model_id": model_id,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=180,
        ) as response:
            audio_data = response.read()

    except urllib.error.HTTPError as exc:
        details = exc.read().decode(
            "utf-8", errors="replace"
        )

        raise ElevenLabsError(
            f"ElevenLabs API error {exc.code}: {details[:1000]}"
        ) from exc

    except urllib.error.URLError as exc:
        raise ElevenLabsError(
            f"ElevenLabs connection failed: {exc}"
        ) from exc

    if not audio_data:
        raise ElevenLabsError(
            "ElevenLabs returned an empty audio response."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_bytes(audio_data)

    return {
        "file": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "model": model_id,
        "voice_id": voice_id,
        "status": "success",
    }
