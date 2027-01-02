#!/usr/bin/env python3
"""
Eminence Sign - YouTube Publisher Agent

Uploads the completed MP4 produced by editor.py to the authenticated YouTube
channel, applies metadata, waits for YouTube processing to report success, and
then schedules the video for publication two hours later (configurable).

Public entry point:
    publish_video(editor_manifest, output_dir=None, title=None,
                  description=None, tags=None)

The upload is PRIVATE until processing succeeds and a future publishAt time is
successfully assigned. If processing times out, the video remains private and
the saved state allows a later run to resume without uploading a duplicate.

Required OAuth scope:
    https://www.googleapis.com/auth/youtube.upload

Required Python packages:
    google-api-python-client
    google-auth-oauthlib
    google-auth-httplib2
    httplib2

Environment variables:
    YOUTUBE_CLIENT_SECRETS_FILE   OAuth Desktop client JSON path (local setup)
    YOUTUBE_TOKEN_FILE            OAuth token JSON path (default: token.json)
    YOUTUBE_TOKEN_JSON            Optional complete authorized-user token JSON;
                                  useful as a GitHub Actions secret.
    YOUTUBE_EXPECTED_CHANNEL_ID   Optional channel ID safety check.
    YOUTUBE_TAGS                  Comma-separated YouTube tags.
    YOUTUBE_HASHTAGS              Comma-separated hashtags (with or without #).
    YOUTUBE_DESCRIPTION           Optional description text.
    YOUTUBE_CATEGORY_ID           YouTube category ID (default: 28).
    YOUTUBE_SCHEDULE_DELAY_HOURS  Delay after processing succeeds (default: 2).
    YOUTUBE_PROCESSING_TIMEOUT_SECONDS (default: 21600 / 6 hours).
    YOUTUBE_PROCESSING_POLL_SECONDS (default: 60).
    YOUTUBE_NOTIFY_SUBSCRIBERS    true/false (default: true).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload
except ImportError as exc:
    raise ImportError(
        "YouTube Publisher dependencies are missing. Install them with: "
        "pip install --upgrade google-api-python-client "
        "google-auth-oauthlib google-auth-httplib2"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "output" / "published"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

DEFAULT_TAGS = [
    "Eminence Sign",
    "Physics",
    "Science",
    "Classical Mechanics",
    "Quantum Physics",
    "Electromagnetism",
    "General Relativity",
    "Educational Shorts",
    "Science Shorts",
]
DEFAULT_HASHTAGS = ["#Shorts", "#Physics", "#Science"]
MAX_UPLOAD_RETRIES = 8


def log(message: str) -> None:
    print(f"[YouTube Publisher] {message}", flush=True)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read valid JSON from {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object in {path}.")
    return value


def _parse_json_env(name: str) -> dict | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must contain valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must contain a JSON object.")
    return value


def _credentials() -> Credentials:
    """Load a refreshable OAuth token or perform first-run desktop consent."""
    token_json = _parse_json_env("YOUTUBE_TOKEN_JSON")
    token_file = Path(
        os.getenv("YOUTUBE_TOKEN_FILE", str(ROOT / "token.json"))
    ).expanduser()

    if token_json:
        credentials = Credentials.from_authorized_user_info(
            token_json, SCOPES
        )
    elif token_file.is_file():
        credentials = Credentials.from_authorized_user_file(
            str(token_file), SCOPES
        )
    else:
        secrets_file = Path(
            os.getenv(
                "YOUTUBE_CLIENT_SECRETS_FILE",
                str(ROOT / "client_secrets.json"),
            )
        ).expanduser()

        if not secrets_file.is_file():
            raise FileNotFoundError(
                "OAuth client JSON was not found. Set "
                "YOUTUBE_CLIENT_SECRETS_FILE or place client_secrets.json "
                "in the project root. See the setup instructions."
            )

        flow = InstalledAppFlow.from_client_secrets_file(
            str(secrets_file), SCOPES
        )
        log("Opening Google OAuth consent in a browser for first-time setup.")
        credentials = flow.run_local_server(
            host="localhost",
            port=0,
            access_type="offline",
            prompt="consent",
        )
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(credentials.to_json(), encoding="utf-8")
        log(f"OAuth token saved to {token_file}.")

    if credentials.expired and credentials.refresh_token:
        log("Refreshing expired Google OAuth access token.")
        credentials.refresh(Request())

    if not credentials.valid:
        raise RuntimeError(
            "Google OAuth credentials are not valid or have no refresh token. "
            "Re-authorize the YouTube account and save a new token."
        )

    # Persist refreshed local credentials. In CI, YOUTUBE_TOKEN_JSON should be
    # supplied as a secret and the runner's filesystem may be temporary.
    if not token_json:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(credentials.to_json(), encoding="utf-8")

    return credentials


def _get_youtube_service():
    credentials = _credentials()
    return build(
        "youtube",
        "v3",
        credentials=credentials,
        cache_discovery=False,
    )


def _channel_identity(youtube) -> dict:
    response = youtube.channels().list(
        part="id,snippet",
        mine=True,
        maxResults=1,
    ).execute()

    items = response.get("items", [])
    if not items:
        raise RuntimeError(
            "Google authorization succeeded, but no YouTube channel was "
            "returned for the authenticated account."
        )

    channel = items[0]
    channel_id = channel.get("id", "")
    channel_title = channel.get("snippet", {}).get("title", "")

    expected_id = os.getenv("YOUTUBE_EXPECTED_CHANNEL_ID", "").strip()
    if expected_id and channel_id != expected_id:
        raise RuntimeError(
            "Authenticated YouTube channel does not match "
            f"YOUTUBE_EXPECTED_CHANNEL_ID. Expected {expected_id}, "
            f"received {channel_id} ({channel_title}). Upload cancelled."
        )

    log(f"Authenticated channel: {channel_title} ({channel_id})")
    return {"channel_id": channel_id, "channel_title": channel_title}


def _editor_video_path(editor_manifest: dict) -> Path:
    if not isinstance(editor_manifest, dict):
        raise TypeError("editor_manifest must be a dictionary.")

    if editor_manifest.get("status") != "COMPLETED":
        raise RuntimeError(
            "Publisher requires an Editor manifest with status='COMPLETED'."
        )

    video_record = editor_manifest.get("final_video")
    if not isinstance(video_record, dict):
        raise ValueError("Editor manifest is missing final_video.")

    raw_path = video_record.get("path")
    if not raw_path:
        raise ValueError("Editor manifest final_video.path is missing.")

    video_path = Path(raw_path).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(
            f"Editor output video does not exist: {video_path}"
        )
    if video_path.suffix.lower() != ".mp4":
        raise ValueError(
            f"Publisher expects an MP4 from editor.py, got: {video_path.suffix}"
        )
    if video_path.stat().st_size <= 0:
        raise ValueError("Editor output video is empty.")

    return video_path


def _video_fingerprint(video_path: Path) -> str:
    stat = video_path.stat()
    identity = (
        f"{video_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _clean_tags(tags: list[str]) -> list[str]:
    cleaned = []
    seen = set()
    for item in tags:
        tag = str(item).strip().lstrip("#")
        if not tag:
            continue
        key = tag.casefold()
        if key not in seen:
            cleaned.append(tag)
            seen.add(key)

    # YouTube limits the total tag text to 500 characters.
    result = []
    total = 0
    for tag in cleaned:
        addition = len(tag) + (1 if result else 0)
        if total + addition > 500:
            break
        result.append(tag)
        total += addition
    return result


def _metadata(
    editor_manifest: dict,
    title: str | None,
    description: str | None,
    tags: list[str] | None,
) -> dict:
    chosen_title = (
        title
        or os.getenv("YOUTUBE_TITLE", "").strip()
        or editor_manifest.get("video_title")
        or "Eminence Sign | Physics Explained"
    )
    chosen_title = re.sub(r"\s+", " ", str(chosen_title)).strip()
    if not chosen_title:
        raise ValueError("YouTube video title cannot be empty.")
    chosen_title = chosen_title[:100]

    if tags is None:
        configured_tags = os.getenv("YOUTUBE_TAGS", "").strip()
        tags = (
            [part.strip() for part in configured_tags.split(",")]
            if configured_tags
            else DEFAULT_TAGS
        )
    clean_tags = _clean_tags(tags)

    if description is None:
        description = os.getenv("YOUTUBE_DESCRIPTION", "").strip()

    if not description:
        description = (
            "Explore the ideas behind physics with Eminence Sign. "
            "We investigate classical mechanics, quantum physics, "
            "electromagnetism, and general relativity through clear "
            "visual explanations and conceptual storytelling."
        )

    hashtag_setting = os.getenv("YOUTUBE_HASHTAGS", "").strip()
    hashtags = (
        [part.strip() for part in hashtag_setting.split(",")]
        if hashtag_setting
        else DEFAULT_HASHTAGS
    )
    hashtags = []
    source_hashtags = (
        [part.strip() for part in hashtag_setting.split(",")]
        if hashtag_setting
        else DEFAULT_HASHTAGS
    )
    seen_hashtags = set()
    for item in source_hashtags:
        value = "#" + str(item).strip().lstrip("#")
        if value != "#" and value.casefold() not in seen_hashtags:
            hashtags.append(value)
            seen_hashtags.add(value.casefold())
        if len(hashtags) >= 3:
            break

    full_description = (
        str(description).strip()
        + "\n\n"
        + " ".join(hashtags)
    )[:5000]

    category_id = os.getenv("YOUTUBE_CATEGORY_ID", "28").strip()
    if not category_id.isdigit():
        raise ValueError("YOUTUBE_CATEGORY_ID must be a numeric category ID.")

    return {
        "title": chosen_title,
        "description": full_description,
        "tags": clean_tags,
        "hashtags": hashtags,
        "category_id": category_id,
    }


def _upload_private(
    youtube,
    video_path: Path,
    metadata: dict,
    notify_subscribers: bool,
) -> str:
    body = {
        "snippet": {
            "title": metadata["title"],
            "description": metadata["description"],
            "tags": metadata["tags"],
            "categoryId": metadata["category_id"],
        },
        "status": {
            "privacyStatus": "private",
        },
    }

    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=8 * 1024 * 1024,
        resumable=True,
    )

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
        notifySubscribers=notify_subscribers,
    )

    response = None
    retry_count = 0

    log("Uploading completed MP4 to YouTube as PRIVATE.")
    while response is None:
        try:
            progress, response = request.next_chunk()
            if progress:
                percent = int(progress.progress() * 100)
                log(f"Upload progress: {percent}%")
            retry_count = 0
        except HttpError as exc:
            status = getattr(exc.resp, "status", None)
            if status not in (500, 502, 503, 504) or retry_count >= MAX_UPLOAD_RETRIES:
                raise
            retry_count += 1
            delay = min(2 ** retry_count, 60)
            log(f"Temporary YouTube upload error {status}; retrying in {delay}s.")
            time.sleep(delay)
        except (OSError, TimeoutError) as exc:
            if retry_count >= MAX_UPLOAD_RETRIES:
                raise
            retry_count += 1
            delay = min(2 ** retry_count, 60)
            log(f"Temporary upload connection error: {exc}; retrying in {delay}s.")
            time.sleep(delay)

    video_id = response.get("id")
    if not video_id:
        raise RuntimeError(
            f"YouTube upload response did not contain a video ID: {response}"
        )

    log(f"Upload complete. YouTube video ID: {video_id}")
    return video_id


def _wait_for_processing(youtube, video_id: str) -> dict:
    timeout_seconds = int(
        os.getenv("YOUTUBE_PROCESSING_TIMEOUT_SECONDS", "21600")
    )
    poll_seconds = int(os.getenv("YOUTUBE_PROCESSING_POLL_SECONDS", "60"))

    if timeout_seconds < 60 or poll_seconds < 10:
        raise ValueError(
            "Processing timeout must be at least 60 seconds and poll interval "
            "must be at least 10 seconds."
        )

    deadline = time.monotonic() + timeout_seconds
    log("Waiting for YouTube processing to finish before scheduling.")

    while time.monotonic() < deadline:
        response = youtube.videos().list(
            part="processingDetails,status,snippet",
            id=video_id,
        ).execute()

        items = response.get("items", [])
        if not items:
            raise RuntimeError(
                "YouTube could not find the uploaded video while checking "
                f"processing status: {video_id}"
            )

        item = items[0]
        processing = item.get("processingDetails", {})
        processing_status = processing.get("processingStatus", "unknown")
        upload_status = item.get("status", {}).get("uploadStatus", "unknown")

        log(
            "YouTube processing status: "
            f"{processing_status}; upload status: {upload_status}"
        )

        if processing_status == "succeeded":
            return item

        if processing_status == "failed" or upload_status == "rejected":
            reason = (
                processing.get("processingFailureReason")
                or item.get("status", {}).get("rejectionReason")
                or "YouTube reported a processing failure."
            )
            raise RuntimeError(
                f"YouTube processing failed for video {video_id}: {reason}"
            )

        time.sleep(poll_seconds)

    raise TimeoutError(
        "YouTube had not reported processingStatus='succeeded' before the "
        "configured timeout. The upload remains PRIVATE and was not scheduled. "
        "Run the Publisher Agent again to resume processing checks without "
        "uploading another copy."
    )


def _schedule_video(
    youtube,
    video_id: str,
    delay_hours: float,
) -> datetime:
    if delay_hours <= 0:
        raise ValueError("Schedule delay must be greater than zero.")

    publish_at = datetime.now(timezone.utc) + timedelta(hours=delay_hours)
    publish_at_iso = publish_at.replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )

    log(f"Scheduling video for {publish_at_iso} (UTC).")

    response = youtube.videos().update(
        part="status",
        body={
            "id": video_id,
            "status": {
                "privacyStatus": "private",
                "publishAt": publish_at_iso,
            },
        },
    ).execute()

    status = response.get("status", {})
    if status.get("privacyStatus") != "private":
        raise RuntimeError(
            "YouTube did not confirm the scheduled video as private."
        )

    returned_publish_at = status.get("publishAt")
    if not returned_publish_at:
        raise RuntimeError(
            "YouTube did not return publishAt; the video may not be scheduled."
        )

    log(f"YouTube confirmed scheduled publication: {returned_publish_at}")
    return publish_at


def publish_video(
    editor_manifest: dict,
    output_dir: str | Path | None = None,
    title: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    schedule_delay_hours: float | None = None,
) -> dict:
    """
    Publish an Editor manifest to YouTube.

    The video is uploaded privately, processing is checked, and the video is
    scheduled two hours after processing completes by default.

    Re-running with the same unchanged MP4 resumes the existing upload state
    instead of creating another YouTube upload.
    """
    video_path = _editor_video_path(editor_manifest)
    fingerprint = _video_fingerprint(video_path)
    destination = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    destination.mkdir(parents=True, exist_ok=True)

    state_path = destination / "publisher-state.json"
    report_path = destination / "publisher-assets.json"
    state = _read_json(state_path)

    metadata = _metadata(editor_manifest, title, description, tags)
    delay_hours = (
        float(schedule_delay_hours)
        if schedule_delay_hours is not None
        else float(os.getenv("YOUTUBE_SCHEDULE_DELAY_HOURS", "2"))
    )
    if delay_hours <= 0:
        raise ValueError("YOUTUBE_SCHEDULE_DELAY_HOURS must be greater than zero.")

    if state.get("fingerprint") != fingerprint:
        state = {
            "fingerprint": fingerprint,
            "video_path": str(video_path),
            "video_id": None,
            "upload_completed": False,
            "processing_completed": False,
            "scheduled": False,
        }

    if state.get("scheduled") and state.get("video_id"):
        log(
            "This exact editor output is already scheduled. "
            "Skipping duplicate upload."
        )
        return _read_json(report_path)

    youtube = _get_youtube_service()
    channel = _channel_identity(youtube)

    expected_channel = state.get("channel_id")
    if expected_channel and expected_channel != channel["channel_id"]:
        raise RuntimeError(
            "Publisher state belongs to a different YouTube channel. "
            "Refusing to resume this upload on another channel."
        )

    state["channel_id"] = channel["channel_id"]
    state["channel_title"] = channel["channel_title"]
    state["metadata"] = metadata
    state["schedule_delay_hours"] = delay_hours
    _write_json(state_path, state)

    if not state.get("video_id"):
        notify_value = os.getenv("YOUTUBE_NOTIFY_SUBSCRIBERS", "true").lower()
        notify_subscribers = notify_value in {"1", "true", "yes", "on"}

        video_id = _upload_private(
            youtube,
            video_path,
            metadata,
            notify_subscribers,
        )
        state["video_id"] = video_id
        state["upload_completed"] = True
        state["uploaded_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(state_path, state)

    video_id = state["video_id"]

    if not state.get("processing_completed"):
        _wait_for_processing(youtube, video_id)
        state["processing_completed"] = True
        state["processing_completed_at"] = datetime.now(
            timezone.utc
        ).isoformat()
        _write_json(state_path, state)

    if not state.get("scheduled"):
        publish_at = _schedule_video(
            youtube,
            video_id,
            delay_hours,
        )
        state["scheduled"] = True
        state["publish_at"] = publish_at.isoformat()
        state["scheduled_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(state_path, state)

    report = {
        "project": "Eminence Sign",
        "agent": "YouTube Publisher",
        "status": "SCHEDULED",
        "video_id": video_id,
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "channel": channel,
        "source_editor_manifest": editor_manifest.get("manifest_path"),
        "source_video": str(video_path),
        "metadata": metadata,
        "upload_status": "COMPLETED",
        "processing_status": "SUCCEEDED",
        "publication_status": "SCHEDULED",
        "scheduled_publish_at_utc": state.get("publish_at"),
        "schedule_delay_hours_after_processing": delay_hours,
        "processing_was_confirmed_before_scheduling": True,
        "state_path": str(state_path.resolve()),
        "manifest_path": str(report_path.resolve()),
    }

    _write_json(report_path, report)
    log(f"Publisher completed: {report['video_url']}")
    return report


def publish_from_editor_manifest(
    editor_manifest_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict:
    """Convenience wrapper for a JSON file created by editor.py."""
    manifest_path = Path(editor_manifest_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Editor manifest does not exist: {manifest_path}"
        )
    editor_manifest = _read_json(manifest_path)
    return publish_video(editor_manifest, output_dir=output_dir)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--authorize-only":
        try:
            _credentials()
            log("OAuth authorization completed. No video was uploaded.")
        except Exception as exc:
            log(f"AUTHORIZATION FAILED: {exc}")
            raise
    elif len(sys.argv) == 2:
        try:
            result = publish_from_editor_manifest(sys.argv[1])
            print(json.dumps(result, indent=2, ensure_ascii=False))
        except Exception as exc:
            log(f"FAILED: {exc}")
            raise
    else:
        raise SystemExit(
            "Usage:\n"
            "  python publisher.py --authorize-only\n"
            "  python publisher.py PATH_TO_editor-assets.json"
        )
