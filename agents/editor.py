#!/usr/bin/env python3
"""Eminence Sign Editor Agent.

Combines storyboard timing, animated clips, still-image fallbacks and the
ElevenLabs narration into a vertical 1080x1920 MP4. Optional local music and
scene sound effects are mixed when supplied. The agent does not download
copyrighted music or silently substitute an unknown soundtrack.

Public entry point:
    edit_video(storyboard, voiceover_manifest, quality_control_manifest,
               output_dir=None)

The Editor accepts only the Quality Control Agent's approved editor_payload.
It does not independently select uninspected clips or images.

All paths in manifests must be accessible in the same machine/job workspace.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_DIR = Path(os.getenv("EDITOR_OUTPUT_DIR", str(ROOT / "output" / "edited")))
WIDTH = int(os.getenv("EDITOR_WIDTH", "1080"))
HEIGHT = int(os.getenv("EDITOR_HEIGHT", "1920"))
FPS = int(os.getenv("EDITOR_FPS", "30"))
VIDEO_CRF = int(os.getenv("EDITOR_CRF", "18"))
VIDEO_PRESET = os.getenv("EDITOR_PRESET", "medium")
TRANSITION_SECONDS = float(os.getenv("EDITOR_TRANSITION_SECONDS", "0.28"))
VOICE_GAIN = float(os.getenv("EDITOR_VOICE_GAIN", "1.0"))
MUSIC_GAIN = float(os.getenv("EDITOR_MUSIC_GAIN", "0.12"))
SFX_GAIN = float(os.getenv("EDITOR_SFX_GAIN", "0.32"))
MUSIC_PATH = os.getenv("EDITOR_MUSIC_PATH", str(ROOT / "assets" / "music" / "background.mp3")).strip()
SFX_DIR = Path(os.getenv("EDITOR_SFX_DIR", str(ROOT / "assets" / "sound_effects")))
FONT_PATH = os.getenv("EDITOR_FONT_PATH", "").strip()

SUPPORTED_MEDIA = {".mp4", ".mov", ".m4v", ".webm"}
SUPPORTED_IMAGES = {".png", ".jpg", ".jpeg", ".webp"}
SUPPORTED_AUDIO = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}


def log(message: str) -> None:
    print(f"[Editor Agent] {message}", flush=True)


def _json_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _require_dict(value: Any, name: str) -> dict:
    if not isinstance(value, dict):
        raise TypeError(f"Editor requires {name} as a dictionary.")
    return value


def _resolve_file(value: Any, field: str, allowed: set[str]) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"Missing required file path: {field}.")
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field} does not exist: {path}")
    if path.suffix.lower() not in allowed:
        raise ValueError(f"Unsupported {field} file type: {path.suffix}")
    return path.resolve()


def _manifest_payload(manifest: dict, key: str) -> list[dict]:
    payload = manifest.get(key, [])
    if not isinstance(payload, list):
        raise ValueError(f"Manifest field '{key}' must be a list.")
    return payload


def _probe(path: Path) -> dict:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required. Install FFmpeg (including ffprobe).")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries",
         "format=duration:stream=codec_type,width,height",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if result.returncode:
        raise RuntimeError(f"ffprobe failed for {path}: {result.stderr[-1500:]}")
    data = json.loads(result.stdout or "{}")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    duration = (data.get("format") or {}).get("duration")
    return {
        "duration_seconds": float(duration) if duration else None,
        "width": video.get("width"),
        "height": video.get("height"),
        "has_video": bool(video),
    }


def _run_ffmpeg(command: list[str], label: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required but was not found on PATH.")
    full_command = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y", *command]
    result = subprocess.run(full_command, capture_output=True, text=True, timeout=1800)
    if result.returncode:
        raise RuntimeError(
            f"{label} failed (exit {result.returncode}). "
            f"FFmpeg output: {(result.stderr or result.stdout)[-5000:]}"
        )


def _caption_text(scene: dict) -> str:
    caption = scene.get("caption", "")
    if isinstance(caption, dict):
        caption = caption.get("text", "")
    return str(caption or "").strip()


def _safe_caption_file(text: str, path: Path) -> None:
    # drawtext reads a text file, avoiding fragile shell/filter escaping.
    cleaned = re.sub(r"\s+", " ", text).strip()
    path.write_text(cleaned, encoding="utf-8")


def _find_font() -> str | None:
    if FONT_PATH and Path(FONT_PATH).is_file():
        return str(Path(FONT_PATH).resolve())
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    return next((p for p in candidates if Path(p).is_file()), None)


def _scene_sources(
    storyboard: dict,
    quality_control_manifest: dict,
) -> list[dict]:
    """Build the edit from QC-approved assets only."""
    scenes = storyboard.get("storyboard")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Storyboard must contain a non-empty 'storyboard' list.")

    if quality_control_manifest.get("status") != "COMPLETED":
        raise RuntimeError(
            "Quality Control has not completed successfully; Editor cannot proceed."
        )
    handoff = quality_control_manifest.get("editor_handoff", {})
    if not isinstance(handoff, dict) or handoff.get("approved") is not True:
        raise RuntimeError(
            "Quality Control did not approve the complete scene set. "
            f"Blocked scenes: {handoff.get('blocked_scenes', []) if isinstance(handoff, dict) else 'unknown'}"
        )

    approved = quality_control_manifest.get("editor_payload")
    if not isinstance(approved, list):
        raise ValueError("Quality Control manifest is missing editor_payload.")

    approved_by_scene = {
        int(item["scene_number"]): item
        for item in approved
        if isinstance(item, dict) and item.get("scene_number") is not None
    }

    output = []
    for expected, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict) or int(scene.get("scene_number", -1)) != expected:
            raise ValueError("Storyboard scenes must be dictionaries numbered from 1.")
        asset = approved_by_scene.get(expected)
        if not asset:
            raise FileNotFoundError(
                f"Quality Control did not provide an approved asset for scene {expected}."
            )
        if asset.get("qc_status") not in {"PASSED", "PASSED_STILL_FALLBACK"}:
            raise RuntimeError(
                f"Scene {expected} is not marked as QC-approved: {asset.get('qc_status')}"
            )

        start = float(scene.get("start_seconds", asset.get("start_seconds", 0)))
        duration = float(scene.get("duration_seconds", asset.get("duration_seconds", 0)))
        if start < 0 or duration <= 0:
            raise ValueError(f"Scene {expected} has invalid timing.")

        clip_path = None
        image_path = None
        if asset.get("clip_path"):
            candidate = Path(asset["clip_path"])
            if candidate.is_file():
                clip_path = candidate.resolve()
        if asset.get("image_path"):
            candidate = Path(asset["image_path"])
            if candidate.is_file():
                image_path = candidate.resolve()
        if not clip_path and asset.get("fallback_image_path"):
            candidate = Path(asset["fallback_image_path"])
            if candidate.is_file():
                image_path = candidate.resolve()

        if clip_path:
            source_type, source_path = "animated_clip", clip_path
        elif image_path:
            source_type, source_path = "still_image_fallback", image_path
        else:
            raise FileNotFoundError(
                f"QC-approved asset for scene {expected} is missing from disk."
            )

        output.append({
            "scene_number": expected,
            "start_seconds": start,
            "duration_seconds": duration,
            "source_type": source_type,
            "source_path": source_path,
            "caption": _caption_text(scene),
            "transition": scene.get("transition", "crossfade"),
            "narration_segment": str(scene.get("narration_segment", "")),
            "visual_concept": str(scene.get("visual_concept", "")),
            "scientific_accuracy_notes": str(scene.get("scientific_accuracy_notes", "")),
            "qc_status": asset.get("qc_status"),
        })
    return output


def _build_video_track(scenes: list[dict], work_dir: Path, output_path: Path) -> dict:
    """Create scene clips and join them with short crossfades."""
    font = _find_font()
    inputs: list[str] = []
    filters: list[str] = []
    segment_labels: list[str] = []
    segment_durations: list[float] = []

    overlap = min(max(TRANSITION_SECONDS, 0.0), 0.8)
    for index, scene in enumerate(scenes):
        duration = float(scene["duration_seconds"])
        # Keep enough duration after overlaps for very short scenes.
        local_overlap = min(overlap, max(0.0, duration * 0.20))
        scene["transition_overlap_seconds"] = local_overlap
        source = Path(scene["source_path"])
        label = f"v{index}"
        caption_path = work_dir / f"caption_{index:03d}.txt"
        caption = scene["caption"]
        if caption:
            _safe_caption_file(caption, caption_path)

        if scene["source_type"] == "animated_clip":
            inputs += ["-i", str(source)]
            input_index = len([x for x in inputs if x == "-i"])
            # Use input index by tracking media inputs, not raw token count.
            media_index = sum(1 for x in inputs if x == "-i") - 1
            chain = (
                f"[{media_index}:v]trim=duration={duration:.4f},setpts=PTS-STARTPTS,"
                f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
                f"crop={WIDTH}:{HEIGHT},setsar=1,fps={FPS},format=yuv420p"
            )
        else:
            inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{duration:.4f}",
                       "-i", str(source)]
            media_index = sum(1 for x in inputs if x == "-i") - 1
            # Gentle Ken Burns movement keeps fallback stills visually alive.
            chain = (
                f"[{media_index}:v]trim=duration={duration:.4f},setpts=PTS-STARTPTS,"
                f"scale={WIDTH*2}:{HEIGHT*2}:force_original_aspect_ratio=increase,"
                f"crop={WIDTH*2}:{HEIGHT*2},"
                f"zoompan=z='min(zoom+0.0008,1.10)':d=1:"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1,format=yuv420p"
            )

        if caption:
            draw = (
                f",drawtext=textfile='{caption_path.as_posix()}':"
                f"fontcolor=white:fontsize=62:borderw=4:bordercolor=black@0.95:"
                f"shadowcolor=black@0.65:shadowx=2:shadowy=3:"
                f"x=(w-text_w)/2:y=h-text_h-170+10*(1-min(t/0.25\\,1)):"
                f"alpha=if(lt(t\\,0.30)\\,t/0.30\\,if(gt(t\\,{duration:.4f}-0.30)\\,({duration:.4f}-t)/0.30\\,1)):"
                f"box=1:boxcolor=black@0.28:boxborderw=24"
            )
            if font:
                draw = draw.replace("drawtext=textfile=", f"drawtext=fontfile='{font}':textfile=")
            chain += draw

        chain += f",setsar=1[{label}]"
        filters.append(chain)
        segment_labels.append(label)
        segment_durations.append(duration)

    if len(segment_labels) == 1:
        filters.append(f"[{segment_labels[0]}]null[vout]")
        total_duration = segment_durations[0]
    else:
        current = segment_labels[0]
        elapsed = segment_durations[0]
        for index in range(1, len(segment_labels)):
            nxt = segment_labels[index]
            cross = min(overlap, segment_durations[index] * 0.20, elapsed * 0.20)
            if cross <= 0.01:
                filters.append(f"[{current}][{nxt}]concat=n=2:v=1:a=0[vjoin{index}]")
                current = f"vjoin{index}"
                elapsed += segment_durations[index]
            else:
                offset = elapsed - cross
                out = f"vx{index}"
                filters.append(
                    f"[{current}][{nxt}]xfade=transition=fade:duration={cross:.4f}:"
                    f"offset={offset:.4f}[{out}]"
                )
                current = out
                elapsed += segment_durations[index] - cross
        filters.append(f"[{current}]null[vout]")
        total_duration = elapsed

    command = [*inputs, "-filter_complex", ";".join(filters),
               "-map", "[vout]", "-an", "-c:v", "libx264",
               "-preset", VIDEO_PRESET, "-crf", str(VIDEO_CRF),
               "-pix_fmt", "yuv420p", "-r", str(FPS),
               "-movflags", "+faststart", str(output_path)]
    _run_ffmpeg(command, "Video assembly")
    return {"duration_seconds": round(total_duration, 3), "font_available": bool(font)}


def _mix_audio(
    silent_video: Path,
    voice_path: Path,
    output_path: Path,
    duration: float,
    work_dir: Path,
    sfx_by_scene: dict[int, Path],
) -> dict:
    inputs = ["-i", str(silent_video), "-i", str(voice_path)]
    filters = [
        f"[1:a]aresample=48000,volume={VOICE_GAIN:.3f},"
        f"apad,atrim=0:{duration:.4f}[voice]"
    ]
    mix_labels = ["[voice]"]
    music_used = False
    sfx_used = []

    if MUSIC_PATH:
        music = Path(MUSIC_PATH).expanduser()
        if music.is_file() and music.suffix.lower() in SUPPORTED_AUDIO:
            inputs += ["-stream_loop", "-1", "-i", str(music.resolve())]
            music_index = len([x for x in inputs if x == "-i"]) - 1
            filters.append(
                f"[{music_index}:a]aresample=48000,volume={MUSIC_GAIN:.3f},"
                f"atrim=0:{duration:.4f},afade=t=out:st={max(0,duration-1.5):.3f}:d=1.5[music]"
            )
            mix_labels.append("[music]")
            music_used = True
        else:
            log(f"Optional music file not found or unsupported; skipping: {music}")

    for scene_number, path in sorted(sfx_by_scene.items()):
        inputs += ["-i", str(path)]
        audio_index = len([x for x in inputs if x == "-i"]) - 1
        scene = scene_number
        # SFX start near the scene's storyboard start time (provided by caller).
        start = next((s["start_seconds"] for s in _CURRENT_SCENES
                      if s["scene_number"] == scene), 0.0)
        filters.append(
            f"[{audio_index}:a]aresample=48000,volume={SFX_GAIN:.3f},"
            f"adelay={int(start*1000)}|{int(start*1000)},"
            f"atrim=0:{duration:.4f}[sfx{scene}]"
        )
        mix_labels.append(f"[sfx{scene}]")
        sfx_used.append(scene)

    filters.append(
        "".join(mix_labels) +
        f"amix=inputs={len(mix_labels)}:duration=first:dropout_transition=2,"
        f"alimiter=limit=0.95[aout]"
    )
    command = [
        *inputs, "-filter_complex", ";".join(filters),
        "-map", "0:v", "-map", "[aout]", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        "-movflags", "+faststart", str(output_path),
    ]
    _run_ffmpeg(command, "Audio mix")
    return {"music_used": music_used, "sound_effect_scenes": sfx_used}


_CURRENT_SCENES: list[dict] = []


def _discover_sfx(scenes: list[dict]) -> dict[int, Path]:
    found: dict[int, Path] = {}
    if not SFX_DIR.is_dir():
        return found
    for scene in scenes:
        number = scene["scene_number"]
        for suffix in SUPPORTED_AUDIO:
            candidate = SFX_DIR / f"scene_{number:03d}{suffix}"
            if candidate.is_file():
                found[number] = candidate.resolve()
                break
    return found


def edit_video(
    storyboard: dict,
    voiceover_manifest: dict,
    quality_control_manifest: dict,
    output_dir: str | Path | None = None,
) -> dict:
    """Edit only the assets approved and supplied by the Quality Control Agent."""
    global _CURRENT_SCENES

    storyboard = _require_dict(storyboard, "storyboard")
    voiceover_manifest = _require_dict(voiceover_manifest, "voiceover manifest")
    quality_control_manifest = _require_dict(
        quality_control_manifest, "quality-control manifest"
    )

    voice_payload = voiceover_manifest.get("editor_payload")
    if not isinstance(voice_payload, dict):
        raise ValueError("Voiceover manifest is missing its editor_payload.")
    voice_path = _resolve_file(voice_payload.get("audio_path"), "voiceover audio", SUPPORTED_AUDIO)

    destination = Path(output_dir) if output_dir else OUTPUT_DIR
    destination.mkdir(parents=True, exist_ok=True)
    work_dir = destination / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    scenes = _scene_sources(storyboard, quality_control_manifest)
    _CURRENT_SCENES = scenes
    log(f"Preparing {len(scenes)} scenes.")
    animated = sum(s["source_type"] == "animated_clip" for s in scenes)
    stills = len(scenes) - animated
    log(f"Using {animated} animated clips and {stills} still-image fallbacks.")

    silent_video = work_dir / "video-track-silent.mp4"
    final_video = destination / "final-video.mp4"
    video_result = _build_video_track(scenes, work_dir, silent_video)

    # Match the narration as the master clock; scene timing remains storyboard-led.
    voice_probe = _probe(voice_path)
    if not voice_probe["duration_seconds"]:
        raise RuntimeError("Could not determine the voiceover duration with ffprobe.")
    if abs(voice_probe["duration_seconds"] - video_result["duration_seconds"]) > 1.0:
        log(
            "Storyboard visual duration and narration duration differ by more than "
            "one second; QC should inspect sync."
        )

    sfx = _discover_sfx(scenes)
    audio_result = _mix_audio(
        silent_video, voice_path, final_video,
        video_result["duration_seconds"], work_dir, sfx,
    )
    final_probe = _probe(final_video)
    if not final_probe["has_video"] or not final_probe["width"] or not final_probe["height"]:
        raise RuntimeError("Final export has no valid video stream.")
    if final_probe["width"] < WIDTH or final_probe["height"] < HEIGHT:
        raise RuntimeError("Final export did not meet the configured upscale resolution.")

    report = {
        "project": "Eminence Sign",
        "status": "COMPLETED",
        "video_title": storyboard.get("video_title", voice_payload.get("video_title", "Eminence Sign")),
        "final_video": {
            "path": str(final_video.resolve()),
            "filename": final_video.name,
            "format": "mp4",
            "width": final_probe["width"],
            "height": final_probe["height"],
            "fps": FPS,
            "duration_seconds": final_probe["duration_seconds"],
            "size_bytes": final_video.stat().st_size,
            "codec": "H.264",
            "audio_codec": "AAC",
        },
        "editing_summary": {
            "scene_count": len(scenes),
            "animated_scene_count": animated,
            "still_fallback_count": stills,
            "upscaled_to": f"{WIDTH}x{HEIGHT}",
            "transition": "short crossfade between scenes",
            "captions": "storyboard captions rendered with outlined text",
            "music": audio_result["music_used"],
            "sound_effect_scenes": audio_result["sound_effect_scenes"],
            "voiceover_preserved": True,
            "voiceover_duration_seconds": voice_probe["duration_seconds"],
            "visual_track_duration_seconds": video_result["duration_seconds"],
            "sync_warning": abs(voice_probe["duration_seconds"] - video_result["duration_seconds"]) > 1.0,
        },
        "scene_manifest": scenes,
        "upstream_quality_control": {
            "status": quality_control_manifest.get("status"),
            "approved_scene_count": quality_control_manifest.get("editor_ready_scene_count"),
            "report_path": quality_control_manifest.get("manifest_path"),
            "visual_asset_gate": "PASSED",
        },
        "manifest_path": str((destination / "editor-assets.json").resolve()),
    }
    _json_write(destination / "editor-assets.json", report)
    log(f"Final video exported: {final_video}")
    log("Quality Control handoff manifest created.")
    return report


# Alias for pipeline naming consistency.
def create_edit(
    storyboard: dict,
    voiceover_manifest: dict,
    quality_control_manifest: dict,
    output_dir: str | Path | None = None,
) -> dict:
    return edit_video(
        storyboard,
        voiceover_manifest,
        quality_control_manifest,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    raise SystemExit(
        "Import edit_video(...) from run_pipeline.py. "
        "The Editor Agent requires a completed storyboard, voiceover manifest, "
        "and QC-approved quality-control manifest."
    )
