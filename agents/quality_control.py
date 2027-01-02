"""
EMINENCE SIGN — VISUAL QUALITY CONTROL AGENT

Inspects rendered images and sampled frames from animated clips for visible AI
generation defects. It is separate from entertainment scoring and scientific
research: it evaluates visual output quality only.

Public API:
    run_quality_control(animation_manifest, visual_manifest, storyboard=None,
                        output_dir=None, correction_handler=None)

A correction_handler, when connected, must accept one correction-request dict and
return a replacement record. The current Visual Animator does not yet expose a
scene-regeneration API, so without this callback the agent records correction
requests but does not claim to have regenerated anything.

Requires FFmpeg, FFprobe, and QC_GEMINI_API_KEY (or GEMINI_API_KEY).
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "quality_control"
DEFAULT_MODEL = "gemini-2.5-flash"
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
FRAMES_PER_CLIP = max(2, min(12, int(os.getenv("QC_FRAMES_PER_CLIP", "6"))))
MAX_RETRIES = max(1, int(os.getenv("QC_MAX_RETRIES", "3")))
REQUEST_TIMEOUT = int(os.getenv("QC_REQUEST_TIMEOUT", "120"))


class QualityControlError(RuntimeError):
    pass


def _log(message: str) -> None:
    print(f"[Quality Control] {message}", flush=True)


def _load(source: dict | str | Path, expected_name: str | None = None) -> dict:
    if isinstance(source, dict):
        return source
    path = Path(source)
    if path.is_dir() and expected_name:
        path = path / expected_name
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise QualityControlError(f"Invalid manifest: {path}")
    return data


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _tools() -> None:
    missing = [x for x in ("ffmpeg", "ffprobe") if shutil.which(x) is None]
    if missing:
        raise QualityControlError("Missing required tools on PATH: " + ", ".join(missing))


def _api_key() -> str:
    key = os.getenv("QC_GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise QualityControlError("Set QC_GEMINI_API_KEY in GitHub Actions Secrets.")
    return key


def _probe(path: Path) -> dict:
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format",
               "-of", "json", str(path)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise QualityControlError(f"FFprobe failed for {path}: {result.stderr[-1000:]}")
    meta = json.loads(result.stdout or "{}")
    streams = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"]
    if not streams:
        raise QualityControlError(f"No video stream in {path}")
    video = streams[0]
    duration = video.get("duration") or meta.get("format", {}).get("duration")
    return {
        "width": int(video.get("width", 0)),
        "height": int(video.get("height", 0)),
        "duration_seconds": float(duration) if duration else None,
        "fps": video.get("avg_frame_rate"),
    }


def _sample_frames(video: Path, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    duration = _probe(video)["duration_seconds"]
    if not duration or duration <= 0:
        raise QualityControlError(f"Cannot determine duration: {video}")
    paths = []
    for i in range(FRAMES_PER_CLIP):
        timestamp = duration * (i + 1) / (FRAMES_PER_CLIP + 1)
        target = folder / f"frame_{i + 1:02d}.jpg"
        cmd = ["ffmpeg", "-y", "-ss", f"{timestamp:.3f}", "-i", str(video),
               "-frames:v", "1", "-q:v", "3", str(target)]
        run = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if run.returncode == 0 and target.is_file() and target.stat().st_size > 1000:
            paths.append(target)
    if len(paths) < 2:
        raise QualityControlError(f"Unable to sample frames from {video}")
    return paths


def _vision_call(prompt: str, images: list[Path]) -> dict:
    key = _api_key()
    model = os.getenv("QC_VISION_MODEL", DEFAULT_MODEL)
    url = f"{API_BASE}/{model}:generateContent?key={key}"
    parts = [{"text": prompt}]
    for path in images:
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        parts.append({"inline_data": {
            "mime_type": mime,
            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
        }})
    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    error = "unknown error"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                body = json.loads(response.read().decode("utf-8"))
            text = "".join(
                p.get("text", "")
                for c in body.get("candidates", [])
                for p in c.get("content", {}).get("parts", [])
            ).strip()
            text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(text)
            if not isinstance(data, dict):
                raise ValueError("Vision response was not a JSON object.")
            return data
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:1000]}"
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == MAX_RETRIES:
                break
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            error = str(exc)
            if attempt == MAX_RETRIES:
                break
        time.sleep(min(2 ** attempt, 10))
    raise QualityControlError(f"Vision inspection failed: {error}")


def _prompt(asset_type: str, scene: dict, count: int) -> str:
    return f"""
Strictly inspect this {asset_type} for visible AI-generation quality defects.
For clips, the supplied images are ordered samples from one clip.

Scene: {scene.get('scene_number')}
Visual concept: {scene.get('visual_concept', '')}
Direction: {scene.get('visual_direction', '')}
Composition: {scene.get('composition', '')}
Intended movement: {scene.get('movement', '')}
Continuity: {scene.get('continuity_notes', '')}
Scientific visual constraints: {scene.get('scientific_accuracy_notes', '')}
Sample count: {count}

Look for morphing, melting, warping, identity/shape drift, malformed/fused/
duplicated/missing hands or fingers, extra/missing limbs, unstable faces,
objects appearing/disappearing/duplicating, teleporting, rubbery or incoherent
movement, jitter, flicker, unstable outlines, broken geometry, severe blur,
compression damage, gibberish text, logos, watermarks, unwanted borders,
unintended cropping, and obvious contradiction of the supplied visual notes.

Do not invent defects. State uncertainty when samples do not prove a defect.
Do not claim continuous motion inspection: only sampled frames are provided.
Judge visual quality only, not entertainment, narration, or general factual
accuracy. Return ONLY JSON:
{{
 "decision":"pass|correct|uncertain",
 "quality_score":0,
 "severity":"none|low|medium|high|critical",
 "issues":[{{"category":"morphing|anatomy|movement|flicker|geometry|artifact|composition|scientific_visual|other",
 "severity":"low|medium|high|critical","evidence":"specific visible evidence and frame",
 "correction_instruction":"specific regeneration instruction"}}],
 "strengths":["visible strengths"],
 "uncertainties":["limits of this inspection"]
}}
A pass means no material visible defect was found in the supplied samples.
""".strip()


def _inspect(asset_type: str, scene: dict, asset_path: Path, samples: list[Path]) -> dict:
    data = _vision_call(_prompt(asset_type, scene, len(samples)), samples)
    decision = str(data.get("decision", "uncertain")).lower()
    if decision not in {"pass", "correct", "uncertain"}:
        decision = "uncertain"
    issues = data.get("issues", [])
    if not isinstance(issues, list):
        issues = []
    return {
        "scene_number": scene.get("scene_number"),
        "asset_type": asset_type,
        "asset_path": str(asset_path),
        "decision": decision,
        "quality_score": max(0, min(100, int(data.get("quality_score", 0)))),
        "severity": str(data.get("severity", "low")).lower(),
        "issues": issues,
        "strengths": data.get("strengths", []),
        "uncertainties": data.get("uncertainties", []),
        "sampled_frames": [str(p) for p in samples],
        "inspection_model": os.getenv("QC_VISION_MODEL", DEFAULT_MODEL),
    }


def _map(records: list[dict]) -> dict[int, dict]:
    return {
        int(item["scene_number"]): item for item in records
        if isinstance(item, dict) and item.get("scene_number") is not None
    }


def _correction_request(result: dict, source: dict) -> dict:
    return {
        "scene_number": result["scene_number"],
        "asset_type": result["asset_type"],
        "target_agent": "visual_animator" if result["asset_type"] == "animated_clip"
                       else "visual_generator",
        "asset_path": result["asset_path"],
        "issues": result["issues"],
        "correction_instructions": [
            issue.get("correction_instruction", "")
            for issue in result["issues"] if isinstance(issue, dict)
        ],
        "original_scene_payload": source,
        "status": "REQUESTED",
    }


def run_quality_control(
    animation_manifest: dict | str | Path,
    visual_manifest: dict | str | Path,
    storyboard: dict | None = None,
    output_dir: str | Path | None = None,
    correction_handler: Callable[[dict], dict] | None = None,
) -> dict:
    """Inspect clips and source stills, request corrections, then hand off clean assets."""
    _tools()
    _api_key()
    animation = _load(animation_manifest, "animation-assets.json")
    visuals = _load(visual_manifest, "visual-assets.json")
    if animation.get("status") != "COMPLETED" or visuals.get("status") != "COMPLETED":
        raise QualityControlError("Both Visual Generator and Visual Animator must be COMPLETED.")

    destination = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    frame_root = destination / "inspection_frames"
    anim_records = _map(animation.get("editor_payload", []))
    image_records = _map(visuals.get("images", []))
    scene_records = _map(visuals.get("animator_payload", []))
    if not anim_records and not image_records:
        raise QualityControlError("No clips or still images were supplied.")

    results, requests = [], []
    approved_clips, approved_stills = {}, {}
    scene_numbers = sorted(set(anim_records) | set(image_records))
    storyboard_scenes = {}
    if isinstance(storyboard, dict):
        storyboard_scenes = _map(storyboard.get("storyboard", []))

    for number in scene_numbers:
        scene = {**scene_records.get(number, {}), **storyboard_scenes.get(number, {})}
        clip = anim_records.get(number)
        still = image_records.get(number)

        if clip and clip.get("clip_path"):
            path = Path(clip["clip_path"])
            if path.is_file():
                samples = _sample_frames(path, frame_root / f"scene_{number:03d}_clip")
                result = _inspect("animated_clip", scene, path, samples)
                result["technical_probe"] = _probe(path)
            else:
                result = {
                    "scene_number": number, "asset_type": "animated_clip",
                    "asset_path": str(path), "decision": "correct",
                    "quality_score": 0, "severity": "critical",
                    "issues": [{"category": "artifact", "severity": "critical",
                                "evidence": "Clip file is missing.",
                                "correction_instruction": "Regenerate the missing scene clip."}],
                    "strengths": [], "uncertainties": [],
                }
            results.append(result)
            if result["decision"] == "pass":
                approved_clips[number] = clip
            else:
                requests.append(_correction_request(result, clip))

        if still and still.get("image_path"):
            path = Path(still["image_path"])
            if path.is_file():
                result = _inspect("still_image", scene, path, [path])
            else:
                result = {
                    "scene_number": number, "asset_type": "still_image",
                    "asset_path": str(path), "decision": "correct",
                    "quality_score": 0, "severity": "critical",
                    "issues": [{"category": "artifact", "severity": "critical",
                                "evidence": "Still image file is missing.",
                                "correction_instruction": "Regenerate the missing still image."}],
                    "strengths": [], "uncertainties": [],
                }
            results.append(result)
            if result["decision"] == "pass":
                approved_stills[number] = still
            else:
                requests.append(_correction_request(result, still))

    # Optional bridge to a future animator/generator regeneration method.
    if correction_handler:
        for request in requests:
            try:
                replacement = correction_handler(request)
                request["regeneration_result"] = replacement
                request["status"] = (
                    "REGENERATED" if isinstance(replacement, dict)
                    and replacement.get("status") in {"success", "completed", "regenerated"}
                    else "REGENERATION_FAILED"
                )
            except Exception as exc:
                request["status"] = "REGENERATION_FAILED"
                request["regeneration_error"] = str(exc)

    # ---------------------------------------------------------
    # EDITOR HANDOFF
    # Only QC-approved source clips or still images are passed
    # to the Editor. The completed edited video is NOT sent
    # back through Quality Control.
    # ---------------------------------------------------------

    editor_payload = []

    for number in scene_numbers:
        clip = approved_clips.get(number)
        still = approved_stills.get(number)
        source_scene = scene_records.get(number, {})

        # Prefer an approved animated clip.
        if clip:
            item = dict(clip)

            item["qc_status"] = "PASSED"
            item["approved_asset_type"] = "animated_clip"
            item["fallback_image_path"] = (
                still.get("image_path") if still else None
            )

            editor_payload.append(item)

        # Use an approved still image when animation failed QC.
        elif still:
            editor_payload.append({
                "scene_number": number,
                "clip_path": None,
                "clip_status": "still_image_fallback",
                "approved_asset_type": "still_image",

                "image_path": still.get("image_path"),

                "start_seconds": source_scene.get(
                    "start_seconds", 0
                ),
                "duration_seconds": source_scene.get(
                    "duration_seconds"
                ),

                "narration_segment": source_scene.get(
                    "narration_segment", ""
                ),
                "caption": source_scene.get("caption", ""),

                "movement": (
                    "Still image fallback; restrained editor "
                    "camera movement only."
                ),

                "transition": source_scene.get("transition", ""),
                "visual_concept": source_scene.get(
                    "visual_concept", ""
                ),
                "visual_direction": source_scene.get(
                    "visual_direction", ""
                ),
                "composition": source_scene.get(
                    "composition", ""
                ),
                "scientific_accuracy_notes": source_scene.get(
                    "scientific_accuracy_notes", ""
                ),
                "continuity_notes": source_scene.get(
                    "continuity_notes", ""
                ),

                "qc_status": "PASSED_STILL_FALLBACK",
            })

    # ---------------------------------------------------------
    # VERIFY THAT EVERY STORYBOARD SCENE HAS AN APPROVED ASSET
    # ---------------------------------------------------------

    ready_scene_numbers = {
        int(item["scene_number"])
        for item in editor_payload
    }

    blocked_scene_numbers = sorted(
        set(scene_numbers) - ready_scene_numbers
    )

    editor_approved = len(blocked_scene_numbers) == 0

    # ---------------------------------------------------------
    # FORMAL EDITOR HANDOFF
    # ---------------------------------------------------------

    editor_handoff = {
        "approved": editor_approved,

        "handoff_status": (
            "READY_FOR_EDITING"
            if editor_approved
            else "BLOCKED"
        ),

        "source": "quality_control_agent",

        "inspection_scope": [
            "animated_source_clips",
            "source_still_images",
        ],

        "post_edit_video_inspection_required": False,

        "scene_count": len(scene_numbers),

        "approved_scene_count": len(editor_payload),

        "blocked_scene_numbers": blocked_scene_numbers,

        "payload": editor_payload,
    }

    # ---------------------------------------------------------
    # QUALITY CONTROL REPORT
    # ---------------------------------------------------------

    report_path = destination / "quality-control-report.json"

    report = {
        "project": "Eminence Sign",

        "video_title": (
            animation.get("video_title")
            or visuals.get("video_title")
        ),

        "status": (
            "COMPLETED"
            if editor_approved
            else "BLOCKED"
        ),

        "scene_count": len(scene_numbers),

        "inspected_asset_count": len(results),

        "passed_asset_count": sum(
            result["decision"] == "pass"
            for result in results
        ),

        "rejected_or_uncertain_asset_count": sum(
            result["decision"] != "pass"
            for result in results
        ),

        "editor_ready_scene_count": len(editor_payload),

        "blocked_scene_numbers": blocked_scene_numbers,

        "inspection_results": results,

        "correction_requests": requests,

        "editor_payload": editor_payload,

        "editor_handoff": editor_handoff,

        "limitations": [
            (
                "Animated clips are judged from sampled frames, "
                "not every frame continuously."
            ),
            (
                "Automated vision inspection can miss defects "
                "or produce false positives."
            ),
            (
                "Scientific claims and script quality are "
                "outside this agent's role."
            ),
            (
                "Corrections require a connected correction_handler; "
                "requests alone do not regenerate assets."
            ),
            (
                "The final edited video is not inspected by "
                "the Quality Control Agent."
            ),
        ],

        "manifest_path": str(report_path),
    }
    _write_json(report_path, report)
    _log(f"{len(results)} assets inspected; {len(editor_payload)}/{len(scene_numbers)} scenes ready for Editor.")
    if blocked:
        _log(f"BLOCKED: no approved clip or still fallback for scenes {blocked}.")
    return report


def inspect_visual_assets(*args: Any, **kwargs: Any) -> dict:
    return run_quality_control(*args, **kwargs)


if __name__ == "__main__":
    raise SystemExit(
        "Import run_quality_control(animation_manifest, visual_manifest) from run_pipeline.py."
    )
