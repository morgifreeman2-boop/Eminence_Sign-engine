#!/usr/bin/env python3
"""Eminence Sign Visual Animator Agent.

Consumes the manifest returned by agents.visual_generator.generate_visuals()
and produces one silent, high-resolution video clip per storyboard scene.

IMPORTANT PROVIDER DESIGN
------------------------
Video-generation services do not share one API. This agent deliberately uses
small provider adapter modules rather than pretending ten unrelated services
have one universal endpoint. Each configured provider must expose:

    submit_animation(job_payload: dict, provider_config: dict) -> dict
    get_animation_status(job_id: str, provider_config: dict) -> dict
    download_animation(job_id: str, provider_config: dict,
                       destination: pathlib.Path) -> dict | None

The adapter modules are expected at:
    agents/animation_providers/<adapter_module>.py

Each enabled provider entry in config.ai_models.ANIMATION_PROVIDERS must include
at least: name, adapter, enabled, api_key_env, and watermark_free. Provider-
specific values (model_id, base_url, dimensions, duration limits, etc.) can be
included in that entry and are passed unchanged to the adapter.

This architecture supports ten providers and distributes scenes round-robin.
It does NOT claim that ten services currently offer unlimited free generation.
Free tiers, queues, output rights, watermark policies and API access change;
those must be checked before enabling a provider. Never enable a provider with
an unknown watermark policy or an API that requires payment for the intended
volume. The agent never silently falls back to a paid provider.

The agent requests silent output and validates downloaded clips with ffprobe:
minimum resolution, a video stream, and no audio stream. A provider's declared
watermark-free policy is checked, but automated pixel-level watermark detection
is not reliable; visual QC remains a separate quality-control responsibility.
Likewise, motion prompts strongly constrain morphing but cannot mathematically
guarantee that a generative video model will never distort an object.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from config.ai_models import ANIMATION_PROVIDERS
except ImportError:
    ANIMATION_PROVIDERS = None


# ---------------------------------------------------------------------------
# Runtime settings
# ---------------------------------------------------------------------------

OUTPUT_DIR = Path(os.getenv("ANIMATION_OUTPUT_DIR", str(ROOT / "output" / "animations")))
POLL_INTERVAL_SECONDS = int(os.getenv("ANIMATION_POLL_INTERVAL", "12"))
JOB_TIMEOUT_SECONDS = int(os.getenv("ANIMATION_JOB_TIMEOUT", "900"))
MAX_SUBMISSION_ATTEMPTS = int(os.getenv("ANIMATION_SUBMISSION_ATTEMPTS", "2"))
MIN_WIDTH = int(os.getenv("ANIMATION_MIN_WIDTH", "1080"))
MIN_HEIGHT = int(os.getenv("ANIMATION_MIN_HEIGHT", "1920"))
REQUIRE_TEN_PROVIDERS = os.getenv("ANIMATION_REQUIRE_TEN_PROVIDERS", "true").lower() in {
    "1", "true", "yes", "on"
}

# The model is instructed to animate the existing composition, not redesign it.
# These constraints are added to every scene's storyboard-derived instructions.
MOTION_CONSTRAINTS = """
ANIMATION FIDELITY REQUIREMENTS:
- Animate the supplied still image; preserve its original art style, character
  identity, anatomy, object geometry, colours, linework, proportions and layout.
- Do not redesign, replace, duplicate, add, remove, melt, stretch or transform
  characters, objects, symbols or scientific structures.
- No morphing, face drift, identity drift, object substitution, flicker,
  warping, rubber-like deformation, melting, unstable edges or hallucinated
  details. Keep all non-moving elements visually stable.
- Use only the movement explicitly described by the storyboard. Prefer subtle,
  physically coherent movement over dramatic motion. If the requested movement
  cannot be performed without changing the subject, keep the subject stable and
  use restrained camera movement or a simple local motion instead.
- Preserve scientific geometry and cause-and-effect relationships. Do not
  invent motion or imply a physical mechanism absent from the storyboard.
- Output one continuous clip for this scene only, vertical 9:16, high resolution.
- Silent video only: do not generate speech, music, ambience or sound effects.
- No subtitles, captions, labels, logos, signatures, watermarks, borders or
  added text. Captions are added later by the editor.
- No cuts to unrelated scenes, montage, transitions to other scenes or extra
  opening/closing cards. The editor controls scene transitions.
""".strip()


# ---------------------------------------------------------------------------
# Input and provider validation
# ---------------------------------------------------------------------------

def _load_visual_manifest(source: dict | str | Path) -> dict:
    if isinstance(source, dict):
        manifest = source
    else:
        path = Path(source)
        if path.is_dir():
            path = path / "visual-assets.json"
        if not path.is_file():
            raise FileNotFoundError(f"Visual Generator manifest not found: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(manifest, dict):
        raise TypeError("Visual Animator requires a visual-assets manifest dictionary.")
    if manifest.get("status") != "COMPLETED":
        raise ValueError("Visual Generator manifest is not marked COMPLETED.")

    scenes = manifest.get("animator_payload")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Visual Generator manifest has no animator_payload scenes.")

    expected = manifest.get("scene_count")
    if expected is not None and len(scenes) != expected:
        raise ValueError(
            f"Manifest declares {expected} scenes but contains {len(scenes)} animator payloads."
        )

    for index, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Animator payload {index} is not an object.")
        if scene.get("scene_number") != index:
            raise ValueError("Animator payload scenes must be consecutively numbered from 1.")
        image_path = Path(str(scene.get("image_path", "")))
        if not image_path.is_file() or image_path.stat().st_size < 1024:
            raise FileNotFoundError(
                f"Scene {index} image is missing or invalid: {image_path}"
            )
        for field in ("movement", "transition", "narration_segment"):
            if not isinstance(scene.get(field), str):
                raise ValueError(f"Scene {index} is missing valid '{field}'.")
        if not isinstance(scene.get("duration_seconds"), (int, float)) or scene["duration_seconds"] <= 0:
            raise ValueError(f"Scene {index} has invalid duration_seconds.")

    return manifest


def _enabled_providers() -> list[dict]:
    if not isinstance(ANIMATION_PROVIDERS, list):
        raise RuntimeError(
            "config.ai_models.ANIMATION_PROVIDERS is not configured. Add the ten "
            "verified animation provider entries before running this agent."
        )

    providers = [p for p in ANIMATION_PROVIDERS if isinstance(p, dict) and p.get("enabled")]
    if REQUIRE_TEN_PROVIDERS and len(providers) != 10:
        raise RuntimeError(
            f"Exactly 10 enabled animation providers are required; found {len(providers)}. "
            "Set ANIMATION_REQUIRE_TEN_PROVIDERS=false only for controlled testing."
        )
    if not providers:
        raise RuntimeError("No enabled animation providers are configured.")

    for provider in providers:
        required = ("name", "adapter", "api_key_env", "watermark_free")
        missing = [key for key in required if key not in provider]
        if missing:
            raise ValueError(
                f"Animation provider entry is missing fields {missing}: {provider.get('name', 'unnamed')}"
            )
        if provider["watermark_free"] is not True:
            raise RuntimeError(
                f"Provider '{provider['name']}' is not explicitly verified as watermark-free."
            )
        if not os.getenv(provider["api_key_env"]):
            raise RuntimeError(
                f"API key {provider['api_key_env']} for '{provider['name']}' is not available."
            )
        if not provider.get("adapter"):
            raise ValueError(f"Provider '{provider['name']}' has no adapter module.")

    return providers


def _load_adapter(provider: dict):
    module_name = str(provider["adapter"])
    if not module_name.startswith("agents.animation_providers."):
        module_name = f"agents.animation_providers.{module_name}"
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"Could not load adapter '{module_name}' for {provider['name']}. "
            "Create its provider-specific adapter module first."
        ) from exc

    for function_name in (
        "submit_animation", "get_animation_status", "download_animation"
    ):
        if not callable(getattr(module, function_name, None)):
            raise RuntimeError(
                f"Adapter '{module_name}' must implement {function_name}()."
            )
    return module


# ---------------------------------------------------------------------------
# Job creation and provider polling
# ---------------------------------------------------------------------------

def _build_job_payload(scene: dict, project_title: str, provider: dict) -> dict:
    return {
        "project": "Eminence Sign",
        "video_title": project_title,
        "scene_number": scene["scene_number"],
        "input_image_path": scene["image_path"],
        "input_image": Path(scene["image_path"]).read_bytes(),
        "prompt": "\n\n".join([
            "Animate this exact supplied illustration.",
            f"SCENE VISUAL CONCEPT:\n{scene.get('visual_concept', '')}",
            f"SCENE VISUAL DIRECTION:\n{scene.get('visual_direction', '')}",
            f"COMPOSITION:\n{scene.get('composition', '')}",
            f"MOVEMENT:\n{scene['movement']}",
            f"SCIENTIFIC ACCURACY:\n{scene.get('scientific_accuracy_notes', '')}",
            f"CONTINUITY:\n{scene.get('continuity_notes', '')}",
            f"NARRATIVE CONTEXT:\n{scene['narration_segment']}",
            MOTION_CONSTRAINTS,
        ]),
        "duration_seconds": float(scene["duration_seconds"]),
        "width": MIN_WIDTH,
        "height": MIN_HEIGHT,
        "aspect_ratio": "9:16",
        "audio": False,
        "generate_audio": False,
        "watermark": False,
        "scene_instructions": {
            key: scene.get(key)
            for key in (
                "scene_number", "movement", "transition", "caption",
                "start_seconds", "duration_seconds", "visual_type",
                "visual_elements", "scientific_accuracy_notes", "continuity_notes"
            )
        },
        "provider_options": provider.get("generation_options", {}),
    }


def _wait_for_job(adapter, job_id: str, provider: dict) -> dict:
    deadline = time.monotonic() + JOB_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status = adapter.get_animation_status(job_id, provider)
        if not isinstance(status, dict):
            raise RuntimeError(f"{provider['name']} returned an invalid job status.")
        state = str(status.get("status", "")).lower()
        if state in {"completed", "complete", "succeeded", "success", "ready"}:
            return status
        if state in {"failed", "error", "cancelled", "canceled", "rejected"}:
            raise RuntimeError(
                f"{provider['name']} animation job {job_id} failed: "
                f"{status.get('error', status.get('message', status))}"
            )
        time.sleep(max(1, POLL_INTERVAL_SECONDS))
    raise TimeoutError(
        f"{provider['name']} animation job {job_id} exceeded {JOB_TIMEOUT_SECONDS}s."
    )


def _run_provider_job(scene: dict, title: str, provider: dict, destination: Path) -> dict:
    adapter = _load_adapter(provider)
    payload = _build_job_payload(scene, title, provider)
    last_error = None

    for attempt in range(1, MAX_SUBMISSION_ATTEMPTS + 1):
        try:
            submitted = adapter.submit_animation(payload, provider)
            if not isinstance(submitted, dict) or not submitted.get("job_id"):
                raise RuntimeError(
                    f"{provider['name']} adapter did not return a job_id: {submitted}"
                )
            job_id = str(submitted["job_id"])
            _wait_for_job(adapter, job_id, provider)
            destination.parent.mkdir(parents=True, exist_ok=True)
            result = adapter.download_animation(job_id, provider, destination)
            if not destination.is_file() or destination.stat().st_size < 4096:
                raise RuntimeError(
                    f"{provider['name']} did not download a valid clip to {destination}."
                )
            return {
                "provider": provider["name"],
                "adapter": provider["adapter"],
                "job_id": job_id,
                "attempts": attempt,
                "adapter_result": result if isinstance(result, dict) else {},
            }
        except Exception as exc:
            last_error = exc
            if attempt < MAX_SUBMISSION_ATTEMPTS:
                time.sleep(attempt * 3)

    raise RuntimeError(
        f"Scene {scene['scene_number']} failed on {provider['name']} after "
        f"{MAX_SUBMISSION_ATTEMPTS} attempts: {last_error}"
    ) from last_error


# ---------------------------------------------------------------------------
# Clip validation (ffprobe required)
# ---------------------------------------------------------------------------

def _probe_clip(path: Path) -> dict:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError(
            "ffprobe is required to validate animation clips. Install FFmpeg "
            "(which includes ffprobe) in the pipeline environment."
        )

    command = [
        ffprobe, "-v", "error", "-show_entries",
        "stream=codec_type,width,height,duration:format=duration,format_name",
        "-of", "json", str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe could not read {path.name}: {result.stderr[:1000]}")

    metadata = json.loads(result.stdout or "{}")
    streams = metadata.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not video_streams:
        raise RuntimeError(f"{path.name} contains no video stream.")
    if audio_streams:
        raise RuntimeError(f"{path.name} contains an audio stream; silent clips are required.")

    video = video_streams[0]
    width = int(video.get("width", 0))
    height = int(video.get("height", 0))
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        raise RuntimeError(
            f"{path.name} is {width}x{height}; minimum required is "
            f"{MIN_WIDTH}x{MIN_HEIGHT}."
        )

    duration = video.get("duration") or metadata.get("format", {}).get("duration")
    return {
        "width": width,
        "height": height,
        "duration_seconds": float(duration) if duration is not None else None,
        "format_name": metadata.get("format", {}).get("format_name"),
        "audio_streams": 0,
        "video_streams": len(video_streams),
    }


# ---------------------------------------------------------------------------
# Editor handoff
# ---------------------------------------------------------------------------

def _editor_payload(scene: dict, clip_path: Path, probe: dict, provider_result: dict) -> dict:
    return {
        "scene_number": scene["scene_number"],
        "clip_path": str(clip_path),
        "clip_status": "verified_silent_video",
        "start_seconds": scene.get("start_seconds", 0),
        "duration_seconds": scene["duration_seconds"],
        "narration_segment": scene["narration_segment"],
        "caption": scene.get("caption", ""),
        "movement": scene["movement"],
        "transition": scene["transition"],
        "visual_concept": scene.get("visual_concept", ""),
        "visual_direction": scene.get("visual_direction", ""),
        "composition": scene.get("composition", ""),
        "scientific_accuracy_notes": scene.get("scientific_accuracy_notes", ""),
        "continuity_notes": scene.get("continuity_notes", ""),
        "probe": probe,
        "animation_provider": provider_result["provider"],
        "provider_job_id": provider_result["job_id"],
    }


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def animate_visuals(
    visual_manifest: dict | str | Path,
    output_dir: str | Path | None = None,
) -> dict:
    """Animate every generated scene and return a complete editor handoff.

    Scenes are assigned round-robin across the ten enabled providers. Each
    provider receives the still image plus the full scene-specific storyboard
    movement, composition, continuity and scientific-accuracy instructions.

    Args:
        visual_manifest: Dict returned by generate_visuals(), or path to
            output/visuals/visual-assets.json (or its containing directory).
        output_dir: Optional directory for generated clips and manifest.

    Returns:
        Dictionary with clip records and editor_payload entries.
    """
    manifest = _load_visual_manifest(visual_manifest)
    providers = _enabled_providers()
    destination_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)

    title = str(manifest.get("video_title", "Eminence Sign"))
    scenes = manifest["animator_payload"]
    editor_manifest_path = destination_dir / "animation-assets.json"
    result_manifest = {
        "project": "Eminence Sign",
        "video_title": title,
        "status": "RUNNING",
        "scene_count": len(scenes),
        "provider_count": len(providers),
        "distribution": "round_robin",
        "clips": [],
        "editor_payload": [],
        "scene_failures": [],
        "manifest_path": str(editor_manifest_path),
        "quality_policy": {
            "minimum_resolution": f"{MIN_WIDTH}x{MIN_HEIGHT}",
            "audio": "forbidden",
            "watermark_free_provider_required": True,
            "morphing_prevention": "prompt constraints plus downstream visual QC",
        },
    }
    _atomic_write_json(editor_manifest_path, result_manifest)

    for index, scene in enumerate(scenes):
        provider = providers[index % len(providers)]
        scene_number = scene["scene_number"]
        clip_path = destination_dir / f"scene_{scene_number:03d}.mp4"
        print(
            f"[Visual Animator] Scene {scene_number}/{len(scenes)} -> "
            f"{provider['name']}", flush=True
        )

        try:
            provider_result = _run_provider_job(scene, title, provider, clip_path)
            probe = _probe_clip(clip_path)
            clip_record = {
                "scene_number": scene_number,
                "clip_path": str(clip_path.resolve()),
                "size_bytes": clip_path.stat().st_size,
                "status": "verified_silent_video",
                "provider": provider_result["provider"],
                "job_id": provider_result["job_id"],
                "probe": probe,
            }
            result_manifest["clips"].append(clip_record)
            result_manifest["editor_payload"].append(
                _editor_payload(scene, clip_path, probe, provider_result)
            )
        except Exception as exc:
            # Preserve the generated still image as a possible QC-approved fallback.
            result_manifest["scene_failures"].append({
                "scene_number": scene_number,
                "provider": provider.get("name"),
                "error": str(exc),
                "status": "animation_failed_still_fallback_available",
                "image_path": scene.get("image_path"),
            })
            print(
                f"[Visual Animator] Scene {scene_number} failed; "
                f"still-image fallback retained: {exc}", flush=True
            )
        _atomic_write_json(editor_manifest_path, result_manifest)

    # COMPLETED means the animator finished processing every scene. Individual
    # failures are represented explicitly so QC can inspect the still fallbacks.
    result_manifest["status"] = "COMPLETED"
    result_manifest["completed_scene_count"] = len(result_manifest["clips"])
    result_manifest["failed_scene_count"] = len(result_manifest["scene_failures"])
    result_manifest["editor_input_directory"] = str(destination_dir)
    _atomic_write_json(editor_manifest_path, result_manifest)

    print(
        f"[Visual Animator] Completed {len(scenes)} clips. "
        f"Editor manifest: {editor_manifest_path}", flush=True
    )
    return result_manifest


# Alias for pipelines that prefer a stage-specific function name.
def animate_visuals_from_manifest(
    visual_manifest: dict | str | Path,
    output_dir: str | Path | None = None,
) -> dict:
    return animate_visuals(visual_manifest, output_dir=output_dir)


def regenerate_animated_scene(
    correction_request: dict,
    visual_manifest: dict | str | Path,
    output_dir: str | Path | None = None,
) -> dict:
    """Regenerate one animated scene in response to a Quality Control request.

    Reuses the provider that generated the rejected clip where possible. If the
    original provider is unavailable, the first enabled provider is used.
    """
    if not isinstance(correction_request, dict):
        raise TypeError("Animator correction request must be a dictionary.")
    manifest = _load_visual_manifest(visual_manifest)
    scene_number = int(correction_request.get("scene_number", 0))
    scene = next(
        (item for item in manifest["animator_payload"]
         if int(item.get("scene_number", -1)) == scene_number),
        None,
    )
    if scene is None:
        raise ValueError(f"Visual manifest has no scene {scene_number}.")

    source = correction_request.get("original_scene_payload") or {}
    original_provider_name = source.get("animation_provider") or source.get("provider")
    providers = _enabled_providers()
    provider = next(
        (item for item in providers if item.get("name") == original_provider_name),
        providers[0],
    )

    instructions = correction_request.get("correction_instructions") or []
    if not instructions:
        instructions = [
            item.get("correction_instruction", "")
            for item in correction_request.get("issues", [])
            if isinstance(item, dict)
        ]
    instructions = [str(item).strip() for item in instructions if str(item).strip()]
    if not instructions:
        raise ValueError(f"Scene {scene_number} has no actionable correction instructions.")

    revised_scene = dict(scene)
    revised_scene["movement"] = (
        str(scene.get("movement", "Keep movement minimal and stable."))
        + "\n\nQUALITY CONTROL CORRECTIONS:\n"
        + "\n".join(f"- {item}" for item in instructions)
        + "\nPreserve the source illustration and change only the defective motion. "
          "Prefer simpler, slower, stable movement over complex animation."
    )

    title = str(manifest.get("video_title", "Eminence Sign"))
    destination_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"scene_{scene_number:03d}_qc_revision.mp4"

    provider_result = _run_provider_job(revised_scene, title, provider, destination)
    probe = _probe_clip(destination)
    payload = _editor_payload(revised_scene, destination, probe, provider_result)
    result = {
        "status": "regenerated",
        "scene_number": scene_number,
        "clip_path": str(destination.resolve()),
        "size_bytes": destination.stat().st_size,
        "provider": provider_result["provider"],
        "job_id": provider_result["job_id"],
        "probe": probe,
        "editor_payload": payload,
        "source_agent": "visual_animator",
        "correction_instructions": instructions,
    }
    _atomic_write_json(
        destination_dir / f"scene_{scene_number:03d}_qc_revision.json",
        result,
    )
    return result



if __name__ == "__main__":
    raise SystemExit(
        "Import animate_visuals(visual_manifest) from run_pipeline.py. "
        "Configure ten verified provider adapters in config/ai_models.py first."
    )
