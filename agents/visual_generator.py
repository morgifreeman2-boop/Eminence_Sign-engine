#!/usr/bin/env python3
"""Eminence Sign Visual Generator Agent.

Consumes the structured storyboard produced by agents/storyboard.py, generates
one still image for each scene with Cloudflare Workers AI (Flux), and writes a
machine-readable handoff manifest for the Visual Animator Agent.

The agent does not animate images or edit the final video. Its output is a
shared folder of scene images plus visual-assets.json. The animator should
consume the manifest's animator_payload entries and use the accompanying
scene timing, movement, transition, caption, and narration instructions.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.ai_models import (
    get_stage_config,
    get_model_config,
    get_api_key,
    get_account_id,
)


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = Path(
    os.getenv("VISUAL_OUTPUT_DIR", str(ROOT / "output" / "visuals"))
)

IMAGE_WIDTH = int(os.getenv("VISUAL_IMAGE_WIDTH", "720"))
IMAGE_HEIGHT = int(os.getenv("VISUAL_IMAGE_HEIGHT", "1280"))
NUM_STEPS = int(os.getenv("FLUX_NUM_STEPS", "4"))
REQUEST_TIMEOUT = int(os.getenv("IMAGE_REQUEST_TIMEOUT", "180"))
MAX_RETRIES = int(os.getenv("IMAGE_MAX_RETRIES", "3"))
RETRY_DELAY = float(os.getenv("IMAGE_RETRY_DELAY", "3"))

# Cloudflare Flux Schnell supports a small number of inference steps.
# Keep this configurable, but reject obviously invalid values early.
if not 1 <= NUM_STEPS <= 8:
    raise ValueError("FLUX_NUM_STEPS must be between 1 and 8.")

if IMAGE_WIDTH <= 0 or IMAGE_HEIGHT <= 0:
    raise ValueError("Visual image dimensions must be positive integers.")


ART_STYLE = {
    "medium": "Simple playful hand-drawn cartoon illustration",
    "characters": (
        "Oversized circular heads, simple stick limbs, expressive minimal "
        "faces and readable body language"
    ),
    "outlines": (
        "Imperfect black hand-drawn outlines reinforced by thick, bold contours"
    ),
    "colour": "Flat solid colours with subtle gradient shading where useful",
    "composition": (
        "Clean, uncluttered compositions with strong silhouettes, clear spatial "
        "relationships and deliberate visual hierarchy"
    ),
    "format": "Vertical 9:16 composition",
}


# ============================================================
# INPUT VALIDATION
# ============================================================

def _require_text(value: Any, field: str, scene_number: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Storyboard scene {scene_number} is missing valid '{field}'."
        )
    return value.strip()


def _normalise_storyboard(storyboard: dict) -> tuple[dict, list[dict]]:
    """Validate the storyboard structure without rewriting its content."""

    if not isinstance(storyboard, dict):
        raise TypeError("Visual Generator requires a storyboard dictionary.")

    scenes = storyboard.get("storyboard")

    if not isinstance(scenes, list) or not scenes:
        raise ValueError(
            "Storyboard must contain a non-empty 'storyboard' scene list."
        )

    if not storyboard.get("video_title"):
        raise ValueError("Storyboard is missing 'video_title'.")

    if not storyboard.get("art_style"):
        storyboard_style = ART_STYLE
    else:
        storyboard_style = storyboard["art_style"]

    required_fields = [
        "scene_number",
        "narration_segment",
        "visual_concept",
        "visual_direction",
        "composition",
        "movement",
        "transition",
        "caption",
        "image_prompt",
        "scientific_accuracy_notes",
        "continuity_notes",
        "visual_type",
        "visual_elements",
        "start_seconds",
        "duration_seconds",
    ]

    for expected_number, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Storyboard scene {expected_number} is not an object.")

        for field in required_fields:
            if field not in scene or scene[field] is None:
                raise ValueError(
                    f"Storyboard scene {expected_number} is missing '{field}'."
                )

        if scene["scene_number"] != expected_number:
            raise ValueError(
                "Storyboard scenes must be numbered consecutively from 1."
            )

        _require_text(scene["image_prompt"], "image_prompt", expected_number)
        _require_text(scene["visual_direction"], "visual_direction", expected_number)
        _require_text(scene["composition"], "composition", expected_number)

        if not isinstance(scene["visual_elements"], list):
            raise ValueError(
                f"Scene {expected_number} visual_elements must be a list."
            )

        if len(scene["visual_elements"]) > 4:
            raise ValueError(
                f"Scene {expected_number} exceeds the four-visual-element limit."
            )

        if not isinstance(scene["start_seconds"], (int, float)):
            raise ValueError(f"Scene {expected_number} has invalid start_seconds.")

        if not isinstance(scene["duration_seconds"], (int, float)):
            raise ValueError(f"Scene {expected_number} has invalid duration_seconds.")

        if scene["start_seconds"] < 0 or scene["duration_seconds"] <= 0:
            raise ValueError(f"Scene {expected_number} has invalid timing values.")

    return storyboard, scenes


# ============================================================
# PROMPT CONSTRUCTION
# ============================================================

def _format_visual_elements(elements: list[Any]) -> str:
    descriptions = []

    for index, element in enumerate(elements, start=1):
        if isinstance(element, dict):
            description = element.get("description", "")
            role = element.get("role") or element.get("purpose")
            if role:
                descriptions.append(f"{index}. {description} (role: {role})")
            else:
                descriptions.append(f"{index}. {description}")
        else:
            descriptions.append(f"{index}. {str(element)}")

    return "\n".join(descriptions) if descriptions else "No separate elements listed."


def _build_image_prompt(storyboard: dict, scene: dict) -> str:
    """Combine the storyboard's visual instructions into one complete prompt."""

    style = storyboard.get("art_style") or ART_STYLE
    scene_number = scene["scene_number"]

    recurring_motifs = storyboard.get("recurring_visual_motifs", [])
    continuity_rules = storyboard.get("continuity_rules", [])

    if isinstance(recurring_motifs, (dict, list)):
        recurring_text = json.dumps(
            recurring_motifs, ensure_ascii=False, indent=2
        )
    else:
        recurring_text = str(recurring_motifs)

    if isinstance(continuity_rules, (dict, list)):
        continuity_text = json.dumps(
            continuity_rules, ensure_ascii=False, indent=2
        )
    else:
        continuity_text = str(continuity_rules)

    style_text = json.dumps(style, ensure_ascii=False, indent=2)

    prompt = f"""
Create ONE finished still illustration for Eminence Sign, scene {scene_number}.
This image is a starting frame for a later animation. Follow the scene-specific
instructions below closely. Do not combine multiple storyboard scenes into one
image. Do not create a collage, storyboard sheet, contact sheet, or sequence of
panels. Produce one coherent composition only.

CHANNEL ART STYLE
{style_text}

GLOBAL VISUAL IDENTITY
{storyboard.get('visual_identity', '')}

RECURRING VISUAL MOTIFS
{recurring_text}

GLOBAL CONTINUITY RULES
{continuity_text}

SCENE TYPE
{scene.get('visual_type', '')}

SCENE'S CENTRAL VISUAL CONCEPT
{scene.get('visual_concept', '')}

EXACT VISUAL DIRECTION
{scene.get('visual_direction', '')}

COMPOSITION AND SPATIAL ARRANGEMENT
{scene.get('composition', '')}

VISUAL ELEMENTS (MAXIMUM FOUR)
{_format_visual_elements(scene.get('visual_elements', []))}

DETAILED IMAGE-GENERATION PROMPT FROM THE STORYBOARD
{scene.get('image_prompt', '')}

SCIENTIFIC ACCURACY CONSTRAINTS
{scene.get('scientific_accuracy_notes', '')}

SCENE CONTINUITY NOTES
{scene.get('continuity_notes', '')}

NARRATIVE CONTEXT (FOR MEANING ONLY; DO NOT DRAW THE SENTENCE LITERALLY)
{scene.get('narration_segment', '')}

RENDERING REQUIREMENTS
- Preserve the storyboard's intended scientific relationships and geometry.
- Make the main conceptual relationship immediately readable at phone size.
- Use the specified playful hand-drawn cartoon style: oversized circular heads
  where characters are needed, simple stick limbs, expressive minimal faces,
  imperfect black outlines, thick bold contours and flat solid colours.
- Use subtle gradient shading only where it improves depth or separation.
- Use a vertical 9:16 composition with important subjects inside safe margins.
- Keep the visual uncluttered; do not introduce decorative objects that compete
  with the scientific idea.
- Maintain character, object, symbol, colour and line-style continuity.
- Do not add scientific claims, symbols, arrows, labels or mechanisms that
  contradict or go beyond the storyboard's accuracy notes.
- Do not invent extra characters or visual elements.
- Do not render words, letters, equations, watermarks, logos or captions into
  the image. The editor will add the exact caption as a separate overlay.
- Leave a visually calm lower area suitable for the editor's caption overlay,
  without obscuring essential parts of the scene.
- No photorealism, 3D CGI, glossy rendering, stock-photo aesthetics or complex
  cinematic realism. This is a clean, hand-drawn educational cartoon.

Return only the image. Do not return an explanation.
""".strip()

    return prompt


# ============================================================
# CLOUDFLARE FLUX CONNECTION
# ============================================================

def _cloudflare_configuration() -> tuple[str, str, str]:
    stage = get_stage_config("visual_generation")

    if not stage.get("enabled"):
        raise RuntimeError("Visual generation is disabled in config/ai_models.py.")

    model_config = get_model_config(stage.get("model"))
    provider = model_config.get("provider")

    if provider != "cloudflare":
        raise RuntimeError(
            "The visual_generation stage must use a Cloudflare image model."
        )

    api_token = get_api_key("cloudflare")
    account_id = get_account_id("cloudflare")
    model_id = model_config.get("model_id")

    if not api_token:
        raise RuntimeError("CLOUDFLARE_API_TOKEN is missing.")

    if not account_id:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID is missing.")

    if not model_id:
        raise RuntimeError("Cloudflare image model_id is missing from ai_models.py.")

    return api_token, account_id, model_id


def _decode_image_response(response: bytes, content_type: str) -> bytes:
    """Accept Cloudflare's direct image response or base64 JSON response."""

    if response.startswith(b"\x89PNG\r\n\x1a\n"):
        return response

    if response.startswith(b"\xff\xd8\xff"):
        return response

    try:
        payload = json.loads(response.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cloudflare returned an unrecognised image response ({content_type})."
        ) from exc

    if isinstance(payload, dict):
        if payload.get("success") is False:
            errors = payload.get("errors") or payload.get("messages") or payload
            raise RuntimeError(f"Cloudflare image generation failed: {errors}")

        result = payload.get("result", payload)

        if isinstance(result, dict):
            for key in ("image", "base64", "data"):
                value = result.get(key)
                if isinstance(value, str) and value.strip():
                    try:
                        decoded = base64.b64decode(value, validate=True)
                    except Exception:
                        continue
                    if decoded.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
                        return decoded

    raise RuntimeError("Cloudflare response did not contain a valid PNG or JPEG image.")


def _generate_image(prompt: str, destination: Path) -> dict:
    api_token, account_id, model_id = _cloudflare_configuration()

    endpoint = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{account_id}/ai/run/{model_id}"
    )

    body = {
        "prompt": prompt,
        "width": IMAGE_WIDTH,
        "height": IMAGE_HEIGHT,
        "num_steps": NUM_STEPS,
    }

    request_data = json.dumps(body).encode("utf-8")

    for attempt in range(1, MAX_RETRIES + 1):
        request = urllib.request.Request(
            endpoint,
            data=request_data,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
                "Accept": "image/png, application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=REQUEST_TIMEOUT,
            ) as response:
                content_type = response.headers.get("Content-Type", "")
                image_bytes = _decode_image_response(
                    response.read(),
                    content_type,
                )

            if len(image_bytes) < 1024:
                raise RuntimeError("Generated image is unexpectedly small.")

            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = destination.with_suffix(destination.suffix + ".tmp")
            temporary_path.write_bytes(image_bytes)
            temporary_path.replace(destination)

            return {
                "status": "generated",
                "path": str(destination),
                "size_bytes": destination.stat().st_size,
                "content_type": content_type,
                "attempts": attempt,
                "model_id": model_id,
            }

        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")[:2000]
            retryable = exc.code in {408, 409, 425, 429, 500, 502, 503, 504}
            message = (
                f"Cloudflare HTTP {exc.code}: {error_body or exc.reason}"
            )

            if not retryable or attempt >= MAX_RETRIES:
                raise RuntimeError(message) from exc

        except (urllib.error.URLError, TimeoutError, RuntimeError) as exc:
            message = str(exc)

            if attempt >= MAX_RETRIES:
                raise RuntimeError(
                    f"Image generation failed after {attempt} attempts: {message}"
                ) from exc

        time.sleep(RETRY_DELAY * attempt)

    raise RuntimeError("Image generation stopped without producing an image.")


# ============================================================
# ANIMATOR HANDOFF
# ============================================================

def _animator_scene_payload(scene: dict, image_path: str) -> dict:
    """Preserve all editing/animation instructions beside the generated image."""

    return {
        "scene_number": scene["scene_number"],
        "image_path": image_path,
        "visual_type": scene["visual_type"],
        "narration_segment": scene["narration_segment"],
        "start_seconds": scene["start_seconds"],
        "duration_seconds": scene["duration_seconds"],
        "movement": scene["movement"],
        "transition": scene["transition"],
        "caption": scene["caption"],
        "scene_purpose": scene.get("scene_purpose", ""),
        "viewer_thought": scene.get("viewer_thought", ""),
        "visual_concept": scene["visual_concept"],
        "visual_direction": scene["visual_direction"],
        "composition": scene["composition"],
        "visual_elements": scene["visual_elements"],
        "scientific_accuracy_notes": scene["scientific_accuracy_notes"],
        "continuity_notes": scene["continuity_notes"],
    }


def _write_manifest(manifest: dict, manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(manifest_path)


# ============================================================
# PUBLIC AGENT FUNCTION
# ============================================================

def generate_visuals(
    storyboard: dict,
    output_dir: str | Path | None = None,
) -> dict:
    """Generate every storyboard scene image and return animator handoff data.

    Args:
        storyboard: Complete dictionary returned by create_storyboard().
        output_dir: Optional destination for generated images and manifest.

    Returns:
        A manifest dictionary containing image records and animator_payload.
        The animator should receive this return value, or read the generated
        visual-assets.json file from the same shared output directory.

    Raises:
        RuntimeError: If configuration, image generation, or file writing fails.
        ValueError: If the storyboard does not satisfy the required structure.
    """

    storyboard, scenes = _normalise_storyboard(storyboard)

    destination_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = destination_dir / "visual-assets.json"

    manifest = {
        "project": "Eminence Sign",
        "video_title": storyboard["video_title"],
        "status": "RUNNING",
        "scene_count": len(scenes),
        "image_dimensions": {
            "width": IMAGE_WIDTH,
            "height": IMAGE_HEIGHT,
            "aspect_ratio": "9:16",
        },
        "image_model": None,
        "images": [],
        "animator_payload": [],
        "manifest_path": str(manifest_path),
    }

    _write_manifest(manifest, manifest_path)

    # Resolve and validate credentials before spending time on the first scene.
    _, _, model_id = _cloudflare_configuration()
    manifest["image_model"] = model_id
    _write_manifest(manifest, manifest_path)

    for scene in scenes:
        scene_number = scene["scene_number"]
        filename = f"scene_{scene_number:03d}.png"
        image_path = destination_dir / filename
        prompt = _build_image_prompt(storyboard, scene)

        print(
            f"[Visual Generator] Generating scene {scene_number}/{len(scenes)}...",
            flush=True,
        )

        generation = _generate_image(prompt, image_path)

        image_record = {
            "scene_number": scene_number,
            "filename": filename,
            "image_path": str(image_path),
            "status": generation["status"],
            "size_bytes": generation["size_bytes"],
            "generation_attempts": generation["attempts"],
            "model_id": generation["model_id"],
            "prompt": prompt,
        }

        manifest["images"].append(image_record)
        manifest["animator_payload"].append(
            _animator_scene_payload(scene, str(image_path))
        )
        _write_manifest(manifest, manifest_path)

    manifest["status"] = "COMPLETED"
    manifest["completed_scene_count"] = len(manifest["images"])
    manifest["animator_input_directory"] = str(destination_dir)
    _write_manifest(manifest, manifest_path)

    print(
        f"[Visual Generator] Completed {len(scenes)} scene images. "
        f"Animator manifest: {manifest_path}",
        flush=True,
    )

    return manifest


# Compatibility alias for a pipeline that uses the singular stage name.
def generate_visuals_from_storyboard(
    storyboard: dict,
    output_dir: str | Path | None = None,
) -> dict:
    return generate_visuals(storyboard, output_dir=output_dir)


def regenerate_visual_scene(
    correction_request: dict,
    output_dir: str | Path | None = None,
) -> dict:
    """Regenerate one still image using Quality Control's specific feedback.

    The correction request is expected to contain scene_number, issues,
    correction_instructions, and the original image record. The original
    generation prompt is retained and the QC instructions are appended.
    """
    if not isinstance(correction_request, dict):
        raise TypeError("Visual Generator correction request must be a dictionary.")

    scene_number = int(correction_request.get("scene_number", 0))
    if scene_number < 1:
        raise ValueError("Correction request has an invalid scene_number.")

    original = correction_request.get("original_scene_payload") or {}
    original_prompt = original.get("prompt")
    if not isinstance(original_prompt, str) or not original_prompt.strip():
        raise ValueError(
            f"Scene {scene_number} correction request is missing its original image prompt."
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
        raise ValueError(f"Scene {scene_number} has no actionable QC correction instructions.")

    destination_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"scene_{scene_number:03d}_qc_revision.png"

    corrected_prompt = (
        original_prompt
        + "\n\nQUALITY CONTROL REGENERATION — REQUIRED CORRECTIONS:\n"
        + "\n".join(f"- {item}" for item in instructions)
        + "\n\nPreserve all correct original composition, subject identity, art style, "
          "colour palette and scientific structure. Change only what is necessary "
          "to eliminate the listed defects. Do not introduce new objects or details."
    )

    generation = _generate_image(corrected_prompt, destination)
    result = {
        "status": "regenerated",
        "scene_number": scene_number,
        "image_path": str(destination.resolve()),
        "size_bytes": destination.stat().st_size,
        "generation": generation,
        "correction_instructions": instructions,
        "prompt": corrected_prompt,
        "source_agent": "visual_generator",
    }
    _write_manifest(
        {
            "project": "Eminence Sign",
            "status": "COMPLETED",
            "scene_number": scene_number,
            "regenerated_image": result,
        },
        destination_dir / f"scene_{scene_number:03d}_qc_revision.json",
    )
    return result




if __name__ == "__main__":
    raise SystemExit(
        "Import generate_visuals(storyboard) from the production pipeline. "
        "This agent requires a completed storyboard dictionary."
    )
