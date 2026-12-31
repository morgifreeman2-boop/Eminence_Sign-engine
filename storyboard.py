#!/usr/bin/env python3

from __future__ import annotations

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
)


# ============================================================
# CONFIGURATION
# ============================================================

MIN_SCENES = 16
MAX_SCENES = 20

ART_STYLE = {
    "medium": "Simple playful hand-drawn cartoon illustration",
    "characters": (
        "Oversized circular heads, simple stick limbs, "
        "expressive minimal faces and readable body language"
    ),
    "outlines": (
        "Imperfect black hand-drawn outlines reinforced by "
        "thick, bold contours"
    ),
    "colour": (
        "Flat solid colours with subtle gradient shading "
        "where needed for depth"
    ),
    "composition": (
        "Clean, uncluttered compositions with strong silhouettes, "
        "clear spatial relationships and deliberate visual hierarchy"
    ),
    "captions": (
        "Short, readable captions positioned along the bottom "
        "of the composition"
    ),
    "consistency": (
        "Consistent character proportions, line quality, "
        "colour language and visual identity throughout the video"
    ),
}


# ============================================================
# JSON EXTRACTION
# ============================================================

def _extract_json(text: str) -> Any:

    text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )

    try:
        return json.loads(text)

    except json.JSONDecodeError:

        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end > start:
            return json.loads(text[start:end + 1])

        raise RuntimeError(
            "Storyboard Agent returned invalid JSON."
        )


# ============================================================
# GEMINI CONNECTION
# ============================================================

def _call_model(prompt: str) -> Any:

    stage = get_stage_config("storyboarding")

    if not stage.get("enabled"):
        raise RuntimeError(
            "Storyboarding is disabled in ai_models.py."
        )

    model_config = get_model_config(stage["model"])

    provider = model_config["provider_name"].lower()

    if "google" not in provider and "gemini" not in provider:
        raise RuntimeError(
            "Storyboard Agent requires the Google Gemini provider."
        )

    api_key = get_api_key("google")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing."
        )

    model_id = model_config["model_id"]

    url = (
        model_config["base_url"].rstrip("/")
        + f"/v1beta/models/{model_id}:generateContent"
        + f"?key={api_key}"
    )

    payload = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "You are the Storyboard Agent for Eminence Sign. "
                        "You are a visual storyteller, scientific "
                        "visualisation designer and conceptual-thinking "
                        "specialist. You translate scientific ideas into "
                        "visual experiences that help viewers construct "
                        "mental models. You do not merely illustrate "
                        "spoken sentences. Return valid JSON only."
                    )
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": prompt
                    }
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.75,
            "maxOutputTokens": 12000,
            "responseMimeType": "application/json",
        },
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    for attempt in range(3):

        try:

            with urllib.request.urlopen(
                request,
                timeout=int(
                    os.getenv("REQUEST_TIMEOUT", "180")
                ),
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

            candidates = result.get("candidates", [])

            if not candidates:
                raise RuntimeError(
                    "Gemini returned no storyboard candidates."
                )

            parts = (
                candidates[0]
                .get("content", {})
                .get("parts", [])
            )

            content = "".join(
                part.get("text", "")
                for part in parts
                if isinstance(part, dict)
            )

            if not content.strip():
                raise RuntimeError(
                    "Gemini returned an empty storyboard."
                )

            return _extract_json(content)

        except urllib.error.HTTPError as exc:

            error_body = exc.read().decode(
                "utf-8",
                errors="replace",
            )

            if (
                exc.code in (429, 500, 502, 503, 504)
                and attempt < 2
            ):
                time.sleep(2 ** (attempt + 1))
                continue

            raise RuntimeError(
                f"Gemini API error {exc.code}: "
                f"{error_body[:1200]}"
            ) from exc

        except urllib.error.URLError as exc:

            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue

            raise RuntimeError(
                f"Could not connect to Gemini: {exc}"
            ) from exc

    raise RuntimeError(
        "Storyboard generation failed after retries."
    )


# ============================================================
# SCRIPT AND RESEARCH PREPARATION
# ============================================================

def _prepare_script(script: dict) -> dict:

    if not isinstance(script, dict):
        raise RuntimeError(
            "Storyboard Agent requires a script dictionary."
        )

    required = [
        "video_title",
        "central_thesis",
        "hook",
        "plot",
        "climax",
        "conclusion",
        "final_narration",
    ]

    for field in required:

        if not script.get(field):
            raise RuntimeError(
                f"Script is missing required field: {field}"
            )

    for section in (
        "hook",
        "plot",
        "climax",
        "conclusion",
    ):

        if not isinstance(script[section], dict):
            raise RuntimeError(
                f"Script section '{section}' must be a dictionary."
            )

        if not script[section].get("narration"):
            raise RuntimeError(
                f"Script section '{section}' has no narration."
            )

    return script


def _prepare_research(
    research_records: list[dict],
) -> list[dict]:

    if not isinstance(research_records, list):
        raise RuntimeError(
            "Research records must be supplied as a list."
        )

    if not research_records:
        raise RuntimeError(
            "Storyboard Agent requires scientific research records."
        )

    return research_records


# ============================================================
# STORYBOARD VALIDATION
# ============================================================

def _validate_storyboard(
    result: Any,
    script: dict,
) -> dict:

    if not isinstance(result, dict):
        raise RuntimeError(
            "Storyboard output must be a JSON object."
        )

    required_fields = [
        "video_title",
        "creative_direction",
        "visual_identity",
        "recurring_visual_motifs",
        "storyboard",
        "continuity_rules",
        "production_notes",
    ]

    for field in required_fields:

        if not result.get(field):
            raise RuntimeError(
                f"Storyboard is missing required field: {field}"
            )

    scenes = result["storyboard"]

    if not isinstance(scenes, list):
        raise RuntimeError(
            "Storyboard must be a list of scenes."
        )

    if not MIN_SCENES <= len(scenes) <= MAX_SCENES:
        raise RuntimeError(
            f"Storyboard contains {len(scenes)} scenes. "
            f"Expected {MIN_SCENES}–{MAX_SCENES} scenes."
        )

    required_scene_fields = [
        "scene_number",
        "narrative_section",
        "narration_segment",
        "scene_purpose",
        "viewer_thought",
        "visual_concept",
        "visual_direction",
        "composition",
        "movement",
        "transition",
        "caption",
        "image_prompt",
        "scientific_accuracy_notes",
        "continuity_notes",
    ]

    valid_sections = {
        "HOOK",
        "PLOT",
        "CLIMAX",
        "CONCLUSION",
    }

    previous_end = 0

    for index, scene in enumerate(scenes, start=1):

        if not isinstance(scene, dict):
            raise RuntimeError(
                f"Scene {index} is not a valid object."
            )

        for field in required_scene_fields:

            if field not in scene or scene[field] is None:
                raise RuntimeError(
                    f"Scene {index} is missing: {field}"
                )

        if scene["scene_number"] != index:
            raise RuntimeError(
                "Scene numbers must be consecutive and ordered."
            )

        if scene["narrative_section"] not in valid_sections:
            raise RuntimeError(
                f"Scene {index} has an invalid narrative section."
            )

        if not isinstance(scene["image_prompt"], str):
            raise RuntimeError(
                f"Scene {index} image prompt must be text."
            )

        if len(scene["image_prompt"].strip()) < 80:
            raise RuntimeError(
                f"Scene {index} image prompt is insufficiently detailed."
            )

        if not isinstance(scene["narration_segment"], str):
            raise RuntimeError(
                f"Scene {index} narration segment must be text."
            )

        if not scene["narration_segment"].strip():
            raise RuntimeError(
                f"Scene {index} has no narration segment."
            )

        duration = scene.get("duration_seconds")

        if not isinstance(duration, (int, float)):
            raise RuntimeError(
                f"Scene {index} needs a numeric duration_seconds."
            )

        if duration <= 0:
            raise RuntimeError(
                f"Scene {index} has an invalid duration."
            )

        if scene.get("visual_type") not in {
            "conceptual_metaphor",
            "scientific_diagram",
            "physical_process",
            "thought_experiment",
            "scale_visualisation",
            "spatial_visualisation",
            "character_visualisation",
            "symbolic_visualisation",
            "equation_visualisation",
            "environment_visualisation",
        }:
            raise RuntimeError(
                f"Scene {index} has an invalid visual_type."
            )

        elements = scene.get("visual_elements")

        if not isinstance(elements, list) or not elements:
            raise RuntimeError(
                f"Scene {index} needs visual_elements."
            )

        if len(elements) > 4:
            raise RuntimeError(
                f"Scene {index} exceeds the four-visual-element limit."
            )

        for element in elements:

            if not isinstance(element, dict):
                raise RuntimeError(
                    f"Scene {index} contains an invalid visual element."
                )

            if not element.get("description"):
                raise RuntimeError(
                    f"Scene {index} has an undescribed visual element."
                )

        start = scene.get("start_seconds")

        if not isinstance(start, (int, float)):
            raise RuntimeError(
                f"Scene {index} needs start_seconds."
            )

        if start < previous_end - 0.05:
            raise RuntimeError(
                "Scene timings overlap or are out of order."
            )

        previous_end = start + duration

    narration_sections = {
        "HOOK": script["hook"]["narration"].strip(),
        "PLOT": script["plot"]["narration"].strip(),
        "CLIMAX": script["climax"]["narration"].strip(),
        "CONCLUSION": script["conclusion"]["narration"].strip(),
    }

    for section_name, original_text in narration_sections.items():

        scene_text = " ".join(
            scene["narration_segment"].strip()
            for scene in scenes
            if scene["narrative_section"] == section_name
        )

        if not scene_text:
            raise RuntimeError(
                f"No storyboard scenes cover {section_name}."
            )

        original_words = re.findall(
            r"\b[\w’'-]+\b",
            original_text.lower(),
        )

        scene_words = re.findall(
            r"\b[\w’'-]+\b",
            scene_text.lower(),
        )

        if len(scene_words) < len(original_words) * 0.85:
            raise RuntimeError(
                f"Storyboard narration coverage is incomplete "
                f"for {section_name}."
            )

    total_duration = sum(
        scene["duration_seconds"]
        for scene in scenes
    )

    result["scene_count"] = len(scenes)
    result["total_duration_seconds"] = round(
        total_duration,
        2,
    )

    result["art_style"] = ART_STYLE

    return result


# ============================================================
# STORYBOARD AGENT
# ============================================================

def create_storyboard(
    script: dict,
    research_records: list[dict],
) -> dict:

    script = _prepare_script(script)

    research_records = _prepare_research(
        research_records
    )

    script_json = json.dumps(
        script,
        ensure_ascii=False,
        indent=2,
    )

    research_json = json.dumps(
        research_records,
        ensure_ascii=False,
        indent=2,
    )

    style_json = json.dumps(
        ART_STYLE,
        ensure_ascii=False,
        indent=2,
    )

    prompt = f"""
# ROLE

You are the Storyboard Agent for Eminence Sign.

You are responsible for transforming a scientifically accurate
narrative into a visually intelligent, emotionally engaging and
conceptually powerful sequence of scenes.

You are not a text-to-image prompt generator.

You are not an illustrator that simply draws whatever the narrator
mentions.

You are a visual thinker.

Your responsibility is to decide what the viewer should SEE
in order to understand, imagine, question and mentally reconstruct
the scientific idea being explained.

The narration and visuals must work together, but they must not
merely duplicate each other.

# CHANNEL IDENTITY

Eminence Sign explores:

- Classical Mechanics
- Quantum Physics
- Electromagnetism
- General Relativity

The channel should develop a distinctive visual language:
playful, intellectually serious, scientifically accurate,
imaginative and conceptually rich.

The viewer should feel that the visuals are opening a window
into the structure of reality.

# SCRIPT

{script_json}

# SCIENTIFIC RESEARCH

{research_json}

# REQUIRED ART STYLE

{style_json}

Every scene must follow this art direction.

## Character design

- Oversized circular heads.
- Simple stick limbs.
- Expressive, minimal facial features.
- Clear body language.
- Consistent character proportions.
- Characters should help explain an idea, not become unnecessary
  protagonists in every scene.

## Illustration

- Simple, playful, hand-drawn cartoon appearance.
- Imperfect black outlines.
- Thick, bold contours.
- Flat solid colours.
- Subtle gradient shading where it improves depth.
- Clean compositions.
- Expressive and readable shapes.
- Avoid photorealism and unnecessary visual complexity.

## Captions

- Captions belong along the bottom of the visual composition.
- Use short phrases, not paragraphs.
- Captions should reinforce the conceptual point.
- Do not reproduce the narration as subtitles.
- Do not put essential scientific explanations exclusively
  inside an image.
- Avoid unnecessary text inside generated images.

# THE MOST IMPORTANT VISUAL PRINCIPLE

DO NOT DIRECTLY CONVERT THE SCRIPT INTO IMAGES.

If the narration says:

"An object accelerates because a net force acts on it."

A weak storyboard would simply show an object accelerating.

A stronger storyboard might show:

- Several competing arrows acting on the same object.
- Their individual contributions combining into one resultant.
- The object responding to that resultant.
- A visual transformation that allows the viewer to see
  the relationship between interaction and acceleration.

The visual should reveal the structure behind the sentence.

If the narration says:

"Space and time are connected."

Do not merely show a clock floating in space.

Consider a visual that allows the viewer to imagine how
measurements of distance and time belong to one connected
geometrical structure.

The examples above are illustrations of the principle.
Do not copy them automatically.

For every scene, ask:

"What could the viewer SEE that would help them understand
something that the narration alone cannot easily make visible?"

The visuals should extend the explanation, not decorate it.

# VISUAL THINKING FRAMEWORK

For every scene, independently determine:

1. THE IDEA:
   What is the actual scientific or conceptual idea being explained?

2. THE MENTAL DIFFICULTY:
   What makes this idea difficult to imagine or understand?

3. THE VISUAL SOLUTION:
   What visual arrangement, transformation, analogy, diagram,
   spatial relationship or thought experiment could help?

4. THE VIEWER'S DISCOVERY:
   What should the viewer notice or realise by looking at it?

5. THE SCIENTIFIC LIMIT:
   What could make the visual misleading if interpreted literally?

Use this framework to create visuals that are meaningful,
not merely attractive.

# VISUAL STRATEGIES

Use different visual approaches where appropriate.

## 1. Conceptual metaphors

Turn abstract relationships into visible arrangements.

Examples of possible techniques:

- Objects connected by invisible relationships.
- Interacting shapes.
- Overlapping fields.
- Paths and trajectories.
- Transforming geometric structures.
- Quantities represented through changing proportions.
- Multiple influences combining into one result.

A metaphor must preserve the important relationship.
Never allow an attractive analogy to replace the real mechanism.

## 2. Scientific diagrams

Use diagrams when the viewer needs to understand:

- Direction.
- Magnitude.
- Position.
- Relationships.
- Vectors.
- Forces.
- Fields.
- Motion.
- Geometry.
- Energy changes.
- Cause and effect.

Diagrams must be visually clean and scientifically meaningful.

## 3. Thought experiments

Create visual situations that let viewers mentally test an idea.

Use a thought experiment only when it clarifies the actual
scientific question.

## 4. Scale visualisation

Show relationships across different scales when relevant.

Make clear when scale is symbolic or compressed.

Never imply that a conceptual scale representation is physically
proportional unless it actually is.

## 5. Spatial visualisation

Make invisible structures or abstract relationships imaginable
through carefully designed space, geometry, movement and perspective.

## 6. Physical processes

Show the development of a mechanism over time.

The sequence should make cause and effect visible.

## 7. Symbolic visualisation

Use recurring symbols to represent concepts, quantities or
relationships.

Their meaning must remain consistent throughout the video.

# NARRATIVE VISUAL STRUCTURE

The storyboard must support the script's four-part story.

## PART 1 — HOOK

The opening visual must create immediate visual curiosity.

Do not simply illustrate the first sentence.

Use a striking composition, contradiction, unusual scale,
unexpected relationship or visual question.

The viewer should want to inspect the image and understand
what is happening.

The opening should establish the visual language of the video.

It must connect directly to the central scientific tension.

## PART 2 — PLOT

The visuals should progressively develop the viewer's mental model.

Show the problem becoming clearer.

Use visual progression:

- Establish the initial model.
- Expose its limitation.
- Make the hidden relationship visible.
- Develop the mechanism.
- Prepare the viewer for the breakthrough.

Do not repeat the same visual composition with minor changes.

Every scene must add a meaningful layer of understanding.

## PART 3 — CLIMAX

The climax deserves the strongest conceptual visualisation.

This is where the viewer should SEE the central relationship,
mechanism or structure that resolves the opening tension.

Create a visual payoff that connects earlier motifs and ideas.

The climax should feel like the pieces of a puzzle finally
forming one coherent picture.

Use a decisive transformation, convergence, reveal or change
in perspective where appropriate.

Do not use random explosions, flashes or dramatic effects
as substitutes for conceptual understanding.

## PART 4 — CONCLUSION

The final visuals must communicate resolution.

Return to the opening visual, object, symbol or arrangement
when doing so creates meaningful closure.

Show how the viewer's original interpretation has changed.

The final scene should leave one clear mental image that
represents the central insight.

Avoid unrelated inspirational imagery.

# VISUAL CONTINUITY

Create one complete continuous storyboard.

Do not provide multiple alternative storyboards.

Do not restart the visual direction halfway through.

Establish recurring visual motifs that develop in meaning.

Maintain consistency in:

- Character design.
- Line thickness.
- Colour palette.
- Shape language.
- Scale conventions.
- Symbol meanings.
- Background treatment.
- Caption placement.
- Lighting and shading approach.

A recurring visual element should evolve when the concept evolves.

Do not introduce a new visual style merely because the topic
moves from one scientific concept to another.

# SCENE DESIGN

Create exactly 16–20 scenes for the complete video.

The scenes must follow the narration chronologically.

Each scene must have:

1. Scene number.
2. Narrative section.
3. Exact narration segment.
4. Duration and start time.
5. Scene purpose.
6. What the viewer should think or realise.
7. Visual concept.
8. Visual type.
9. Visual direction.
10. Composition.
11. Visual elements.
12. Movement and animation direction.
13. Transition from the previous scene.
14. Bottom caption.
15. Detailed image-generation prompt.
16. Scientific accuracy notes.
17. Continuity notes.

Do not create scenes simply by dividing the narration into
equal-sized blocks.

Scene boundaries should follow conceptual changes, visual
transformations and moments of discovery.

Some narration may need several visual scenes.

Some narration may be better supported by one sustained visual.

# NARRATION ALIGNMENT

The storyboard must cover the complete script.

Do not rewrite, summarise or paraphrase the narration.

Each scene must contain an exact continuous segment of the script.

Preserve the original wording.

The narration segments must appear in the original script order.

Every part of the hook, plot, climax and conclusion must be covered.

Do not invent additional narration.

# MOVEMENT AND ANIMATION

Every scene must specify how its visual elements move.

Movement must communicate something.

Examples:

- An object changes position to reveal a relationship.
- Arrows combine to show a resultant.
- A shape expands to communicate a change in scale.
- A path bends to communicate geometry.
- A field changes direction or strength.
- Two objects interact and produce a visible consequence.
- A camera moves to reveal a previously hidden spatial relationship.

Specify:

- What moves.
- What remains stationary.
- Direction of movement.
- Whether the movement is continuous or sudden.
- What causes the movement.
- What the viewer should notice.

Avoid unnecessary motion.

Do not animate every object simultaneously.

The visual hierarchy must remain clear.

# IMAGE GENERATION PROMPTS

Each scene must have its own independent image prompt.

The image prompt must be sufficiently detailed to guide image generation.

Include:

- Main subject.
- Spatial arrangement.
- Important visual elements.
- Character appearance where applicable.
- Background.
- Camera framing and perspective.
- Colour and line treatment.
- Lighting and shading.
- Caption placement.
- Relevant continuity requirements.

The prompt must describe the actual visual composition,
not merely repeat the narration.

Do not ask the image generator to create multiple unrelated
scenes inside one image.

Each scene should have one coherent composition.

Maximum four distinct visual elements in each scene.

Do not rely on generated text for scientific labels.
Labels and equations should preferably be added during editing.

Avoid:

- Photorealism.
- CGI.
- 3D-rendered appearances.
- Unnecessary texture.
- Excessive background detail.
- Inconsistent character designs.
- Deformed objects.
- Unreadable scientific diagrams.
- Unnecessary visual clutter.
- Decorative elements with no explanatory purpose.

# SCIENTIFIC ACCURACY

Scientific correctness is more important than visual spectacle.

For every scene:

- Preserve the actual physical relationships.
- Represent directions and vectors correctly.
- Distinguish symbolic representations from literal physical objects.
- Do not imply that an analogy is the physical mechanism.
- Preserve relevant conditions and limitations.
- Do not invent experimental apparatus or results.
- Do not misrepresent quantum phenomena as ordinary macroscopic
  behaviour.
- Do not represent fields as material substances unless clearly
  identified as a visual analogy.
- Do not use incorrect spatial geometry to explain relativity.
- Do not imply causation through visual sequence unless causation
  is scientifically justified.

If a concept cannot be accurately represented through a simple
cartoon, use an explicitly labelled conceptual diagram.

# PRODUCTION EFFICIENCY

The storyboard will later be used by:

- Image Generator Agent.
- Animator Agent.
- Editor Agent.
- Quality Control Agent.

Therefore, every scene must be independently producible.

Avoid instructions that require impossible image generation.

Avoid complicated transformations that cannot be achieved
through simple 2D animation.

Prefer clear layered compositions that can be animated separately.

Use a practical number of elements.

Do not make the image prompt depend on the previous image
being generated perfectly.

Continuity should be described explicitly so each image can
be generated independently.

# OUTPUT REQUIREMENTS

Return one JSON object.

Use this structure:

{{
  "video_title": "Video title",

  "creative_direction": {{
    "core_visual_metaphor": "The central visual idea connecting the video",
    "opening_visual_concept": "The opening visual direction",
    "climax_visual_concept": "The strongest conceptual visual payoff",
    "final_visual_concept": "The closing visual and its meaning",
    "emotional_progression": [
      "Curiosity",
      "Investigation",
      "Discovery",
      "Resolution"
    ]
  }},

  "visual_identity": {{
    "art_style": "Simple playful hand-drawn cartoon",
    "character_design": "Consistent character appearance",
    "line_style": "Imperfect black outlines and thick bold contours",
    "colour_palette": "Flat solid colours and subtle gradients",
    "background_style": "Consistent background treatment",
    "caption_style": "Short bottom-positioned captions",
    "composition_rules": "Visual composition standards"
  }},

  "recurring_visual_motifs": [
    {{
      "motif": "Name or description",
      "meaning": "What it represents",
      "first_appearance": 1,
      "development": "How its meaning or appearance develops",
      "final_payoff": "How it contributes to the conclusion"
    }}
  ],

  "storyboard": [
    {{
      "scene_number": 1,
      "narrative_section": "HOOK",
      "start_seconds": 0,
      "duration_seconds": 4,

      "narration_segment": "Exact script wording",

      "scene_purpose": "Why this scene exists",

      "viewer_thought": "What the viewer should notice, question or realise",

      "visual_type": "conceptual_metaphor",

      "visual_concept": "The deeper idea represented by the visual",

      "visual_direction": "Detailed description of what the viewer sees",

      "composition": {{
        "framing": "Camera framing",
        "perspective": "Viewing angle and spatial perspective",
        "foreground": "Foreground elements",
        "middle_ground": "Middle-ground elements",
        "background": "Background elements",
        "visual_hierarchy": "What should attract attention first"
      }},

      "visual_elements": [
        {{
          "element": "Main element",
          "description": "Appearance and role",
          "position": "Position in composition"
        }}
      ],

      "movement": {{
        "moving_elements": "Elements that move",
        "stationary_elements": "Elements that remain still",
        "action": "Exact movement",
        "direction": "Direction of movement",
        "timing": "When the movement occurs",
        "conceptual_meaning": "What the movement communicates"
      }},

      "transition": {{
        "from_previous_scene": "How this scene connects to the previous one",
        "to_next_scene": "How this scene prepares the next one"
      }},

      "caption": "Short bottom caption",

      "image_prompt": "Complete independent image-generation prompt",

      "scientific_accuracy_notes": [
        "Scientific constraints and important qualifications"
      ],

      "continuity_notes": [
        "Character, colour, symbol and composition consistency requirements"
      ]
    }}
  ],

  "continuity_rules": [
    "Rules that apply across the complete storyboard"
  ],

  "production_notes": {{
    "image_generation": [
      "Instructions for generating the individual scene images"
    ],
    "animation": [
      "Instructions for animating the scene images"
    ],
    "editing": [
      "Instructions for maintaining narration and visual timing"
    ],
    "quality_control": [
      "Visual and scientific errors that must be checked"
    ]
  }}
}}

# FINAL SELF-REVIEW

Before returning the JSON, silently evaluate the storyboard.

Reject and improve any scene that:

- Merely draws the spoken sentence.
- Adds decoration without improving understanding.
- Repeats a previous visual without developing it.
- Uses a misleading scientific analogy.
- Has no clear purpose in the mental journey.
- Contains more than four visual elements.
- Breaks the established art style.
- Cannot reasonably be generated and animated.
- Does not help the viewer imagine the underlying concept.

Check the entire storyboard as one continuous visual argument.

The opening should create curiosity.

The plot should build a mental model.

The climax should make the central relationship visible.

The conclusion should transform the meaning of the opening.

The viewer should finish with more than an image of what was
said. They should leave with a new way to imagine what was
being explained.

Return valid JSON only.
"""

    result = _call_model(prompt)

    return _validate_storyboard(
        result=result,
        script=script,
    )


# ============================================================
# COMMAND-LINE TEST
# ============================================================

if __name__ == "__main__":

    raise SystemExit(
        "Import create_storyboard(script, research_records) "
        "from the production pipeline. "
        "The Storyboard Agent requires a completed script "
        "and scientific research records."
    )
