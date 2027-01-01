#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any


ROOT = __file__
PROJECT_ROOT = __import__("pathlib").Path(ROOT).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.ai_models import (
    get_stage_config,
    get_model_config,
    get_api_key,
)


# ==================================================
# JSON EXTRACTION
# ==================================================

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
            "Scriptwriter returned invalid JSON."
        )


# ==================================================
# MODEL CONNECTION
# ==================================================

def _call_model(prompt: str) -> Any:

    stage = get_stage_config("scriptwriting")

    if not stage.get("enabled"):
        raise RuntimeError(
            "Scriptwriting is disabled in ai_models.py."
        )

    model_config = get_model_config(stage["model"])
    provider = model_config["provider_name"].lower()

    if "groq" not in provider:
        raise RuntimeError(
            "Scriptwriter currently requires the Groq provider."
        )

    api_key = get_api_key("groq")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing."
        )

    url = (
        model_config["base_url"].rstrip("/")
        + "/chat/completions"
    )

    payload = {
        "model": model_config["model_id"],
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the Scriptwriter Agent for Eminence Sign. "
                    "You create intellectually compelling scientific "
                    "stories with precise reasoning, powerful narrative "
                    "structure and earned emotional satisfaction. "
                    "You never sacrifice truth for retention. "
                    "Return valid JSON only."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "response_format": {
            "type": "json_object"
        },
        "max_completion_tokens": 7000,
        "temperature": 0.75,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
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

            content = (
                result.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

            if not content:
                raise RuntimeError(
                    "Groq returned an empty script."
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
                f"Groq API error {exc.code}: "
                f"{error_body[:1000]}"
            ) from exc

        except urllib.error.URLError as exc:

            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue

            raise RuntimeError(
                f"Could not connect to Groq: {exc}"
            ) from exc

    raise RuntimeError(
        "Scriptwriting failed after retries."
    )


# ==================================================
# SCRIPT VALIDATION
# ==================================================

def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w’'-]+\b", text))


def _validate_script(result: Any) -> dict:

    if not isinstance(result, dict):
        raise RuntimeError(
            "Scriptwriter returned an invalid object."
        )

    required_fields = [
        "video_title",
        "central_thesis",
        "viewer_transformation",
        "hook",
        "plot",
        "climax",
        "conclusion",
        "final_narration",
        "retention_strategy",
    ]

    for field in required_fields:
        if not result.get(field):
            raise RuntimeError(
                f"Scriptwriter is missing: {field}"
            )

    for section in ("hook", "plot", "climax", "conclusion"):

        if not isinstance(result[section], dict):
            raise RuntimeError(
                f"Script section '{section}' must be an object."
            )

        for field in ("purpose", "narration"):
            if not result[section].get(field):
                raise RuntimeError(
                    f"Script section '{section}' is missing {field}."
                )

    narration = result["final_narration"]

    if not isinstance(narration, str):
        raise RuntimeError(
            "Final narration must be a string."
        )

    narration = narration.strip()
    words = _word_count(narration)

    if words < 170 or words > 240:
        raise RuntimeError(
            f"Final narration contains {words} words. "
            "Expected 170–240 words for the target video duration."
        )

    sections = [
        result["hook"]["narration"].strip(),
        result["plot"]["narration"].strip(),
        result["climax"]["narration"].strip(),
        result["conclusion"]["narration"].strip(),
    ]

    reconstructed = " ".join(sections)

    if _word_count(reconstructed) < 150:
        raise RuntimeError(
            "The four narrative sections are incomplete."
        )

    if not isinstance(result["retention_strategy"], list):
        raise RuntimeError(
            "Retention strategy must be a list."
        )

    if len(result["retention_strategy"]) < 4:
        raise RuntimeError(
            "At least four retention mechanisms must be documented."
        )

    result["final_narration"] = narration
    result["word_count"] = words

    return result


# ==================================================
# SCRIPTWRITER AGENT
# ==================================================

def write_script(
    topic_plan: dict,
    research_records: list[dict],
    revision_feedback: dict | None = None,
) -> dict:

    if not isinstance(topic_plan, dict):
        raise RuntimeError(
            "Scriptwriter requires a valid topic plan."
        )

    if not isinstance(research_records, list):
        raise RuntimeError(
            "Research records must be supplied as a list."
        )

    if not research_records:
        raise RuntimeError(
            "Scriptwriter cannot work without research records."
        )

    required_plan_fields = [
        "topic",
        "central_question",
        "domain",
    ]

    for field in required_plan_fields:
        if not topic_plan.get(field):
            raise RuntimeError(
                f"Topic plan is missing: {field}"
            )

    research_json = json.dumps(
        research_records,
        ensure_ascii=False,
        indent=2,
    )

    topic_json = json.dumps(
        topic_plan,
        ensure_ascii=False,
        indent=2,
    )

revision_context = ""

if revision_feedback:
    revision_context = f"""
# ENTERTAINMENT RATING AGENT CORRECTIONS

{json.dumps(revision_feedback, ensure_ascii=False, indent=2)}

You must address the priority corrections.

Preserve the scientifically valid strengths identified by
the Entertainment Rating Agent.

Do not introduce unsupported claims or weaken the
central conceptual breakthrough.

Return the complete revised script using the original JSON schema.
"""

    prompt = f"""
# ROLE

You are the Scriptwriter Agent for Eminence Sign.

Your responsibility is to write the STORY that becomes the plot
of the entire video.

You are not writing a textbook summary, a list of facts, a lecture,
or a conventional social-media script.

You are constructing a short intellectual journey in which the
viewer begins with one mental model, encounters a problem with it,
investigates that problem, experiences a conceptual breakthrough,
and leaves with a more accurate understanding of physical reality.

The story must feel deliberately constructed rather than assembled
from generic content-writing formulas.

# CHANNEL IDENTITY

Eminence Sign explores:

- Classical Mechanics
- Quantum Physics
- Electromagnetism
- General Relativity

The channel investigates how physical reality works through
mechanisms, relationships, mathematical structure and conceptual
reasoning.

The channel must develop a recognisable intellectual identity.

It should make viewers feel that they are discovering how to think
about reality, not merely collecting interesting facts.

# INPUT TOPIC PLAN

{topic_json}

# RETRIEVED SCIENTIFIC RESEARCH

{research_json}
{revision_context}

# PRIMARY OBJECTIVE

Build one coherent story around ONE central conceptual breakthrough.

The video must have a beginning, a developing conflict, a decisive
revelation and a satisfying resolution.

Every sentence must contribute to at least one of these:

1. Establishing the question.
2. Increasing the importance of the question.
3. Developing the reasoning.
4. Revealing necessary evidence.
5. Preparing the conceptual breakthrough.
6. Delivering the breakthrough.
7. Resolving the opening question.

Remove sentences that merely repeat, decorate or delay the explanation.

# NARRATIVE PSYCHOLOGY

Use psychological principles of attention, expectation, curiosity,
cognitive conflict and satisfaction.

Apply them deliberately, but never manipulate viewers through
deception, fabricated urgency, fear, humiliation or false claims.

The viewer should remain because each part of the story creates
a genuine reason to understand what comes next.

## 1. THE HOOK — CREATE AN UNRESOLVED MENTAL PROBLEM

The opening must interrupt an assumption, expose a contradiction,
or present a consequence that the viewer cannot comfortably explain.

Use one of these approaches when scientifically appropriate:

- An apparently obvious idea that becomes questionable.
- A familiar phenomenon whose real mechanism is unexpected.
- A precise question with an unintuitive consequence.
- A conflict between what intuition predicts and what physics shows.
- A surprising relationship between two physical quantities.

Psychological mechanisms:

- Curiosity gap: reveal enough to establish a question, but not
  enough to resolve it.
- Cognitive dissonance: place the viewer's existing mental model
  under a legitimate challenge.
- Prediction: make the viewer form an expectation that the story
  will later test.
- Personal relevance: connect the abstract idea to something the
  viewer can imagine, observe or reason about.

Rules:

- Do not begin with "Did you know?"
- Do not use "Imagine a world where..." unless genuinely necessary.
- Do not use empty claims such as "This will blow your mind."
- Do not promise a revelation the video cannot deliver.
- Do not hide a simple answer merely to manufacture suspense.
- Do not make the opening question unrelated to the actual topic.

The hook must establish the central question or tension immediately.

## 2. THE PLOT — DEVELOP THE QUESTION THROUGH REASONING

The plot is the intellectual journey between the hook and climax.

It must not become a catalogue of facts.

Develop it through a sequence of connected reasoning steps:

A. Establish the initial mental model.
B. Show what that model predicts or assumes.
C. Introduce the observation, mechanism or evidence that creates
   a problem for that model.
D. Investigate why the problem occurs.
E. Narrow the possibilities until the deeper explanation becomes
   necessary.

Use progressive disclosure:

- Reveal information in an order that makes each new piece useful.
- Each explanation should create the next meaningful question.
- Each answer should reduce uncertainty while opening the next
  necessary layer of understanding.
- Do not reveal the entire conclusion in the opening.
- Do not withhold information that the viewer needs to understand
  the reasoning.

Maintain a causal chain. The viewer should understand why one
statement follows from the previous one.

Use concrete physical situations, thought experiments, comparisons
or visualisable mechanisms where they improve understanding.

Avoid artificial storytelling characters, unnecessary fictional
scenarios and dramatic events unrelated to the physics.

## 3. THE CLIMAX — DELIVER THE CONCEPTUAL BREAKTHROUGH

The climax is the point at which the story's central tension is
resolved by the strongest explanatory insight.

It must feel earned by the reasoning that came before it.

The climax should:

- Reveal the mechanism or relationship that resolves the problem.
- Reorganise the viewer's understanding of the opening question.
- Connect the important pieces of the plot.
- Explain why the initial intuition or assumption was incomplete.
- Deliver the most intellectually important statement in the video.

Use a clear moment of conceptual reversal where appropriate:
the viewer realises that the important issue was not what they
initially thought, but something more fundamental.

Do not confuse surprise with understanding.

A surprising sentence without a clear explanation is not a climax.

The viewer must be able to explain what changed in their mental
model after hearing it.

## 4. THE CONCLUSION — PROVIDE CLOSURE AND SATISFACTION

The conclusion must complete the psychological and intellectual
journey.

It must:

- Answer the question established in the hook.
- Show how the climax resolves the plot.
- State the resulting mental model clearly.
- Leave the viewer with a meaningful implication, consequence
  or new question that naturally follows from the explanation.

Use closure:

The viewer should feel that the journey reached a destination.

Use a final resonance:

The last thought should make the viewer reconsider the opening
idea with their newly acquired understanding.

The conclusion must not introduce an unrelated new topic.

Avoid generic endings such as:

- "And that's the power of science."
- "The universe is amazing."
- "Let that sink in."
- "Follow for more."
- "You won't look at the world the same way again."

Do not force a call to action into the scientific conclusion.
If a call to action is needed, it must be separate and must not
weaken the final intellectual statement.

# RETENTION AND SATISFACTION DESIGN

Use the following mechanisms throughout the story:

1. OPEN LOOP:
   Establish one central unresolved question and close it by the end.

2. PROGRESSIVE REVELATION:
   Make each section reveal a necessary new part of the explanation.

3. EXPECTATION AND REVISION:
   Let the viewer form a reasonable prediction, then test or refine it.

4. CAUSAL MOMENTUM:
   Make the next sentence feel necessary because of the previous one.

5. STAKES OF UNDERSTANDING:
   Show what is misunderstood or what becomes explainable once
   the question is resolved. Do not invent physical danger or
   exaggerated consequences.

6. PAYOFF:
   Make the climax answer the question that created the curiosity.

7. CLOSURE:
   Resolve the opening tension and leave one durable insight.

Do not insert a new question every few seconds just to retain attention.
Do not use repetitive cliffhangers.
Do not repeatedly announce that something is surprising.
Do not stretch a simple explanation into artificial suspense.

Retention must emerge from the quality and structure of the reasoning.

# SCIENTIFIC INTEGRITY

Research is the authority for factual claims.

- Use only claims supported by the supplied research records
  or clearly established principles necessary to explain them.
- Never invent experimental results, equations, quotations,
  scientific discoveries, researchers or citations.
- Do not treat an abstract as if it were a complete paper.
- Distinguish established physics from interpretations,
  approximations and unresolved questions.
- Preserve the conditions and limitations under which a claim holds.
- Do not use misleading analogies as literal explanations.
- If the evidence is insufficient for a dramatic claim, remove
  the claim rather than exaggerating it.
- Do not create a false controversy between established science
  and an invented opposing position.

The story must remain scientifically defensible even if its
dramatic language is removed.

# VOICE AND WRITING STYLE

Write for spoken narration.

- Natural, precise and intellectually confident.
- Strong verbs and concrete statements.
- Varied sentence lengths.
- Short sentences at moments of conceptual importance.
- Longer sentences only when the reasoning requires them.
- No unnecessary jargon.
- Explain technical terms when they first become necessary.
- No generic influencer language.
- No motivational filler.
- No repetitive rhetorical questions.
- No artificial excitement.
- No empty adjectives such as "insane", "crazy" or "mind-blowing".

The writing should sound like a thoughtful person reasoning
through a difficult idea, not an advertisement.

# LENGTH

Target approximately 90 seconds of narration.

Aim for 205–220 spoken words.

Scientific clarity takes priority over the exact word count.
Do not add filler to reach the target.

# REQUIRED STORY STRUCTURE

Create exactly four narrative sections:

1. HOOK
2. PLOT
3. CLIMAX
4. CONCLUSION

The narration in these four sections must combine into the final
narration in the same order.

The final narration must contain the exact spoken wording from
the four sections. Do not create a separate alternative script.

# OUTPUT FORMAT

Return one JSON object with this exact structure:

{{
  "video_title": "A precise and compelling title",
  "central_thesis": "The single scientific insight the video establishes",
  "viewer_transformation": {{
    "starting_model": "What the viewer is likely to assume initially",
    "ending_model": "The more accurate understanding they should leave with"
  }},
  "story_arc": {{
    "opening_tension": "The unresolved intellectual problem",
    "development": "How the story progressively investigates it",
    "turning_point": "The decisive conceptual change",
    "resolution": "How the original problem is resolved"
  }},
  "hook": {{
    "purpose": "The psychological and intellectual purpose",
    "narration": "Exact spoken hook"
  }},
  "plot": {{
    "purpose": "The reasoning and narrative function",
    "narration": "Exact spoken plot"
  }},
  "climax": {{
    "purpose": "The conceptual breakthrough being delivered",
    "narration": "Exact spoken climax"
  }},
  "conclusion": {{
    "purpose": "How the opening question is resolved",
    "narration": "Exact spoken conclusion"
  }},
  "final_narration": "The four sections joined in their exact order",
  "retention_strategy": [
    {{
      "mechanism": "Name of mechanism",
      "application": "Where and how it is used",
      "viewer_effect": "The intended cognitive effect"
    }}
  ],
  "scientific_claims": [
    {{
      "claim": "A factual claim used in the narration",
      "research_support": "Relevant supplied source title or identifier",
      "limitation": "Important qualification, or none identified"
    }}
  ],
  "creative_risks": [
    "Any risk of oversimplification, ambiguity or misleading interpretation"
  ]
}}

Return JSON only.
"""

    result = _call_model(prompt)

    return _validate_script(result)


# ==================================================
# COMMAND-LINE TEST
# ==================================================

if __name__ == "__main__":

    raise SystemExit(
   
