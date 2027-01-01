#!/usr/bin/env python3
"""
EMINENCE SIGN — ENTERTAINMENT RATING AGENT

Reviews a completed script for originality, distinctiveness, narrative
strength, audience appeal, retention, clarity, scientific integrity and
production potential.

Public API:
    evaluate_script(script, topic_plan=None, research_records=None,
                    previous_video_catalog=None, max_script_revisions=2)

The agent returns one of:
    APPROVE          -> pass the unchanged script to the storyboard agent
    REVISE_SCRIPT    -> send structured feedback to the scriptwriter
    RESTART_IDEAS    -> return to the idea-generation stage

Important:
- Novelty is assessed against the supplied previous-video catalogue and
  research/topic context. It cannot prove that an idea has never appeared
  anywhere on the internet.
- No model can guarantee virality. Scores estimate creative potential.
- The orchestrator (run_pipeline.py) must implement the returned routing.
"""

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.ai_models import get_stage_config, get_model_config, get_api_key


# ============================================================
# RATING POLICY
# ============================================================

AGENT_STAGE = "entertainment_rating"
DEFAULT_MAX_SCRIPT_REVISIONS = 2
MIN_APPROVAL_SCORE = 78
MIN_CATEGORY_SCORE = 65

CATEGORY_WEIGHTS = {
    "novelty": 0.18,
    "uniqueness": 0.16,
    "remarkability": 0.14,
    "hook_strength": 0.10,
    "narrative_coherence": 0.10,
    "retention_design": 0.10,
    "emotional_and_intellectual_payoff": 0.08,
    "clarity_and_accessibility": 0.06,
    "scientific_integrity": 0.05,
    "short_form_fit": 0.03,
}


# ============================================================
# JSON AND VALIDATION HELPERS
# ============================================================

def _extract_json(text: str) -> dict:
    text = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        str(text).strip(),
        flags=re.IGNORECASE,
    )
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise RuntimeError(
                "Entertainment Rating Agent received invalid JSON."
            )
        data = json.loads(text[start:end + 1])

    if not isinstance(data, dict):
        raise RuntimeError("Rating model must return a JSON object.")
    return data


def _require_script(script: dict) -> dict:
    if not isinstance(script, dict):
        raise RuntimeError("Entertainment rating requires a script dictionary.")

    required = (
        "video_title",
        "central_thesis",
        "hook",
        "plot",
        "climax",
        "conclusion",
        "final_narration",
    )
    missing = [key for key in required if not script.get(key)]
    if missing:
        raise RuntimeError(
            "Script is missing required fields: " + ", ".join(missing)
        )

    for section in ("hook", "plot", "climax", "conclusion"):
        if not isinstance(script[section], dict):
            raise RuntimeError(f"Script section '{section}' must be an object.")
        if not str(script[section].get("narration", "")).strip():
            raise RuntimeError(f"Script section '{section}' has no narration.")

    if not isinstance(script["final_narration"], str):
        raise RuntimeError("final_narration must be a string.")

    return script


def _score(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"Rating '{name}' must be a number from 0 to 100.")
    value = int(round(value))
    if not 0 <= value <= 100:
        raise RuntimeError(f"Rating '{name}' is outside 0–100.")
    return value


def _weighted_score(scores: dict) -> int:
    total = sum(
        scores[name] * weight
        for name, weight in CATEGORY_WEIGHTS.items()
    )
    return int(round(total))


# ============================================================
# MODEL CONNECTION
# ============================================================

def _call_openai_compatible(prompt: str, model_config: dict,
                            provider_name: str) -> dict:
    provider = provider_name.lower()
    api_key = get_api_key(provider)
    if not api_key:
        raise RuntimeError(
            f"API key for entertainment-rating provider '{provider}' is missing."
        )

    base_url = model_config.get("base_url")
    model_id = model_config.get("model_id")
    if not base_url or not model_id:
        raise RuntimeError(
            "Entertainment-rating model requires base_url and model_id."
        )

    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the senior Entertainment Rating and Editorial "
                    "Director for Eminence Sign. Be demanding, evidence-aware, "
                    "independent and specific. Never reward empty sensationalism. "
                    "Never claim that virality can be guaranteed. Return JSON only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.25,
        "max_completion_tokens": 7000,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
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
                timeout=int(os.getenv("REQUEST_TIMEOUT", "180")),
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

            content = (
                result.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if not content:
                raise RuntimeError(
                    f"{provider_name} returned an empty rating."
                )
            return _extract_json(content)

        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(
                f"Entertainment-rating API error {exc.code}: {body[:1200]}"
            ) from exc
        except urllib.error.URLError as exc:
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(
                f"Could not connect to rating model: {exc}"
            ) from exc

    raise RuntimeError("Entertainment-rating model failed after retries.")


def _call_gemini(prompt: str, model_config: dict) -> dict:
    api_key = get_api_key("google")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    base_url = model_config.get("base_url", "").rstrip("/")
    model_id = model_config.get("model_id")
    if not base_url or not model_id:
        raise RuntimeError("Gemini rating model needs base_url and model_id.")

    url = (
        f"{base_url}/v1beta/models/{model_id}:generateContent"
        f"?key={api_key}"
    )
    payload = {
        "systemInstruction": {
            "parts": [{
                "text": (
                    "You are the senior Entertainment Rating and Editorial "
                    "Director for Eminence Sign. Be rigorous and specific. "
                    "Do not promise virality. Return valid JSON only."
                )
            }]
        },
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "maxOutputTokens": 7000,
            "responseMimeType": "application/json",
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    for attempt in range(3):
        try:
            with urllib.request.urlopen(
                request,
                timeout=int(os.getenv("REQUEST_TIMEOUT", "180")),
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

            candidates = result.get("candidates", [])
            parts = (
                candidates[0].get("content", {}).get("parts", [])
                if candidates else []
            )
            content = "".join(
                part.get("text", "")
                for part in parts
                if isinstance(part, dict)
            )
            if not content.strip():
                raise RuntimeError("Gemini returned an empty rating.")
            return _extract_json(content)

        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(
                f"Gemini rating API error {exc.code}: {body[:1200]}"
            ) from exc
        except urllib.error.URLError as exc:
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(
                f"Could not connect to Gemini rating model: {exc}"
            ) from exc

    raise RuntimeError("Gemini rating failed after retries.")


def _call_rating_model(prompt: str) -> tuple[dict, str]:
    """
    Uses the model explicitly assigned to entertainment_rating in ai_models.py.
    Configure a strong reasoning model here; do not silently substitute a
    cheaper model because this stage is an editorial quality gate.
    """
    stage = get_stage_config(AGENT_STAGE)
    if not stage or not stage.get("enabled"):
        raise RuntimeError(
            "Entertainment rating is disabled or missing in ai_models.py. "
            "Add an enabled 'entertainment_rating' stage."
        )

    model_name = stage.get("model")
    if not model_name:
        raise RuntimeError(
            "The entertainment_rating stage has no model assignment."
        )

    model_config = get_model_config(model_name)
    provider_name = str(model_config.get("provider_name", "")).lower()
    if not provider_name:
        raise RuntimeError("Rating model has no provider_name.")

    if "google" in provider_name or "gemini" in provider_name:
        return _call_gemini(prompt, model_config), str(model_name)

    # Existing project agents use OpenAI-compatible chat completions for
    # Groq and OpenRouter. This path also supports another compatible provider
    # if its ai_models.py entry supplies a base_url and get_api_key mapping.
    return (
        _call_openai_compatible(prompt, model_config, provider_name),
        str(model_name),
    )


# ============================================================
# REVIEW PROMPT
# ============================================================

def _build_prompt(
    script: dict,
    topic_plan: dict | None,
    research_records: list[dict] | None,
    previous_video_catalog: list[dict] | None,
    revision_number: int,
    max_script_revisions: int,
) -> str:
    return f"""
# ASSIGNMENT

Evaluate this completed Eminence Sign script as a rigorous entertainment,
originality and editorial quality gate. Your job is not to flatter the writer.
Your job is to decide whether this is a genuinely distinctive, compelling,
scientifically responsible short that deserves production.

# CHANNEL IDENTITY

Eminence Sign explores Classical Mechanics, Quantum Physics,
Electromagnetism and General Relativity. Its identity is intellectually
serious, conceptually inventive, visually explainable and scientifically
careful. It should not imitate generic influencer content.

# SCRIPT

{json.dumps(script, ensure_ascii=False, indent=2)}

# TOPIC PLAN

{json.dumps(topic_plan or {{}}, ensure_ascii=False, indent=2)}

# RESEARCH RECORDS

{json.dumps(research_records or [], ensure_ascii=False, indent=2)}

# PREVIOUSLY PUBLISHED / RESERVED VIDEO CATALOGUE

{json.dumps(previous_video_catalog or [], ensure_ascii=False, indent=2)}

# REVISION STATE

Current script revision: {revision_number}
Maximum script revisions allowed: {max_script_revisions}

# EVALUATION REQUIREMENTS

Assess all dimensions independently and score each from 0 to 100.

1. NOVELTY:
   Is the central question, angle, explanatory route or conceptual framing
   fresh relative to the supplied channel catalogue and topic context?
   Distinguish a familiar scientific subject from a genuinely fresh angle.
   Do not call a topic new merely because the wording is different.

2. UNIQUENESS:
   Does the script have a recognisable intellectual identity and distinctive
   reasoning, imagery potential, structure or point of view? Check for
   generic hooks, familiar creator formulas, stock analogies and predictable
   explanations. Explain overlap with supplied prior videos.

3. REMARKABILITY:
   Does it contain a memorable, defensible insight that viewers may want to
   discuss, remember or share? Is the insight surprising for a valid reason
   and clearly explained?

4. HOOK STRENGTH:
   Does the opening quickly establish a meaningful unresolved question,
   contradiction or prediction? Is it specific, honest and connected to
   the eventual payoff?

5. NARRATIVE COHERENCE:
   Does each step cause or motivate the next? Does the plot develop the
   opening tension, does the climax earn the breakthrough, and does the
   conclusion close the opening question?

6. RETENTION DESIGN:
   Evaluate curiosity, progressive revelation, causal momentum, pacing,
   cognitive conflict and payoff. Identify weak or confusing stretches.
   Do not reward artificial cliffhangers or withheld basic explanations.

7. EMOTIONAL AND INTELLECTUAL PAYOFF:
   Does the viewer experience a meaningful change in understanding?
   Is the climax satisfying and does the ending resonate?

8. CLARITY AND ACCESSIBILITY:
   Can the intended general audience follow the reasoning when spoken?
   Identify unexplained jargon, ambiguous references and overloaded
   sentences.

9. SCIENTIFIC INTEGRITY:
   Check claims against supplied research. Flag unsupported claims,
   overstatements, misleading analogies and missing qualifications.
   Do not invent fact-checking evidence.

10. SHORT-FORM FIT:
    Is the narration focused, speakable, visually producible and paced
    for a short-form video? Consider whether the idea can be communicated
    without rushing.

# VIRAL-POTENTIAL ASSESSMENT

Estimate potential, never promise that the video will go viral.
Assess:
- audience curiosity and relevance;
- strength of the share-worthy central insight;
- likelihood of viewers understanding the premise quickly;
- conversational / discussion potential;
- visualisation potential;
- payoff satisfaction;
- replay value;
- risks that could cause early abandonment.

Do not equate sensationalism with shareability. Do not invent audience
analytics or claim to know actual platform performance.

# DECISION RULES

Return one routing decision:

APPROVE:
Only if the weighted score is at least {MIN_APPROVAL_SCORE}, every category
is at least {MIN_CATEGORY_SCORE}, no critical scientific-integrity issue
exists, and no major originality or narrative defect remains.

REVISE_SCRIPT:
Use when the idea is worth retaining but the script can be materially
improved. Provide actionable corrections to the Scriptwriter Agent.
If revision limit has been reached, do not request another revision;
choose RESTART_IDEAS if the underlying concept is fundamentally weak,
otherwise APPROVE only if it meets the approval thresholds.

RESTART_IDEAS:
Use when the underlying idea or angle is derivative, unremarkable,
structurally unsuitable, or cannot be rescued by rewriting the script.
This means the orchestrator must discard the current selected idea and
restart from the Idea Generation Agent.

Do not choose RESTART_IDEAS merely because a few sentences need editing.

# OUTPUT — STRICT JSON

{{
  "decision": "APPROVE | REVISE_SCRIPT | RESTART_IDEAS",
  "overall_score": 0,
  "category_scores": {{
    "novelty": 0,
    "uniqueness": 0,
    "remarkability": 0,
    "hook_strength": 0,
    "narrative_coherence": 0,
    "retention_design": 0,
    "emotional_and_intellectual_payoff": 0,
    "clarity_and_accessibility": 0,
    "scientific_integrity": 0,
    "short_form_fit": 0
  }},
  "viral_potential": {{
    "rating": "LOW | MODERATE | HIGH | EXCEPTIONAL",
    "reasons": ["specific reason"],
    "limitations": ["uncertainty or risk"]
  }},
  "originality_report": {{
    "fresh_elements": ["..."],
    "familiar_or_derivative_elements": ["..."],
    "overlap_with_catalogue": ["..."],
    "verification_limitations": ["..."]
  }},
  "strongest_elements": ["..."],
  "critical_weaknesses": ["..."],
  "retention_analysis": {{
    "likely_drop_off_points": ["..."],
    "missing_curiosity_or_payoff": ["..."],
    "pacing_issues": ["..."]
  }},
  "scientific_risks": ["..."],
  "scriptwriter_feedback": {{
    "priority_corrections": ["specific instruction"],
    "preserve": ["elements that must not be lost"],
    "rewrite_scope": "specific sections or whole script",
    "must_not_do": ["avoid these failure modes"]
  }},
  "restart_reason": "",
  "decision_explanation": ""
}}

Return JSON only. Scores must be integers from 0 to 100.
"""


# ============================================================
# RATING VALIDATION AND ROUTING
# ============================================================

def _validate_rating(
    result: dict,
    revision_number: int,
    max_script_revisions: int,
) -> dict:
    required = (
        "decision",
        "overall_score",
        "category_scores",
        "viral_potential",
        "originality_report",
        "strongest_elements",
        "critical_weaknesses",
        "retention_analysis",
        "scientific_risks",
        "scriptwriter_feedback",
        "decision_explanation",
    )
    missing = [field for field in required if field not in result]
    if missing:
        raise RuntimeError(
            "Rating response missing fields: " + ", ".join(missing)
        )

    decision = str(result["decision"]).upper().strip()
    if decision not in {"APPROVE", "REVISE_SCRIPT", "RESTART_IDEAS"}:
        raise RuntimeError(f"Invalid rating decision: {decision}")

    raw_scores = result["category_scores"]
    if not isinstance(raw_scores, dict):
        raise RuntimeError("category_scores must be an object.")

    scores = {}
    for name in CATEGORY_WEIGHTS:
        if name not in raw_scores:
            raise RuntimeError(f"Missing category score: {name}")
        scores[name] = _score(raw_scores[name], name)

    calculated_overall = _weighted_score(scores)
    supplied_overall = _score(result["overall_score"], "overall_score")

    # Recalculate locally so a model cannot approve itself with an
    # inconsistent aggregate score.
    result["overall_score"] = calculated_overall
    result["category_scores"] = scores

    critical_science_risks = result.get("scientific_risks") or []
    originality = result.get("originality_report") or {}
    major_weaknesses = result.get("critical_weaknesses") or []

    if decision == "APPROVE":
        if calculated_overall < MIN_APPROVAL_SCORE:
            decision = "REVISE_SCRIPT"
        if min(scores.values()) < MIN_CATEGORY_SCORE:
            decision = "REVISE_SCRIPT"
        if critical_science_risks:
            decision = "REVISE_SCRIPT"
        if major_weaknesses:
            # The reviewer may list minor weaknesses; only enforce the
            # threshold through scores and scientific risks.
            pass

    if decision == "REVISE_SCRIPT" and revision_number >= max_script_revisions:
        if (
            calculated_overall < MIN_APPROVAL_SCORE
            or min(scores.values()) < MIN_CATEGORY_SCORE
            or critical_science_risks
        ):
            decision = "RESTART_IDEAS"
        else:
            decision = "APPROVE"

    if decision == "RESTART_IDEAS" and not str(
        result.get("restart_reason", "")
    ).strip():
        result["restart_reason"] = (
            "The current concept did not meet the originality and "
            "editorial threshold after evaluation."
        )

    result["decision"] = decision
    result["weighted_score"] = calculated_overall
    result["model_reported_score"] = supplied_overall
    result["revision_number"] = revision_number
    result["max_script_revisions"] = max_script_revisions
    result["routing"] = {
        "APPROVE": "storyboard_agent",
        "REVISE_SCRIPT": "scriptwriter_agent",
        "RESTART_IDEAS": "idea_generation_agent",
    }[decision]
    return result


# ============================================================
# PUBLIC AGENT INTERFACE
# ============================================================

def evaluate_script(
    script: dict,
    topic_plan: dict | None = None,
    research_records: list[dict] | None = None,
    previous_video_catalog: list[dict] | None = None,
    revision_number: int = 0,
    max_script_revisions: int = DEFAULT_MAX_SCRIPT_REVISIONS,
) -> dict:
    """
    Evaluate a script and return an explicit workflow routing decision.

    previous_video_catalog should contain records for published/reserved
    videos, ideally with title, central_thesis, topic, and narration.
    Without that catalogue, originality can only be assessed against the
    current topic and supplied research context.
    """
    script = _require_script(script)

    if revision_number < 0:
        raise ValueError("revision_number cannot be negative.")
    if max_script_revisions < 0:
        raise ValueError("max_script_revisions cannot be negative.")

    prompt = _build_prompt(
        script=script,
        topic_plan=topic_plan,
        research_records=research_records,
        previous_video_catalog=previous_video_catalog,
        revision_number=revision_number,
        max_script_revisions=max_script_revisions,
    )

    raw_result, model_used = _call_rating_model(prompt)
    rating = _validate_rating(
        raw_result,
        revision_number=revision_number,
        max_script_revisions=max_script_revisions,
    )

    rating["model_used"] = model_used
    rating["script_title"] = script.get("video_title", "")
    rating["script_word_count"] = len(
        re.findall(r"\b[\w’'-]+\b", script["final_narration"])
    )

    # The original script is passed through unchanged only on approval.
    if rating["decision"] == "APPROVE":
        rating["approved_script"] = script
    else:
        rating["approved_script"] = None

    return rating


def get_scriptwriter_revision_instructions(rating: dict) -> dict:
    """
    Extract the structured feedback that the orchestrator should pass
    to the Scriptwriter Agent when decision == REVISE_SCRIPT.
    """
    if rating.get("decision") != "REVISE_SCRIPT":
        raise RuntimeError(
            "Revision instructions are only available for REVISE_SCRIPT."
        )
    return {
        "revision_feedback": rating.get("scriptwriter_feedback", {}),
        "category_scores": rating.get("category_scores", {}),
        "overall_score": rating.get("overall_score"),
        "instruction": (
            "Revise the existing script according to the feedback. "
            "Preserve the approved central concept and all scientifically "
            "valid strengths. Return the complete script in the original "
            "scriptwriter JSON schema."
        ),
    }


def get_workflow_route(rating: dict) -> str:
    """Return the exact next workflow stage for run_pipeline.py."""
    decision = rating.get("decision")
    routes = {
        "APPROVE": "storyboard_agent",
        "REVISE_SCRIPT": "scriptwriter_agent",
        "RESTART_IDEAS": "idea_generation_agent",
    }
    if decision not in routes:
        raise RuntimeError("Rating result contains an invalid decision.")
    return routes[decision]


if __name__ == "__main__":
    raise SystemExit(
        "Import evaluate_script() from run_pipeline.py; "
        "this agent requires a generated script and research records."
    )
