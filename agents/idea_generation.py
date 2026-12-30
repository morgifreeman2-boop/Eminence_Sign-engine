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

from config.ai_models import get_stage_config, get_model_config, get_api_key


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

        start = text.find("[")
        end = text.rfind("]")

        if start != -1 and end > start:
            return json.loads(text[start:end + 1])

        raise RuntimeError("The AI returned invalid JSON.")


def _call_model(prompt: str) -> Any:
    stage = get_stage_config("idea_generation")

    if not stage.get("enabled"):
        raise RuntimeError("Idea generation is disabled in ai_models.py.")

    model_config = get_model_config(stage["model"])
    provider = model_config["provider_name"].lower()

    if "groq" not in provider:
        raise RuntimeError(
            "Idea Generation Agent requires the Groq provider."
        )

    api_key = get_api_key("groq")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing.")

    url = model_config["base_url"].rstrip("/") + "/chat/completions"

    payload = {
        "model": model_config["model_id"],
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the Idea Generation Agent for Eminence Sign. "
                    "Follow the user's intellectual and scientific standards. "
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
        "max_completion_tokens": 6000,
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
                timeout=int(os.getenv("REQUEST_TIMEOUT", "120")),
            ) as response:
                result = json.loads(response.read().decode("utf-8"))

            content = (
                result.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

            if not content:
                raise RuntimeError("Groq returned an empty response.")

            return _extract_json(content)

        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")

            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue

            raise RuntimeError(
                f"Groq API error {exc.code}: {error_body[:1000]}"
            ) from exc

        except urllib.error.URLError as exc:
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue

            raise RuntimeError(
                f"Could not connect to Groq: {exc}"
            ) from exc

    raise RuntimeError("Idea generation failed after retries.")


def _validate_ideas(data: Any) -> list[dict]:
    if isinstance(data, dict):
        ideas = data.get("ideas")
    else:
        ideas = data

    if not isinstance(ideas, list) or len(ideas) != 20:
        raise RuntimeError(
            "Idea Generation Agent must return exactly 20 ideas."
        )

    validated = []
    seen = set()

    for index, idea in enumerate(ideas, 1):

        if not isinstance(idea, dict):
            raise RuntimeError(
                f"Idea {index} is not a valid object."
            )

        statement = str(idea.get("statement", "")).strip()
        introduction = str(idea.get("introduction", "")).strip()
        domain = str(idea.get("domain", "Physics")).strip()

        if not statement or not introduction:
            raise RuntimeError(
                f"Idea {index} is missing required fields."
            )

        normalized = re.sub(
            r"\W+",
            " ",
            statement.lower(),
        ).strip()

        if normalized in seen:
            raise RuntimeError(
                f"Idea {index} duplicates another idea."
            )

        seen.add(normalized)

        validated.append({
            "idea_number": index,
            "statement": statement,
            "introduction": introduction,
            "domain": domain,
        })

    return validated


def generate_ideas() -> list[dict]:

    prompt = """
Generate EXACTLY 20 distinct YouTube Shorts ideas for Eminence Sign.

CHANNEL SUBJECTS:
1. Classical Mechanics
2. Quantum Physics
3. Electromagnetism
4. General Relativity

CHANNEL PURPOSE:
Explore physical reality through rigorous reasoning, conceptual
reframing, mechanisms, mathematical relationships and scientific ideas.

INTELLECTUAL STANDARD:
- Find ideas that reveal something fundamental about reality.
- Challenge common assumptions where scientifically justified.
- Prefer questions that expose hidden premises or overlooked mechanisms.
- Seek one central conceptual breakthrough per idea.
- Prioritise depth over superficial novelty.
- Ideas must be explainable accurately in a short video.
- Avoid generic trivia, ordinary definitions and shallow fun facts.
- Avoid generic influencer hooks and phrases such as "Did you know?"
- Do not invent scientific discoveries or claim that speculation is fact.

DIVERSITY:
- Cover all four channel subjects.
- Avoid generating multiple versions of the same underlying idea.
- Include both foundational and intellectually challenging concepts.
- Prefer ideas with strong potential for clear visual explanations.

OUTPUT:
Return one JSON object with this exact structure:

{
  "ideas": [
    {
      "statement": "Concise statement of the idea",
      "introduction": "Brief explanation of the intellectual question or conceptual problem",
      "domain": "Classical Mechanics"
    }
  ]
}

RULES:
- Exactly 20 ideas.
- Every idea must have statement, introduction and domain.
- Each statement must describe one specific idea.
- Each introduction must explain why the idea is intellectually interesting.
- Do not include scripts, storyboards or research citations.
- Do not include additional commentary.
"""

    result = _call_model(prompt)

    return _validate_ideas(result)
