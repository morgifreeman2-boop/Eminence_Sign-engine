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

        raise RuntimeError("The AI returned invalid JSON.")


def _call_model(prompt: str) -> Any:
    stage = get_stage_config("idea_generation")

    if not stage.get("enabled"):
        raise RuntimeError("Idea selection model is disabled.")

    model_config = get_model_config(stage["model"])
    provider = model_config["provider_name"].lower()

    if "groq" not in provider:
        raise RuntimeError(
            "Idea Selection Agent requires the Groq provider."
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
                    "You are the Idea Selection Agent for Eminence Sign. "
                    "Evaluate ideas critically and independently. "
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
        "max_completion_tokens": 3000,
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

    raise RuntimeError("Idea selection failed after retries.")


def _validate_selection(
    result: Any,
    ideas: list[dict],
) -> dict:

    if not isinstance(result, dict):
        raise RuntimeError(
            "Idea Selection Agent returned an invalid object."
        )

    selected_number = result.get("selected_idea_number")

    if (
        not isinstance(selected_number, int)
        or isinstance(selected_number, bool)
        or not 1 <= selected_number <= len(ideas)
    ):
        raise RuntimeError(
            "Selected idea number must be between 1 and 20."
        )

    central_question = str(
        result.get("central_question", "")
    ).strip()

    reason = str(
        result.get("reason", "")
    ).strip()

    search_queries = result.get("search_queries")

    if not central_question:
        raise RuntimeError(
            "Selection is missing its central question."
        )

    if not reason:
        raise RuntimeError(
            "Selection is missing its justification."
        )

    if not isinstance(search_queries, list):
        raise RuntimeError(
            "Research queries must be returned as a list."
        )

    search_queries = [
        str(query).strip()
        for query in search_queries
        if isinstance(query, str) and query.strip()
    ]

    if len(search_queries) < 2:
        raise RuntimeError(
            "At least two useful research queries are required."
        )

    if len(set(query.lower() for query in search_queries)) != len(
        search_queries
    ):
        raise RuntimeError(
            "Research queries contain duplicates."
        )

    return {
        "selected_idea_number": selected_number,
        "central_question": central_question,
        "search_queries": search_queries,
        "reason": reason,
    }


def select_idea(ideas: list[dict]) -> dict:

    if not isinstance(ideas, list) or len(ideas) != 20:
        raise RuntimeError(
            "Idea Selection Agent requires exactly 20 ideas."
        )

    for index, idea in enumerate(ideas, 1):

        if not isinstance(idea, dict):
            raise RuntimeError(
                f"Idea {index} is invalid."
            )

        if not idea.get("statement") or not idea.get("introduction"):
            raise RuntimeError(
                f"Idea {index} is missing required information."
            )

    ideas_json = json.dumps(
        ideas,
        ensure_ascii=False,
        indent=2,
    )

    prompt = f"""
You are the independent Idea Selection Agent for Eminence Sign.

Your task is to select EXACTLY ONE idea from the 20 supplied ideas.

CHANNEL SUBJECTS:
- Classical Mechanics
- Quantum Physics
- Electromagnetism
- General Relativity

CHANNEL PURPOSE:
Develop intellectually rigorous short-form science content that
improves the viewer's mental model of physical reality.

EVALUATION CRITERIA:

1. INTELLECTUAL DEPTH
Does the idea expose a fundamental mechanism, hidden assumption,
unexpected relationship or important conceptual distinction?

2. CONCEPTUAL BREAKTHROUGH
Can the viewer leave with one clear, defensible new way of
understanding the subject?

3. SCIENTIFIC RELIABILITY
Can the idea be investigated using established physics and
reputable scientific literature?

4. EXPLANATORY POTENTIAL
Can the central idea be explained accurately without excessive
simplification or misleading analogies?

5. VISUAL POTENTIAL
Can the physical mechanism or conceptual distinction be represented
clearly through animation and diagrams?

6. ORIGINALITY
Does the idea offer more than an ordinary textbook definition,
generic fact or familiar trivia?

7. SHORT-FORM SUITABILITY
Can the core intellectual development fit a short video without
sacrificing scientific accuracy?

SELECTION RULES:
- Compare all 20 ideas before selecting.
- Select only one.
- Do not select an idea merely because its wording sounds impressive.
- Prefer explanatory power and scientific defensibility over novelty.
- Reject ideas that depend on unsupported claims or speculation.
- Do not write a script or storyboard.
- Do not generate additional video ideas.
- Do not select based on personal preference alone.

RESEARCH PLANNING:
After selecting the strongest idea:
- Formulate one precise central scientific question.
- Produce at least 3 distinct research queries.
- Queries must investigate the underlying mechanism, relevant
  mathematical or physical principles, and scientific evidence.
- Avoid vague searches.
- Do not invent papers, authors, citations or research findings.

THE 20 IDEAS:
{ideas_json}

OUTPUT:
Return one JSON object using this exact structure:

{{
  "selected_idea_number": 1,
  "central_question": "One precise scientific question",
  "search_queries": [
    "Specific research query one",
    "Specific research query two",
    "Specific research query three"
  ],
  "reason": "A concise but rigorous explanation of why this idea is the strongest"
}}

IMPORTANT:
selected_idea_number must correspond exactly to the supplied list,
using numbering from 1 to 20.
Return JSON only.
"""

    result = _call_model(prompt)

    return _validate_selection(result, ideas)
