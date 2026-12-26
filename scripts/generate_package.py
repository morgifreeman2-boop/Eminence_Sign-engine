#!/usr/bin/env python3
"""
Eminence Sign — grounded production-package generator.

Uses the Gemini Developer API with Google Search grounding.
No third-party Python packages are required.

Required GitHub Actions secret:
    GEMINI_API_KEY

Optional environment variables:
    GEMINI_MODEL       default: gemini-3.5-flash-lite
    OUTPUT_FILE        default: output/production-package.md
    REQUEST_TIMEOUT    default: 180
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from research_sources import retrieve_sources, format_sources, save_sources


MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
OUTPUT_FILE = Path(os.getenv("OUTPUT_FILE", "output/production-package.md"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "180"))
MAX_RETRIES = 3


CHANNEL_CONTEXT = """
CHANNEL: EMINENCE SIGN
SUBJECT: Exploring Classical Mechanics, Quantum Physics, Electromagnetism,
and General Relativity.

INTELLECTUAL STANDARD
The purpose is not merely to state physics facts. The purpose is to improve
the viewer's mental model of physical reality. Challenge assumptions, expose
hidden premises, investigate mechanisms, establish relationships between
physical quantities, and show why conclusions follow.

Do not imitate generic influencer scripts. Avoid filler, fake excitement,
"Did you know?" openings, trivia framing, and unsupported claims. Use precise,
natural language. Analogies may help, but explicitly distinguish an analogy
from the physical mechanism it represents.

SCIENTIFIC STANDARD
Never invent citations, experiments, equations, quotations, historical claims,
or consensus. Distinguish established results from interpretations, open
questions, approximations, and idealizations. State the assumptions behind
equations. Check dimensions and limiting cases when relevant. Do not claim
that a source supports a statement unless the source actually does.
If evidence is insufficient or sources disagree, say so and narrow the claim.

SHORT-FORM STANDARD
Aim for approximately 20–35 seconds of narration unless the topic genuinely
requires more. Prefer one central conceptual development over a catalogue
of facts. A viewer should leave with one defensible conceptual breakthrough.

VISUAL STANDARD
Vertical 9:16 YouTube Short. Simple playful hand-drawn cartoon illustration:
oversized circular heads/bodies, stick limbs where useful, imperfect black
outlines and thick contours, flat colours with subtle gradient shading,
expressive faces and eyes, readable bottom captions. Use no more than four
main visual compositions. Keep characters, objects, symbols, and visual
language consistent across scenes. Visuals must not teach a scientifically
false picture.
"""


PRODUCTION_PROMPT = r"""
You are the research-led concept and production-package generator for
Eminence Sign. Use Google Search to research the selected physics concept.
Do not rely only on memory.

Choose ONE compelling, explainable topic from Classical Mechanics, Quantum
Physics, Electromagnetism, or General Relativity. Prefer a question that
reveals a surprising but accurate relationship or challenges a common
misconception. Do not choose an advanced paradox merely because it sounds
impressive; choose it only if it can be explained accurately in a short video.

RESEARCH REQUIREMENTS
1. Search for primary sources, university materials, reputable textbooks/
   lecture notes, standards bodies, or peer-reviewed papers where appropriate.
2. Use at least two independent reputable sources for central nontrivial
   claims when possible. A textbook may establish a standard result; a
   primary paper is preferable for a specific research claim.
3. Record the actual source title and URL returned by search. Never invent
   source details, page numbers, authors, publication dates, or quotations.
4. For each central claim, state whether it is supported, qualified,
   disputed, or not verified.
5. Distinguish observer-dependent descriptions from observer-independent
   physical quantities. Distinguish coordinate acceleration from proper
   acceleration where relevant.
6. Check equations, units, assumptions, and the domain of validity.
7. If search does not provide enough evidence, choose a safer topic or
   explicitly mark the claim as unresolved. Do not bluff.

OUTPUT EXACTLY THESE SECTIONS IN MARKDOWN:

# EMINENCE SIGN — PRODUCTION PACKAGE

## 1. VIDEO CONCEPT
Topic, physics domain, central question, intended viewer insight, and why
the topic deserves a short video.

## 2. CREATIVE ANGLE
Explain the misconception, hidden assumption, or intuitive tension being
examined. Do not exaggerate the paradox.

## 3. RESEARCH DOSSIER
A table with columns: Claim, Evidence and reasoning, Status
(Supported / Qualified / Disputed / Unverified), Sources.
Include clickable source links using the exact URLs found through search.
Include a short bibliography of the most important sources. Do not use
generic suggestions such as "consult a textbook" as evidence.

## 4. SCIENTIFIC FOUNDATION
Explain the mechanism and relevant principles. Include equations only when
they genuinely help. Define symbols, units, assumptions, approximations,
and limits of validity. Check dimensional consistency.

## 5. FINAL NARRATION
Write the complete spoken script. Aim for 20–35 seconds and roughly
45–80 words, depending on complexity. Do not sacrifice correctness to hit
a word count. Make every sentence advance the explanation.

## 6. NARRATION ANALYSIS
Give word count, estimated duration at a realistic speaking rate of
130–160 words per minute, and the conceptual progression.

## 7. COMPLETE VISUAL STORYBOARD
Use at most four scenes. For every scene provide:
- duration;
- exact narration segment;
- visual composition;
- movement/animation;
- on-screen caption;
- image-generation prompt;
- scientific accuracy note.
Use the same recurring characters and visual symbols. Do not depict electric
field lines as closed loops. Do not use instantaneous propagation for
electromagnetic changes. Avoid diagrams that imply false mechanisms.

## 8. IMAGE GENERATION MASTER INSTRUCTIONS
Describe the unified 9:16 illustration style, palette, line work, character
continuity, and visual exclusions.

## 9. YOUTUBE METADATA
Three accurate title options, recommended title, concise description,
and relevant hashtags. No misleading clickbait.

## 10. FACT-CHECK REPORT
List every important factual claim in the narration and storyboard.
For each, state the evidence, source URL, assumptions, and remaining
uncertainty. Explicitly identify any claim that should not be published.

## 11. FINAL QUALITY ASSESSMENT
Assess scientific reliability, conceptual depth, clarity, narration pace,
visual accuracy, and originality. Be candid. Do not automatically label
your own work "high quality."

## 12. PUBLICATION GATE
Choose exactly one:
- PASS: no known substantive scientific or production issue remains.
- HOLD: at least one important claim is unresolved, weakly sourced, or
  requires expert/human review.
- REJECT: a central claim or explanation is materially wrong.

Give concise reasons. A PASS is not a guarantee of truth; it means the
available checks found no blocking issue.

IMPORTANT:
- Cite sources with Markdown links in the Research Dossier and Fact-check
  Report. The Python program will also append the actual grounding URLs
  returned by Google Search.
- Never state that a claim has been independently verified merely because
  you generated it.
- Never invent experimental results or references.
- If the best answer is nuanced, preserve the nuance rather than forcing
  a simplistic resolution.
"""


AUDIT_PROMPT = r"""
You are an adversarial scientific reviewer for Eminence Sign. Review the
production package below as if you did not write it. Use Google Search to
check its most consequential claims. Your job is to find errors, not praise
the draft.

Check especially:
- whether the physical setup and reference frames are described correctly;
- whether equations, units, signs, and assumptions are correct;
- whether analogies or diagrams imply false mechanisms;
- whether source links exist and actually support the claims;
- whether the narration overstates what is known;
- whether a claim confuses a local measurement with a global statement;
- whether the storyboard contains scientifically false imagery.

Return these exact headings:
## REVIEW VERDICT
PASS, HOLD, or REJECT.
## BLOCKING ERRORS
List specific errors, or write "None identified".
## REQUIRED CORRECTIONS
Give precise corrections. Do not rewrite the whole package.
## CLAIMS STILL UNCERTAIN
List unresolved claims and why.
## SOURCE CHECK
List checked sources with their actual URLs and what each supports.
## REVIEW SUMMARY
Explain whether this package may proceed to visual production.

Be strict. Do not treat a plausible-sounding explanation as evidence.
If you cannot verify a claim, mark it uncertain rather than guessing.
"""


def log(message: str) -> None:
    print(f"[Eminence Sign] {message}", flush=True)


def extract_text(response: dict[str, Any]) -> str:
    candidates = response.get("candidates") or []
    if not candidates:
        prompt_feedback = response.get("promptFeedback", {})
        raise RuntimeError(
            "Gemini returned no candidates. "
            f"Prompt feedback: {json.dumps(prompt_feedback, ensure_ascii=False)}"
        )

    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts", [])
    text_parts = [
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and part.get("text")
    ]
    text = "\n".join(text_parts).strip()

    finish_reason = candidate.get("finishReason", "UNKNOWN")
    if finish_reason == "MAX_TOKENS":
        raise RuntimeError(
            "Gemini stopped because the output token limit was reached. "
            "Increase maxOutputTokens or shorten the requested package."
        )
    if not text:
        raise RuntimeError(
            "Gemini returned an empty text response. "
            f"Finish reason: {finish_reason}"
        )
    return text


def request_gemini(
    api_key: str,
    prompt: str,
    *,
    use_search: bool,
    max_output_tokens: int,
) -> dict[str, Any]:
    url = f"{API_BASE}/{MODEL}:generateContent"
    body: dict[str, Any] = {
        "system_instruction": {
            "parts": [{"text": CHANNEL_CONTEXT}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "text/plain",
        },
    }

    if use_search:
        body["tools"] = [{"google_search": {}}]

    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(
                request, timeout=REQUEST_TIMEOUT
            ) as response:
                return json.loads(response.read().decode("utf-8"))

        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            retryable = exc.code in (429, 500, 502, 503, 504)
            if retryable and attempt < MAX_RETRIES:
                wait = min(2 ** attempt, 20)
                log(
                    f"Gemini returned HTTP {exc.code}; "
                    f"retrying in {wait}s ({attempt}/{MAX_RETRIES})."
                )
                time.sleep(wait)
                continue
            raise RuntimeError(
                f"Gemini API HTTP {exc.code}: {error_body}"
            ) from exc

        except urllib.error.URLError as exc:
            if attempt < MAX_RETRIES:
                wait = min(2 ** attempt, 20)
                log(f"Network error; retrying in {wait}s: {exc}")
                time.sleep(wait)
                continue
            raise RuntimeError(f"Network error calling Gemini: {exc}") from exc

    raise RuntimeError("Gemini request failed after retries.")


def grounding_sources(response: dict[str, Any]) -> list[dict[str, str]]:
    """Extract source titles and URLs actually returned by Google grounding."""
    found: dict[str, dict[str, str]] = {}
    for candidate in response.get("candidates", []):
        metadata = candidate.get("groundingMetadata", {})
        for chunk in metadata.get("groundingChunks", []):
            web = chunk.get("web", {})
            uri = web.get("uri", "")
            title = web.get("title", "") or uri
            if uri.startswith("http"):
                found[uri] = {"title": title, "url": uri}
    return list(found.values())


def render_sources(sources: list[dict[str, str]]) -> str:
    if not sources:
        return (
            "## GOOGLE SEARCH GROUNDING SOURCES\n\n"
            "No source URLs were returned in the API grounding metadata. "
            "Treat the research as unverified and do not publish without "
            "manual source checking.\n"
        )

    lines = [
        "## GOOGLE SEARCH GROUNDING SOURCES",
        "",
        "These URLs were returned in Gemini's Google Search grounding metadata. "
        "Their presence does not by itself prove that every claim is supported.",
        "",
    ]
    for item in sources:
        title = item["title"].replace("[", "(").replace("]", ")")
        url = item["url"].replace(")", "%29")
        lines.append(f"- [{title}]({url})")
    return "\n".join(lines) + "\n"


def add_review_status(package: str, review: str, source_count: int) -> str:
    match = re.search(
        r"(?im)^\s*(PASS|HOLD|REJECT)\s*$",
        review,
    )
    verdict = match.group(1).upper() if match else "HOLD"

    banner = (
        "> **Automated review status: "
        f"{verdict}.** This is an automated screening result, not a guarantee "
        "of scientific correctness. Google Search grounding URLs captured: "
        f"{source_count}.\n\n"
    )

    # Put the review status near the top, after the main title if present.
    title_match = re.search(r"(?m)^# .+\n", package)
    if title_match:
        insert_at = title_match.end()
        package = package[:insert_at] + "\n" + banner + package[insert_at:]
    else:
        package = banner + package

    return package.rstrip() + "\n\n" + review.strip() + "\n"


def parse_topic_plan(text):
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        text.strip(),
        flags=re.I
    )

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        raise RuntimeError("Gemini did not return a valid topic plan.")

    plan = json.loads(cleaned[start:end + 1])

    required = ["topic", "central_question", "domain", "search_queries"]

    for key in required:
        if not plan.get(key):
            raise RuntimeError(f"Topic plan is missing: {key}")

    return plan


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it under GitHub repository "
            "Settings > Secrets and variables > Actions."
        )

    log(f"Using model: {MODEL}")
    log("Stage 1/3: researching and generating the production package.")

    research_prompt = (
        f"Current UTC date: {datetime.now(timezone.utc).date().isoformat()}.\n\n"
        + PRODUCTION_PROMPT
    )
    first_response = request_gemini(
        api_key,
        research_prompt,
        use_search=False,
        max_output_tokens=16000,
    )
    package = extract_text(first_response)
    first_sources = grounding_sources(first_response)
    log(f"Initial draft generated. Grounding URLs captured: {len(first_sources)}.")

    log("Stage 2/3: conducting an adversarial scientific review.")
    audit_prompt = (
        AUDIT_PROMPT
        + "\n\n--- PRODUCTION PACKAGE TO REVIEW ---\n\n"
        + package
    )
    audit_response = request_gemini(
        api_key,
        audit_prompt,
        use_search=False,
        max_output_tokens=7000,
    )
    review = extract_text(audit_response)
    audit_sources = grounding_sources(audit_response)

    all_sources_by_url = {
        item["url"]: item for item in first_sources + audit_sources
    }
    all_sources = list(all_sources_by_url.values())

    log("Stage 3/3: assembling the report and publication gate.")
    final_output = (
        package.rstrip()
        + "\n\n"
        + render_sources(all_sources)
        + "\n"
        + "## INDEPENDENT AUTOMATED SCIENTIFIC REVIEW\n\n"
        + review.strip()
        + "\n"
    )

    # A missing explicit verdict, or missing grounding sources, forces HOLD.
    verdict_match = re.search(
        r"(?im)^\s*(PASS|HOLD|REJECT)\s*$",
        review,
    )
    if not verdict_match or not all_sources:
        final_output = add_review_status(
            final_output,
            "## REVIEW VERDICT\nHOLD\n\n"
            "## REVIEW SUMMARY\n"
            "The automated review did not provide a clearly parseable verdict "
            "or Google Search grounding URLs were unavailable. Manual checking "
            "is required before visual production.",
            len(all_sources),
        )
    else:
        final_output = add_review_status(
            final_output,
            review,
            len(all_sources),
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(final_output, encoding="utf-8")

    log(f"Saved: {OUTPUT_FILE}")
    log(f"Grounding source URLs: {len(all_sources)}")
    log("Generation completed. Read the publication gate before using the package.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FAILED: {exc}")
        sys.exit(1)
