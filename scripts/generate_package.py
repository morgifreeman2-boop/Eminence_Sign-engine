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


from agents.idea_generation import generate_ideas
from agents.idea_selection import select_idea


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
Create an approximately 90-second YouTube Short.
The complete narration should target 205–220 words, designed for a
natural speaking pace of approximately 140–150 words per minute.
The video must contain 16–20 individual scenes, each designed as a
short animated clip.
Prioritise one central conceptual development over a catalogue of facts.
The explanation should progress logically from the initial question or
problem, through the underlying mechanism, to a defensible conceptual
breakthrough.
Every scene must contribute to the explanation. Do not use filler scenes,
repetitive visuals or disconnected illustrations.
Scientific correctness, conceptual depth and clarity take priority over
arbitrary timing or word counts.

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
Write the complete spoken script.
Target 205–220 words, designed to take approximately 90 seconds to read
at a natural speaking pace of 140–150 words per minute.
Do not sacrifice scientific correctness to hit a word count.
Build one coherent explanation around a central conceptual development.
Every sentence must advance the reasoning.
Use precise scientific terminology, explain unfamiliar concepts naturally,
and distinguish physical mechanisms from analogies.
Avoid generic influencer language, filler, unnecessary repetition,
sensationalism and disconnected facts.

## 6. NARRATION ANALYSIS
Provide:
- Exact word count.
- Estimated duration at 130, 140, 150 and 160 words per minute.
- The central question being answered.
- The conceptual progression, step by step.
- The underlying physical mechanism.
- The final conceptual breakthrough.
The target spoken duration is approximately 90 seconds.

## 7. COMPLETE VISUAL STORYBOARD
Create 16–20 scenes for the entire narration.
Every scene must contain:
- Scene number.
- Duration in seconds.
- Exact narration segment.
- Visual composition and perspective.
- Character and object descriptions.
- Movement and animation instructions.
- On-screen caption.
- Complete image-generation prompt.
- Complete image-to-video animation prompt.
- Scientific accuracy note.
SCENE DESIGN:
- Each scene should generally last 4–6 seconds.
- The sum of all scene durations should be approximately 90 seconds.
- The narration must be divided across the scenes in its original order.
- Every spoken sentence must have corresponding visual coverage.
- Use visual changes to explain the development of the concept.
- Avoid scenes that simply repeat the same visual idea.
CONTINUITY:
- Keep recurring characters visually identical.
- Maintain consistent proportions, colours, clothing and visual symbols.
- Ensure that objects retain their identity between scenes.
- Design transitions so the video feels like one continuous explanation.
ANIMATION:
Each scene image is the starting frame of a moving clip.
The image-to-video prompt must specify:
- What the characters and objects do.
- The direction, speed and nature of movement.
- Changes in the environment.
- Camera movement, if appropriate.
- How the scene ends and connects to the next scene.
Do not merely instruct the animation model to "make the image move".
Describe the actual motion and intended visual development.
SCIENTIFIC ACCURACY:
- Depict physical mechanisms rather than misleading visual shortcuts.
- Do not depict electric field lines as closed loops.
- Do not imply instantaneous propagation of electromagnetic changes.
- Avoid diagrams that suggest false physical mechanisms.
- Distinguish illustrative representations from literal physical structures.
- Ensure that every scientific diagram agrees with the narration.

## 8. IMAGE GENERATION MASTER INSTRUCTIONS
Use the established Eminence Sign hand-drawn cartoon style.
FORMAT:
- Vertical 9:16.
- Playful, simple hand-drawn cartoon.
- Oversized circular heads.
- Stick limbs where appropriate.
- Imperfect black outlines and thick contours.
- Flat colours with subtle gradient shading.
- Expressive faces and eyes.
- Bottom-positioned captions.
- Clean, understandable compositions.
VISUAL IDENTITY:
- Maintain recurring characters across all scenes.
- Keep character appearance, proportions and clothing consistent.
- Reuse established scientific symbols where appropriate.
- Maintain a coherent visual world throughout the video.
IMAGE GENERATION:
Generate one distinct starting image for every storyboard scene.
Each image-generation prompt must describe the complete composition,
including characters, objects, background, perspective, lighting and
important visual details.
ANIMATION READINESS:
Every image must be suitable for conversion into a moving clip.
Avoid compositions that make the intended movement difficult.
Preserve clear separation between foreground subjects and background
elements wherever useful.
The image-generation prompts and image-to-video prompts must correspond
to the same scene and must not contradict one another.
Scientific accuracy takes priority over visual decoration.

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


def main():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    log(f"Using Gemini model: {MODEL}")

        # STAGE 1: IDEA GENERATION
    log("Stage 1/5: generating 20 ideas.")

    ideas = generate_ideas()

    if not isinstance(ideas, list) or len(ideas) != 20:
        raise RuntimeError(
            "Idea Generation Agent must return exactly 20 ideas."
        )

    for index, idea in enumerate(ideas, 1):

        if not isinstance(idea, dict):
            raise RuntimeError(
                f"Idea {index} is not a valid object."
            )

        if not idea.get("statement") or not idea.get("introduction"):
            raise RuntimeError(
                f"Idea {index} is missing its statement or introduction."
            )

    log("Idea Generation Agent returned exactly 20 valid ideas.")

    # STAGE 2: IDEA SELECTION
    log("Stage 2/5: selecting the strongest idea.")

    selection = select_idea(ideas)

    if not isinstance(selection, dict):
        raise RuntimeError(
            "Idea Selection Agent returned an invalid result."
        )

    selected_number = selection.get("selected_idea_number")

    if (
        not isinstance(selected_number, int)
        or isinstance(selected_number, bool)
        or not 1 <= selected_number <= 20
    ):
        raise RuntimeError(
            "Idea Selection Agent must select one of the 20 ideas "
            "using selected_idea_number from 1 to 20."
        )

    selected_idea = ideas[selected_number - 1]

    required_selection_fields = [
        "central_question",
        "search_queries",
        "reason",
    ]

    for field in required_selection_fields:
        if not selection.get(field):
            raise RuntimeError(
                f"Idea Selection Agent is missing: {field}"
            )

    if not isinstance(selection["search_queries"], list):
        raise RuntimeError(
            "The selected idea must include a list of research queries."
        )

    if len(selection["search_queries"]) < 2:
        raise RuntimeError(
            "At least two research queries are required."
        )

    plan = {
        "topic": selected_idea["statement"],
        "idea_statement": selected_idea["statement"],
        "idea_introduction": selected_idea["introduction"],
        "central_question": selection["central_question"],
        "domain": selected_idea.get("domain", "Physics"),
        "search_queries": selection["search_queries"],
        "reason": selection["reason"],
        "selected_idea_number": selected_number,
    }

    # Save all 20 ideas for traceability.
    ideas_file = OUTPUT_FILE.parent / "generated-ideas.json"

    ideas_file.parent.mkdir(parents=True, exist_ok=True)

    ideas_file.write_text(
        json.dumps(ideas, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Save the selected idea and its research plan.
    selected_file = OUTPUT_FILE.parent / "selected-idea.json"

    selected_file.write_text(
        json.dumps(plan, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    log(f"Selected idea {selected_number}/20.")
    log(f"Selected topic: {plan['topic']}")

    # STAGE 2: INDEPENDENT SOURCE RETRIEVAL
    log("Stage 2/4: retrieving scientific literature.")

    records = retrieve_sources(plan["search_queries"])

    research_text = format_sources(records)
    save_sources(records)

    abstract_count = sum(
        1 for record in records
        if record.get("abstract")
    )

    log(f"Retrieved {len(records)} records.")
    log(f"Records containing abstracts: {abstract_count}.")

    # STAGE 3: PRODUCTION PACKAGE
    log("Stage 3/4: developing the scientific explanation.")

    production_prompt = f"""
You are the scientific explainer and production writer for Eminence Sign.

CHANNEL SUBJECT:
Classical Mechanics, Quantum Physics, Electromagnetism and General Relativity.

INTELLECTUAL STANDARD:
Challenge assumptions. Investigate mechanisms. Explain relationships
between physical quantities. Show why conclusions follow.
Avoid generic influencer language and superficial explanations.

SCIENTIFIC STANDARD:
Do not invent sources or scientific claims.
Distinguish established results, approximations, interpretations and
unresolved questions.
Do not claim to have read a full paper when only its abstract is available.
Do not attribute a claim to a source unless its supplied content supports it.

TOPIC PLAN:
{json.dumps(plan, indent=2)}

RETRIEVED SCIENTIFIC RECORDS:
{research_text}

Produce these sections:

# EMINENCE SIGN — PRODUCTION PACKAGE

## 1. VIDEO CONCEPT
## 2. CREATIVE ANGLE
## 3. RESEARCH DOSSIER
Include claims, supporting evidence, source IDs and evidence limitations.

## 4. SCIENTIFIC FOUNDATION
Explain the physical mechanism, relevant equations, units, assumptions
and limits of validity.

## 5. FINAL NARRATION

Write the complete spoken script for an approximately 90-second YouTube Short.

Target 205–220 words, assuming a natural speaking pace of approximately
140–150 words per minute.

Prioritise conceptual depth, scientific precision and logical progression.
Every sentence must advance the explanation. Avoid filler, generic hooks,
unnecessary repetition and lists of disconnected facts.

Build the explanation around one central conceptual development.
Explain the underlying mechanism rather than merely describing what happens.
Use scientific terminology accurately and explain unfamiliar terms naturally.

Do not sacrifice scientific correctness to meet the word target.
If the topic genuinely requires a slightly different length, explain why.


## 6. NARRATION ANALYSIS

Provide:
- Exact word count of the final narration.
- Estimated speaking duration at 130, 140, 150 and 160 words per minute.
- The central conceptual question.
- The logical progression of the explanation.
- The specific conceptual breakthrough the viewer should leave with.

The target duration is approximately 90 seconds.


## 7. COMPLETE VISUAL STORYBOARD

Create 16–20 numbered scenes covering the ENTIRE narration.

Do not combine several major visual developments into one scene merely
to reduce the scene count. Every scene must correspond to its exact
narration segment.

For EVERY scene include:

1. Scene number and duration in seconds.
2. Exact narration segment covered by that scene.
3. Visual composition: subjects, objects, environment, perspective and layout.
4. Animation/movement: describe what moves, how it moves, and how the
   scene develops over time.
5. On-screen caption: short, meaningful text.
6. Image-generation prompt: a complete prompt for generating the scene's
   starting image.
7. Image-to-video animation prompt: specific instructions for animating
   that starting image into a moving clip.
8. Scientific accuracy note: explain what the visual represents and
   identify anything that must not be misrepresented.

TIMING AND CONTINUITY:
- All scene durations must add up to approximately 90 seconds.
- Cover every sentence of the narration without omissions.
- Use 16–20 scenes, preferably around 4–6 seconds each.
- Maintain the same recurring characters, proportions, visual symbols
  and visual language throughout.
- Design each scene to transition naturally into the next.
- Do not create unrelated illustrations that merely decorate the narration.
- Visualise the actual physical mechanisms being explained wherever possible.


## 8. IMAGE GENERATION MASTER INSTRUCTIONS

Use the established Eminence Sign visual identity:

- Vertical 9:16 composition.
- Simple, playful, hand-drawn cartoon illustration.
- Oversized circular heads.
- Stick-like limbs where appropriate.
- Imperfect black outlines with thick, expressive contours.
- Flat colours with subtle gradient shading.
- Expressive faces and eyes.
- Clear visual hierarchy and uncluttered compositions.
- Bottom-positioned captions with readable typography.
- Consistent recurring characters, objects and scientific symbols.
- Scientifically meaningful diagrams integrated naturally into the
  cartoon world.

Each scene must have its own complete image-generation prompt.
The prompts must preserve character identity, visual continuity,
composition and the intended scientific meaning.

The generated image represents the STARTING FRAME of an animated clip.
Compose it so that the subjects, objects and background can be animated
without changing their identity or introducing inconsistent details.

Avoid visual inaccuracies, misleading diagrams, impossible physical
interactions and decorative elements that obscure the explanation.

## 9. YOUTUBE METADATA
Three accurate titles, recommended title, description and hashtags.

## 10. CLAIM REGISTER
List every important factual claim, supporting sources, confidence
and unresolved questions.

## 11. LIMITATIONS
Explain what the retrieved records do not establish.

## 12. PRELIMINARY REVIEW STATUS
This section is NOT a publication approval.
State explicitly:
**NOT APPROVED — HOLD.**
Do not assign PASS or REJECT as the final publication decision.
The Python pipeline will determine the enforced publication gate
after checking the independent scientific review.
Even if the generated package appears scientifically sound,
publication must remain on HOLD until full-text source inspection,
claim-by-claim evidence validation, and human verification
have been completed.
"""

    package_response = request_gemini(
        api_key,
        production_prompt,
        use_search=False,
        max_output_tokens=14000
    )

    package = extract_text(package_response)

    # STAGE 4: ADVERSARIAL SCIENTIFIC REVIEW
    log("Stage 4/4: challenging the scientific explanation.")

    review_prompt = f"""
You are an independent adversarial scientific reviewer.

Your job is to find errors, not praise the production package.

TOPIC:
{json.dumps(plan, indent=2)}

RETRIEVED SOURCES:
{research_text}

PRODUCTION PACKAGE:
{package}

Check:
1. Physical mechanisms and reference frames.
2. Equations, units and assumptions.
3. Whether conclusions actually follow from the evidence.
4. Whether sources support the claims attributed to them.
5. Whether the narration exaggerates established knowledge.
6. Whether visual diagrams imply false mechanisms.
7. Whether abstracts are being treated as full-paper verification.

Return exactly these headings:

## REVIEW VERDICT
HOLD or REJECT. PASS is not permitted in this initial version.

## BLOCKING SCIENTIFIC ERRORS

## UNSUPPORTED OR OVERSTATED CLAIMS

## SOURCE-TO-CLAIM AUDIT

## REQUIRED CORRECTIONS

## WHAT HAS NOT BEEN VERIFIED

## REVIEW SUMMARY

Be strict. Do not invent references or claim to have inspected full texts.
"""

    review_response = request_gemini(
        api_key,
        review_prompt,
        use_search=False,
        max_output_tokens=7000
    )

    review = extract_text(review_response)

    # ASSEMBLE OUTPUT
    source_section = [
        "## RETRIEVED SCHOLARLY SOURCES",
        "",
        f"Total records: {len(records)}",
        f"Records with abstracts: {abstract_count}",
        "",
        "These records are discovery results, not proof of full-text inspection.",
        ""
    ]

    for index, record in enumerate(records, 1):
        source_section.append(
            f"### Source S{index}\n"
            f"- Provider: {record.get('provider')}\n"
            f"- Title: {record.get('title')}\n"
            f"- Year: {record.get('year')}\n"
            f"- DOI: {record.get('doi')}\n"
            f"- Evidence: {record.get('evidence_level')}\n"
            f"- Screening flags: {', '.join(record.get('screening_flags', [])) or 'None detected'}\n"
            f"- Screening note: {record.get('screening_note', 'Human assessment required.')}\n"
            f"- URL: {record.get('url')}\n"
            f"- Abstract: {record.get('abstract') or 'Unavailable'}\n"
        )

    final_output = (
        package
        + "\n\n"
        + "\n".join(source_section)
        + "\n\n## INDEPENDENT SCIENTIFIC REVIEW\n\n"
        + review
        + "\n\n## ENFORCED PUBLICATION GATE\n\n"
        + "**HOLD**\n\n"
        + "Automated source discovery and review have been completed, "
        + "but full-text inspection and claim-by-claim evidence validation "
        + "are not yet implemented. Human verification is required.\n"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(final_output, encoding="utf-8")

    log(f"Saved production package: {OUTPUT_FILE}")
    log(f"Retrieved sources: {len(records)}")
    log("Publication gate: HOLD")
    log("Research-backed generation completed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FAILED: {exc}")
        sys.exit(1)
