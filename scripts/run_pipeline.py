#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import traceback

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.idea_generation import generate_ideas
from agents.idea_selection import select_idea
from agents.scriptwriter import write_script
from agents.storyboard import create_storyboard

from agents.entertainment_rating import (
    evaluate_script,
    get_scriptwriter_revision_instructions,
    get_workflow_route,
)

from research_sources import (
    retrieve_sources,
    format_sources,
    save_sources,
)

# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"

PACKAGE_FILE = Path(
    os.getenv("OUTPUT_FILE", str(OUTPUT_DIR / "production-package.md"))
)

if not PACKAGE_FILE.is_absolute():
    PACKAGE_FILE = ROOT / PACKAGE_FILE

SOURCES_FILE = OUTPUT_DIR / "research-sources.json"
REPORT_FILE = OUTPUT_DIR / "pipeline-report.json"

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "180"))
MAX_RETRIES = 3

PIPELINE_NAME = "Eminence Sign Production Pipeline"
PIPELINE_VERSION = "2.0"

STAGES = [
    "idea_generation",
    "idea_selection",
    "scientific_research",
    "scriptwriting",
    "entertainment_rating",
    "storyboard_creation",
]


CHANNEL_CONTEXT = """
CHANNEL: EMINENCE SIGN

SUBJECT:
Classical Mechanics, Quantum Physics, Electromagnetism,
and General Relativity.

INTELLECTUAL STANDARD:
Improve the viewer's mental model of physical reality.
Challenge assumptions, expose hidden premises, investigate
mechanisms, establish relationships between physical quantities,
and show why conclusions follow.

Avoid generic influencer scripts, filler, fake excitement,
"Did you know?" openings, trivia framing, and unsupported claims.

SCIENTIFIC STANDARD:
Never invent citations, experiments, equations, quotations,
historical claims, or consensus.

Distinguish established results from interpretations, open
questions, approximations, and idealizations.

State assumptions behind equations. Check dimensions and
limiting cases when relevant.

VISUAL STANDARD:
Vertical 9:16. Playful hand-drawn cartoon illustration.
Oversized circular heads, stick limbs where useful,
imperfect black outlines, thick contours, flat colours,
subtle gradient shading, expressive faces and readable captions.

Keep characters, objects, symbols and visual language consistent.
Scientific correctness takes priority over decoration.
"""


# ==================================================
# LOGGING AND TIME
# ==================================================

def log(message: str) -> None:
    timestamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{timestamp} UTC] {message}", flush=True)


def current_time() -> str:
    return datetime.now(timezone.utc).isoformat()


# ==================================================
# PIPELINE REPORT
# ==================================================

def save_report(report: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ==================================================
# OUTPUT VERIFICATION
# ==================================================

def verify_file(path: Path, description: str) -> dict:
    if not path.exists():
        raise RuntimeError(
            f"{description} was not created: {path}"
        )

    if path.stat().st_size == 0:
        raise RuntimeError(
            f"{description} exists but is empty: {path}"
        )

    log(f"Verified: {description}")

    return {
        "file": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "status": "verified",
    }


def verify_research_json() -> dict:
    if not SOURCES_FILE.exists():
        raise RuntimeError(
            "The research sources file was not created."
        )

    with SOURCES_FILE.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise RuntimeError(
            "Research sources file contains no valid records."
        )

    return verify_file(
        SOURCES_FILE,
        "Research sources",
    )


# ==================================================
# GEMINI CONNECTION
# ==================================================

def extract_text(response: dict[str, Any]) -> str:

    candidates = response.get("candidates") or []

    if not candidates:
        feedback = response.get("promptFeedback", {})

        raise RuntimeError(
            "Gemini returned no candidates. "
            f"Prompt feedback: {json.dumps(feedback)}"
        )

    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts", [])

    text = "\n".join(
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and part.get("text")
    ).strip()

    finish_reason = candidate.get("finishReason", "UNKNOWN")

    if finish_reason == "MAX_TOKENS":
        raise RuntimeError(
            "Gemini stopped because the output token limit was reached."
        )

    if not text:
        raise RuntimeError(
            f"Gemini returned empty text. Finish reason: {finish_reason}"
        )

    return text


def request_gemini(
    api_key: str,
    prompt: str,
    *,
    max_output_tokens: int,
) -> dict[str, Any]:

    url = f"{API_BASE}/{MODEL}:generateContent"

    body = {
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

    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            with urllib.request.urlopen(
                request,
                timeout=REQUEST_TIMEOUT,
            ) as response:
                return json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as exc:

            error_body = exc.read().decode(
                "utf-8",
                errors="replace",
            )

            retryable = exc.code in (429, 500, 502, 503, 504)

            if retryable and attempt < MAX_RETRIES:
                wait = min(2 ** attempt, 20)

                log(
                    f"Gemini HTTP {exc.code}; "
                    f"retrying in {wait}s."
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

            raise RuntimeError(
                f"Network error calling Gemini: {exc}"
            ) from exc

    raise RuntimeError("Gemini request failed after retries.")


# ==================================================
# REVIEW EXTRACTION
# ==================================================

def inspect_independent_review() -> dict:

    package_text = PACKAGE_FILE.read_text(
        encoding="utf-8"
    )

    review_match = re.search(
        r"(?ims)^##\s+INDEPENDENT SCIENTIFIC REVIEW\s*$"
        r"(.*?)"
        r"(?=^##\s+ENFORCED PUBLICATION GATE\s*$|\Z)",
        package_text,
    )

    if not review_match:
        return {
            "status": "MISSING",
            "verdict": "HOLD",
            "reason": "Independent review section was not found.",
        }

    review_text = review_match.group(1)

    verdict_match = re.search(
        r"(?im)^##\s+REVIEW VERDICT\s*\n+\s*(PASS|HOLD|REJECT)\b",
        review_text,
    )

    if not verdict_match:
        return {
            "status": "UNREADABLE",
            "verdict": "HOLD",
            "reason": "A clear review verdict could not be extracted.",
        }

    return {
        "status": "READABLE",
        "verdict": verdict_match.group(1).upper(),
        "reason": "Independent review verdict successfully extracted.",
    }


# ==================================================
# STAGE MANAGEMENT
# ==================================================

def start_stage(report: dict, stage: str) -> None:

    report["stages"][stage]["status"] = "RUNNING"
    report["stages"][stage]["started_at"] = current_time()

    log(f"Starting stage: {stage}")


def finish_stage(
    report: dict,
    stage: str,
    status: str = "COMPLETED",
) -> None:

    report["stages"][stage]["status"] = status
    report["stages"][stage]["finished_at"] = current_time()

    log(f"Finished stage: {stage} — {status}")


# ==================================================
# MAIN PIPELINE
# ==================================================

def main():

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log(f"Using Gemini model: {MODEL}")

    report = {
        "pipeline": PIPELINE_NAME,
        "version": PIPELINE_VERSION,
        "started_at": current_time(),
        "finished_at": None,
        "overall_status": "RUNNING",
        "publication_gate": "HOLD",
        "stages": {},
        "outputs": {},
        "errors": [],
    }

    for stage in STAGES:
        report["stages"][stage] = {
            "status": "PENDING",
            "started_at": None,
            "finished_at": None,
        }

    try:

        # ==========================================
        # STAGE 1: IDEA GENERATION
        # ==========================================

        start_stage(report, "idea_generation")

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
                    f"Idea {index} is missing required fields."
                )

        ideas_file = OUTPUT_DIR / "generated-ideas.json"

        ideas_file.write_text(
            json.dumps(ideas, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        report["outputs"]["generated_ideas"] = verify_file(
            ideas_file,
            "Generated ideas",
        )

        finish_stage(report, "idea_generation")

        # ==========================================
        # STAGE 2: IDEA SELECTION
        # ==========================================

        start_stage(report, "idea_selection")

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
                "Selected idea number must be between 1 and 20."
            )

        for field in [
            "central_question",
            "search_queries",
            "reason",
        ]:
            if not selection.get(field):
                raise RuntimeError(
                    f"Idea Selection Agent is missing: {field}"
                )

        if (
            not isinstance(selection["search_queries"], list)
            or len(selection["search_queries"]) < 2
        ):
            raise RuntimeError(
                "At least two research queries are required."
            )

        selected_idea = ideas[selected_number - 1]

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

        selected_file = OUTPUT_DIR / "selected-idea.json"

        selected_file.write_text(
            json.dumps(plan, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        report["outputs"]["selected_idea"] = verify_file(
            selected_file,
            "Selected idea",
        )

        log(f"Selected idea {selected_number}/20.")
        log(f"Selected topic: {plan['topic']}")

        finish_stage(report, "idea_selection")

        # ==========================================
        # STAGE 3: SCIENTIFIC RESEARCH
        # ==========================================

        start_stage(report, "scientific_research")

        records = retrieve_sources(plan["search_queries"])

        if not isinstance(records, list) or not records:
            raise RuntimeError(
                "Scientific research returned no valid records."
            )

        save_sources(records)

        research_text = format_sources(records)

        abstract_count = sum(
            1 for record in records
            if record.get("abstract")
        )

        report["outputs"]["research_sources"] = verify_research_json()

        log(f"Retrieved {len(records)} scientific records.")
        log(f"Records containing abstracts: {abstract_count}.")

        finish_stage(report, "scientific_research")

        # ==========================================
        # STAGE 4: PRODUCTION PACKAGE
        # ==========================================

        start_stage(report, "production_package_generation")

        production_prompt = f"""
You are the scientific explainer and production writer
for Eminence Sign.

TOPIC PLAN:
{json.dumps(plan, indent=2, ensure_ascii=False)}

RETRIEVED SCIENTIFIC RECORDS:
{research_text}

SCIENTIFIC REQUIREMENTS:

- Do not invent sources or scientific claims.
- Distinguish established results, approximations,
  interpretations and unresolved questions.
- Do not claim to have read a full paper when only
  its abstract is available.
- Do not attribute a claim to a source unless its
  supplied content supports it.
- Explain physical mechanisms, not merely observations.
- State equations, units, assumptions and limits of validity.
- Preserve scientific nuance.

Produce exactly these sections:

# EMINENCE SIGN — PRODUCTION PACKAGE

## 1. VIDEO CONCEPT
Topic, physics domain, central question, intended viewer insight,
and why the topic deserves a short video.

## 2. CREATIVE ANGLE
Explain the misconception, hidden assumption or intuitive tension.

## 3. RESEARCH DOSSIER
Include claims, supporting evidence, source IDs and evidence limitations.

## 4. SCIENTIFIC FOUNDATION
Explain the physical mechanism, relevant equations, units,
assumptions and limits of validity.

## 5. FINAL NARRATION
Write the complete spoken script for an approximately 90-second
YouTube Short.

Target 205–220 words at approximately 140–150 words per minute.
Prioritise conceptual depth, scientific precision and logical progression.
Every sentence must advance the explanation.

Build the explanation around one central conceptual development.
Explain the underlying mechanism rather than merely describing what happens.

## 6. NARRATION ANALYSIS
Provide:
- Exact word count.
- Estimated duration at 130, 140, 150 and 160 words per minute.
- Central conceptual question.
- Logical progression.
- Underlying physical mechanism.
- Final conceptual breakthrough.

## 7. COMPLETE VISUAL STORYBOARD
Create 16–20 numbered scenes covering the entire narration.

For every scene include:
1. Scene number and duration.
2. Exact narration segment.
3. Visual composition and perspective.
4. Character and object descriptions.
5. Movement and animation instructions.
6. On-screen caption.
7. Complete image-generation prompt.
8. Complete image-to-video prompt.
9. Scientific accuracy note.

Timing:
- Scenes should generally last 4–6 seconds.
- Total duration should be approximately 90 seconds.
- Cover every sentence in its original order.
- Maintain visual continuity.
- Every scene must advance the explanation.

## 8. IMAGE GENERATION MASTER INSTRUCTIONS

Use the established Eminence Sign visual identity:

- Vertical 9:16.
- Playful, simple hand-drawn cartoon.
- Oversized circular heads.
- Stick-like limbs where appropriate.
- Imperfect black outlines and thick contours.
- Flat colours with subtle gradient shading.
- Expressive faces and eyes.
- Clear, uncluttered compositions.
- Readable bottom-positioned captions.
- Consistent recurring characters and scientific symbols.

Each scene must have its own complete image-generation prompt.
Images must be suitable as starting frames for animation.

## 9. YOUTUBE METADATA
Three accurate titles, recommended title, description and hashtags.

## 10. CLAIM REGISTER
List important factual claims, supporting sources, confidence
and unresolved questions.

## 11. LIMITATIONS
Explain what the retrieved records do not establish.

## 12. PRELIMINARY REVIEW STATUS

State that the package is awaiting independent automated scientific review.

Do not claim human approval is required.

        package_response = request_gemini(
            api_key,
            production_prompt,
            max_output_tokens=14000,
        )

        package = extract_text(package_response)

        # ==========================================
        # STAGE 5: ADVERSARIAL SCIENTIFIC REVIEW
        # ==========================================

        start_stage(report, "adversarial_scientific_review")

        review_prompt = f"""
You are an independent adversarial scientific reviewer.

Your responsibility is to evaluate scientific accuracy rigorously.

TOPIC:
{json.dumps(plan, indent=2, ensure_ascii=False)}

RETRIEVED SOURCES:
{research_text}

PRODUCTION PACKAGE:
{package}

Evaluate:
1. Physical mechanisms and reference frames.
2. Equations, units and assumptions.
3. Whether conclusions follow from evidence.
4. Whether sources support attributed claims.
5. Whether narration exaggerates established knowledge.
6. Whether diagrams imply false mechanisms.
7. Whether abstracts are treated as full-paper verification.

Return exactly these headings:

## REVIEW VERDICT
PASS, HOLD or REJECT.

## BLOCKING SCIENTIFIC ERRORS

## UNSUPPORTED OR OVERSTATED CLAIMS

## SOURCE-TO-CLAIM AUDIT

## REQUIRED CORRECTIONS

## WHAT HAS NOT BEEN VERIFIED

## REVIEW SUMMARY

PASS only if no blocking scientific errors remain and all
important factual claims are supported by the supplied evidence.

HOLD if significant uncertainties or evidence gaps remain.

REJECT if serious scientific errors or misleading claims exist.

Never invent references or claim to have inspected full papers
when only abstracts were supplied.
"""

        review_response = request_gemini(
            api_key,
            review_prompt,
            max_output_tokens=7000,
        )

        review = extract_text(review_response)

        # ==========================================
        # ASSEMBLE FINAL OUTPUT
        # ==========================================

        source_section = [
            "## RETRIEVED SCHOLARLY SOURCES",
            "",
            f"Total records: {len(records)}",
            "",
            f"Records containing abstracts: {abstract_count}",
            "",
            research_text.strip(),
        ]

        review_section = [
            "## INDEPENDENT SCIENTIFIC REVIEW",
            "",
            review.strip(),
        ]

        review_result = inspect_independent_review()

        publication_gate = review_result["verdict"]

        if publication_gate not in ("PASS", "HOLD", "REJECT"):
            publication_gate = "HOLD"

        gate_section = [
            "## AUTOMATED PUBLICATION GATE",
            "",
            f"**PUBLICATION STATUS: {publication_gate}**",
            "",
            "PASS: Eligible for the next automated production stages.",
            "HOLD: Processing is blocked pending correction.",
            "REJECT: Production is rejected.",
            "",
            "No manual approval step is required.",
        ]

        final_package = "\n\n".join([
            package.strip(),
            "\n".join(source_section),
            "\n".join(review_section),
            "\n".join(gate_section),
        ])

        PACKAGE_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        PACKAGE_FILE.write_text(
            final_package + "\n",
            encoding="utf-8",
        )

        report["outputs"]["production_package"] = verify_file(
            PACKAGE_FILE,
            "Final production package",
        )

        report["outputs"]["independent_review"] = {
            "status": review_result["status"],
            "verdict": review_result["verdict"],
            "reason": review_result["reason"],
        }

        finish_stage(
            report,
            "adversarial_scientific_review",
        )

        finish_stage(
            report,
            "production_package_generation",
        )

        report["publication_gate"] = publication_gate
        report["overall_status"] = "COMPLETED"
        report["finished_at"] = current_time()

        save_report(report)

        log("Production package completed.")
        log(f"Publication gate: {publication_gate}")
        log(f"Package: {PACKAGE_FILE}")

    except Exception as exc:

        error_message = str(exc)

        log(f"PIPELINE FAILED: {error_message}")

        report["errors"].append({
            "message": error_message,
            "traceback": traceback.format_exc(),
            "timestamp": current_time(),
        })

        for stage, details in report["stages"].items():

            if details["status"] == "RUNNING":
                finish_stage(
                    report,
                    stage,
                    "FAILED",
                )

        report["overall_status"] = "FAILED"
        report["publication_gate"] = "HOLD"
        report["finished_at"] = current_time()

        save_report(report)

        raise


if __name__ == "__main__":

    try:
        main()

    except Exception:
        traceback.print_exc()
        sys.exit(1)
