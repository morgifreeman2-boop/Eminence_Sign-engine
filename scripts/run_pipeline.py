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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "pipeline": PIPELINE_NAME,
        "version": "3.0",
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

    MAX_CONCEPT_ATTEMPTS = 3
    MAX_SCRIPT_REVISIONS = 2

    def save_json(filename, data):
        path = OUTPUT_DIR / filename
        path.write_text(
            json.dumps(
                data,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return verify_file(path, filename)

    try:

        approved_script = None
        storyboard = None
        records = None
        plan = None
        rating = None

        # ==========================================
        # CONCEPT RESTART LOOP
        # ==========================================

        for concept_attempt in range(
            1,
            MAX_CONCEPT_ATTEMPTS + 1,
        ):

            log(
                f"Starting concept attempt "
                f"{concept_attempt}/{MAX_CONCEPT_ATTEMPTS}."
            )

            # ======================================
            # STAGE 1: IDEA GENERATION
            # ======================================

            start_stage(report, "idea_generation")

            ideas = generate_ideas()

            if not isinstance(ideas, list) or len(ideas) != 20:
                raise RuntimeError(
                    "Idea Generation Agent must return exactly 20 ideas."
                )

            for index, idea in enumerate(ideas, 1):

                if (
                    not isinstance(idea, dict)
                    or not idea.get("statement")
                    or not idea.get("introduction")
                ):
                    raise RuntimeError(
                        f"Idea {index} is invalid."
                    )

            report["outputs"]["generated_ideas"] = save_json(
                "generated-ideas.json",
                ideas,
            )

            finish_stage(report, "idea_generation")

            # ======================================
            # STAGE 2: IDEA SELECTION
            # ======================================

            start_stage(report, "idea_selection")

            selection = select_idea(ideas)

            if not isinstance(selection, dict):
                raise RuntimeError(
                    "Idea Selection Agent returned an invalid result."
                )

            selected_number = selection["selected_idea_number"]

            if not 1 <= selected_number <= 20:
                raise RuntimeError(
                    "Selected idea number is invalid."
                )

            selected_idea = ideas[selected_number - 1]

            plan = {
                "topic": selected_idea["statement"],
                "idea_statement": selected_idea["statement"],
                "idea_introduction": selected_idea["introduction"],
                "central_question": selection["central_question"],
                "domain": selected_idea.get(
                    "domain",
                    "Physics",
                ),
                "search_queries": selection["search_queries"],
                "reason": selection["reason"],
                "selected_idea_number": selected_number,
                "concept_attempt": concept_attempt,
            }

            report["outputs"]["selected_idea"] = save_json(
                "selected-idea.json",
                plan,
            )

            log(f"Selected topic: {plan['topic']}")

            finish_stage(report, "idea_selection")

            # ======================================
            # STAGE 3: SCIENTIFIC RESEARCH
            # ======================================

            start_stage(report, "scientific_research")

            records = retrieve_sources(
                plan["search_queries"]
            )

            if not isinstance(records, list) or not records:
                raise RuntimeError(
                    "Scientific research returned no valid records."
                )

            save_sources(records)

            research_text = format_sources(records)

            report["outputs"]["research_sources"] = (
                verify_research_json()
            )

            log(
                f"Retrieved {len(records)} scientific records."
            )

            finish_stage(report, "scientific_research")

            # ======================================
            # SCRIPT AND RATING ROUTING LOOP
            # ======================================

            revision_number = 0
            revision_feedback = None
            restart_requested = False

            while True:

                # ==================================
                # STAGE 4: SCRIPTWRITING
                # ==================================

                start_stage(report, "scriptwriting")

                script = write_script(
                    topic_plan=plan,
                    research_records=records,
                    revision_feedback=revision_feedback,
                )

                if not isinstance(script, dict):
                    raise RuntimeError(
                        "Scriptwriter Agent returned an invalid script."
                    )

                finish_stage(report, "scriptwriting")

                report["outputs"]["script"] = save_json(
                    "script.json",
                    script,
                )

                # ==================================
                # STAGE 5: ENTERTAINMENT RATING
                # ==================================

                start_stage(report, "entertainment_rating")

                rating = evaluate_script(
                    script=script,
                    topic_plan=plan,
                    research_records=records,
                    revision_number=revision_number,
                    max_script_revisions=MAX_SCRIPT_REVISIONS,
                )

                route = get_workflow_route(rating)

                report["outputs"]["entertainment_rating"] = (
                    save_json(
                        "entertainment-rating.json",
                        rating,
                    )
                )

                log(
                    f"Entertainment rating: "
                    f"{rating['decision']}"
                )

                log(
                    f"Overall score: "
                    f"{rating.get('overall_score')}"
                )

                finish_stage(
                    report,
                    "entertainment_rating",
                )

                # ==================================
                # ROUTE 1: APPROVE
                # ==================================

                if route == "storyboard_agent":

                    approved_script = rating.get(
                        "approved_script"
                    )

                    if not isinstance(approved_script, dict):
                        raise RuntimeError(
                            "Rating Agent approved the script "
                            "but did not return approved_script."
                        )

                    log(
                        "Script approved. "
                        "Passing it to Storyboard Agent."
                    )

                    break

                # ==================================
                # ROUTE 2: REVISE SCRIPT
                # ==================================

                elif route == "scriptwriter_agent":

                    revision_feedback = (
                        get_scriptwriter_revision_instructions(
                            rating
                        )
                    )

                    revision_number += 1

                    log(
                        f"Script revision "
                        f"{revision_number}/{MAX_SCRIPT_REVISIONS}."
                    )

                    log(
                        "Sending structured feedback "
                        "back to Scriptwriter Agent."
                    )

                    continue

                # ==================================
                # ROUTE 3: RESTART IDEAS
                # ==================================

                elif route == "idea_generation_agent":

                    log(
                        "Rating Agent rejected the current concept. "
                        "Restarting idea generation."
                    )

                    log(
                        f"Restart reason: "
                        f"{rating.get('restart_reason', 'Not supplied')}"
                    )

                    restart_requested = True

                    break

                else:

                    raise RuntimeError(
                        f"Unknown workflow route: {route}"
                    )

            # ======================================
            # HANDLE CONCEPT RESTART
            # ======================================

            if restart_requested:

                if concept_attempt >= MAX_CONCEPT_ATTEMPTS:
                    raise RuntimeError(
                        "Maximum concept attempts exhausted. "
                        "No script received approval."
                    )

                continue

            # An approved script means the concept loop ends.
            if approved_script is not None:
                break

        if approved_script is None:
            raise RuntimeError(
                "Pipeline ended without an approved script."
            )

        # ==========================================
        # STAGE 6: STORYBOARD CREATION
        # ==========================================

        start_stage(report, "storyboard_creation")

        storyboard = create_storyboard(
            script=approved_script,
            research_records=records,
        )

        if not isinstance(storyboard, dict):
            raise RuntimeError(
                "Storyboard Agent returned an invalid storyboard."
            )

        if not storyboard.get("storyboard"):
            raise RuntimeError(
                "Storyboard Agent returned no scenes."
            )

        report["outputs"]["approved_script"] = save_json(
            "approved-script.json",
            approved_script,
        )

        report["outputs"]["storyboard"] = save_json(
            "storyboard.json",
            storyboard,
        )

        finish_stage(report, "storyboard_creation")

        # ==========================================
        # FINAL PRODUCTION PACKAGE
        # ==========================================

        final_package = f"""# EMINENCE SIGN — PRODUCTION PACKAGE

## 1. APPROVED VIDEO SCRIPT

{json.dumps(approved_script, indent=2, ensure_ascii=False)}

## 2. ENTERTAINMENT RATING

{json.dumps(rating, indent=2, ensure_ascii=False)}

## 3. SCIENTIFIC RESEARCH RECORDS

{research_text}

## 4. COMPLETE STORYBOARD

{json.dumps(storyboard, indent=2, ensure_ascii=False)}

## 5. AUTOMATED WORKFLOW STATUS

Script rating decision: APPROVE

Storyboard creation: COMPLETED

Human approval: NOT REQUIRED

Next production stage: VISUAL GENERATION
"""

        PACKAGE_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        PACKAGE_FILE.write_text(
            final_package,
            encoding="utf-8",
        )

        report["outputs"]["production_package"] = (
            verify_file(
                PACKAGE_FILE,
                "Final production package",
            )
        )

        report["publication_gate"] = (
            "READY_FOR_VISUAL_PRODUCTION"
        )

        report["overall_status"] = "COMPLETED"
        report["finished_at"] = current_time()

        save_report(report)

        log("Script approved and storyboard completed.")
        log("Production package created.")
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
