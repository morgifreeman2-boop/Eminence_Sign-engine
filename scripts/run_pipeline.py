from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import traceback

from datetime import datetime, timezone
from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
OUTPUT_DIR = ROOT / "output"

GENERATOR = SCRIPTS_DIR / "generate_package.py"

PACKAGE_FILE = OUTPUT_DIR / "production-package.md"
SOURCES_FILE = OUTPUT_DIR / "research-sources.json"
REPORT_FILE = OUTPUT_DIR / "pipeline-report.json"


# --------------------------------------------------
# PIPELINE CONFIGURATION
# --------------------------------------------------

PIPELINE_NAME = "Eminence Sign Production Pipeline"
PIPELINE_VERSION = "1.0"

# These are the stages currently implemented.
# Additional stages will be connected as we build them.

STAGES = [
    "topic_planning",
    "scientific_research",
    "production_package_generation",
    "adversarial_scientific_review",
]


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

def log(message):
    timestamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{timestamp} UTC] {message}", flush=True)


def current_time():
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------
# PIPELINE REPORT
# --------------------------------------------------

def save_report(report):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# --------------------------------------------------
# OUTPUT VERIFICATION
# --------------------------------------------------

def verify_file(path, description):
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


def verify_research_json():
    if not SOURCES_FILE.exists():
        raise RuntimeError(
            "The research sources file was not created."
        )

    try:
        with SOURCES_FILE.open("r", encoding="utf-8") as file:
            json.load(file)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"The research sources file contains invalid JSON: {exc}"
        ) from exc

    return verify_file(
        SOURCES_FILE,
        "Research sources"
    )


def inspect_independent_review():
    """
    Read the actual independent review from the generated package.
    Missing or unreadable verdicts are treated as HOLD.
    """

    package_text = PACKAGE_FILE.read_text(encoding="utf-8")

    review_match = re.search(
        r"(?ims)^##\s+INDEPENDENT SCIENTIFIC REVIEW\s*$"
        r"(.*?)"
        r"(?=^##\s+ENFORCED PUBLICATION GATE\s*$|\Z)",
        package_text
    )

    if not review_match:
        return {
            "status": "MISSING",
            "verdict": "HOLD",
            "reason": "Independent scientific review section was not found."
        }

    review_text = review_match.group(1)

    verdict_match = re.search(
        r"(?im)^##\s+REVIEW VERDICT\s*\n+\s*(PASS|HOLD|REJECT)\b",
        review_text
    )

    if not verdict_match:
        return {
            "status": "UNREADABLE",
            "verdict": "HOLD",
            "reason": "A clear review verdict could not be extracted."
        }

    verdict = verdict_match.group(1).upper()

    return {
        "status": "READABLE",
        "verdict": verdict,
        "reason": "Independent review verdict successfully extracted."
    }


# --------------------------------------------------
# STAGE EXECUTION
# --------------------------------------------------

def run_package_generation():
    if not GENERATOR.exists():
        raise RuntimeError(
            f"Cannot find generator: {GENERATOR}"
        )

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Check your GitHub repository secrets."
        )

    log("Starting production-package generator...")
    log("This includes topic planning, research retrieval, "
        "package generation and adversarial review.")

    result = subprocess.run(
        [sys.executable, str(GENERATOR)],
        cwd=ROOT,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"generate_package.py failed with exit code {result.returncode}"
        )

    log("Production-package generator completed successfully.")


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    log("=" * 55)
    log(PIPELINE_NAME)
    log("=" * 55)

    try:

        # STAGE 1–4:
        # The existing generator performs these stages internally.

        for stage in STAGES:
            report["stages"][stage] = {
                "status": "PENDING",
                "started_at": None,
                "finished_at": None,
            }

        for stage in STAGES:
            report["stages"][stage]["status"] = "RUNNING"
            report["stages"][stage]["started_at"] = current_time()

        run_package_generation()

        # Verify generated files.

        report["outputs"]["production_package"] = verify_file(
            PACKAGE_FILE,
            "Production package"
        )

        report["outputs"]["research_sources"] = verify_research_json()

                # Inspect the actual independent scientific review.
        review_check = inspect_independent_review()
        report["scientific_review"] = review_check

        # Publication cannot be approved by this automated process.
        # A rejection remains a rejection; everything else stays on HOLD.
        if review_check["verdict"] == "REJECT":
            report["publication_gate"] = "REJECT"
        else:
            report["publication_gate"] = "HOLD"

        # Mark the review stage accurately.
        for stage in STAGES:
            if (
                stage == "adversarial_scientific_review"
                and review_check["status"] != "READABLE"
            ):
                report["stages"][stage]["status"] = "BLOCKED"
            else:
                report["stages"][stage]["status"] = "COMPLETED"

            report["stages"][stage]["finished_at"] = current_time()

        report["overall_status"] = "SUCCESS"

        log(
            f"Independent review verdict: "
            f"{review_check['verdict']}"
        )
        log(
            f"Review extraction status: "
            f"{review_check['status']}"
        )

        log("All currently implemented pipeline stages completed.")

    except Exception as exc:

        report["overall_status"] = "FAILED"
        report["errors"].append({
            "message": str(exc),
            "traceback": traceback.format_exc(),
        })

        log(f"PIPELINE FAILED: {exc}")

        raise

    finally:

        report["finished_at"] = current_time()

        # Publication remains on HOLD.
        # Successful generation does not mean scientific approval.

        report["publication_gate"] = "HOLD"

        save_report(report)

        log(f"Pipeline report saved: {REPORT_FILE}")
        log(f"Overall status: {report['overall_status']}")
        log(f"Publication gate: {report['publication_gate']}")

    log("=" * 55)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        sys.exit(1)
