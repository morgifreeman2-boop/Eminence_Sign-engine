"""Free scholarly-source retrieval for Eminence Sign.

Uses Crossref and OpenAlex metadata/abstract APIs. No paid search grounding.
This discovers sources; it does NOT prove that a paper supports a claim.
"""
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path

CROSSREF = "https://api.crossref.org/works"
OPENALEX = "https://api.openalex.org/works"
EMAIL = os.getenv("CONTACT_EMAIL", "").strip()
OPENALEX_KEY = os.getenv("OPENALEX_API_KEY", "").strip()


def get_json(url):
    headers = {"User-Agent": "EminenceSignResearch/1.0"}
    if EMAIL:
        headers["User-Agent"] += f" (mailto:{EMAIL})"
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(
                f"Research source API returned HTTP {exc.code}: "
                + exc.read().decode("utf-8", errors="replace")[:500]
            )
    raise RuntimeError("Research source request failed.")


def clean_text(value):
    value = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def reconstruct_abstract(index):
    if not index:
        return ""
    words = []
    for word, positions in index.items():
        for pos in positions:
            if pos >= len(words):
                words.extend([""] * (pos + 1 - len(words)))
            words[pos] = word
    return " ".join(words).strip()




def screen_source(record):
    """Flag potential source risks; this is not a quality verdict."""
    title = (record.get("title") or "").lower()
    abstract = (record.get("abstract") or "").strip().lower()
    venue = (record.get("venue") or "").lower()

    text = f"{title} {abstract}"
    flags = []

    alternative_terms = [
        "alternative theory of relativity",
        "refutes general relativity",
        "general relativity is wrong",
        "yarman",
        "yark theory",
    ]

    alternative_framework_terms = [
        "reinterpretation",
        "alternative framework",
        "new theoretical framework",
        "proposed framework",
        "reformulation of",
        "constructive reinterpretation",
        "alternative formulation",
    ]

    critical_terms = [
        "problematic",
        "inconsistenc",
        "paradox",
        "contradiction",
        "critique",
        "criticiz",
        "criticis",
        "fails to",
        "should not be taken literally",
        "limitations of",
    ]

    speculative_terms = [
        "speculative",
        "conjecture",
        "hypothetical framework",
        "proposed new theory",
    ]

    preprint_terms = [
        "arxiv",
        "preprint",
        "working paper",
    ]

    if any(term in text for term in alternative_terms):
        flags.append("ALTERNATIVE_OR_CRITICAL_THEORY")

    if any(term in text for term in alternative_framework_terms):
        flags.append("ALTERNATIVE_FRAMEWORK_REQUIRES_REVIEW")

    if any(term in text for term in critical_terms):
        flags.append("CRITICAL_OR_DISPUTED_INTERPRETATION_REQUIRES_REVIEW")

    if any(term in text for term in speculative_terms):
        flags.append("POTENTIALLY_SPECULATIVE")

    if any(term in venue for term in preprint_terms):
        flags.append("PREPRINT_OR_REPOSITORY")

    if len(abstract) < 80:
        flags.append("ABSTRACT_MISSING_OR_TOO_SHORT")

    return {
        "screening_flags": flags,
        "screening_note": (
            "One or more risk indicators detected. Human assessment required; "
            "these flags do not establish that the source is unreliable."
            if flags else
            "No automatic warning detected; source relevance and quality "
            "remain unverified."
        )
    }


def crossref_search(query, rows=5):
    params = {
        "query": query, "rows": rows,
        "select": "title,author,published,container-title,DOI,URL,abstract,type"
    }
    if EMAIL:
        params["mailto"] = EMAIL
    data = get_json(CROSSREF + "?" + urllib.parse.urlencode(params))
    records = []
    for item in data.get("message", {}).get("items", []):
        title = (item.get("title") or [""])[0]
        doi = item.get("DOI", "")
        date_parts = item.get("published", {}).get("date-parts", [[]])[0]
        authors = []
        for author in item.get("author", [])[:5]:
            name = " ".join(x for x in (
                author.get("given"), author.get("family")
            ) if x)
            if name:
                authors.append(name)
        abstract = clean_text(item.get("abstract", ""))
        records.append({
            "provider": "Crossref", "title": title, "authors": authors,
            "year": date_parts[0] if date_parts else None,
            "venue": (item.get("container-title") or [""])[0],
            "doi": doi,
            "url": item.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
            "abstract": abstract,
            "evidence_level": "abstract_available" if abstract else "metadata_only"
        })
    return records


def openalex_search(query, per_page=5):
    params = {"search": query, "per-page": per_page}
    if OPENALEX_KEY:
        params["api_key"] = OPENALEX_KEY
    data = get_json(OPENALEX + "?" + urllib.parse.urlencode(params))
    records = []
    for item in data.get("results", []):
        authors = []
        for authorship in item.get("authorships", [])[:5]:
            name = authorship.get("author", {}).get("display_name")
            if name:
                authors.append(name)
        abstract = reconstruct_abstract(item.get("abstract_inverted_index"))
        records.append({
            "provider": "OpenAlex", "title": item.get("title", ""),
            "authors": authors, "year": item.get("publication_year"),
            "venue": (item.get("primary_location") or {}).get(
                "source", {}
            ).get("display_name", ""),
            "doi": item.get("doi") or "",
            "url": item.get("doi") or item.get("id", ""),
            "abstract": abstract,
            "open_access": (item.get("open_access") or {}).get("is_oa"),
            "evidence_level": "abstract_available" if abstract else "metadata_only"
        })
    return records


def retrieve_sources(queries, max_records=12):
    """Return deduplicated source records for up to three targeted queries."""
    found = {}
    for query in queries[:3]:
        for provider in (crossref_search, openalex_search):
            try:
                results = provider(query, 5)
            except Exception as exc:
                print(f"[Research] {provider.__name__} failed: {exc}", flush=True)
                continue
            for record in results:
                title_key = re.sub(
                    r"[^a-z0-9]+", "", record.get("title", "").lower()
                )
                key = (record.get("doi") or title_key).lower()
                if not key:
                    continue
                old = found.get(key)
                if old is None or (
                    not old.get("abstract") and record.get("abstract")
                ):
                    found[key] = record
        time.sleep(0.3)

    
    records = list(found.values())
    for record in records:
        screening = screen_source(record)
        record.update(screening)
    records.sort(
        key=lambda x: (
            x.get("evidence_level") == "abstract_available",
            bool(x.get("doi"))
        ),
        reverse=True
    )
    return records[:max_records]


def format_sources(records):
    if not records:
        return (
            "NO SCHOLARLY RECORDS RETRIEVED. Do not invent sources. "
            "The publication gate must remain HOLD."
        )
    blocks = []
    for i, record in enumerate(records, 1):
        blocks.append(
            f"""### Source S{i}
Provider: {record.get('provider')}
Title: {record.get('title')}
Authors: {', '.join(record.get('authors', [])) or 'Not supplied'}
Year: {record.get('year') or 'Not supplied'}
Venue: {record.get('venue') or 'Not supplied'}
DOI: {record.get('doi') or 'Not supplied'}
URL: {record.get('url') or 'Not supplied'}
Evidence level: {record.get('evidence_level')}
Screening flags: {', '.join(record.get('screening_flags', [])) or 'None detected'}
Screening note: {record.get('screening_note', 'Human assessment required.')}
Abstract: {record.get('abstract') or 'No abstract retrieved; metadata only.'}
"""
        )
    return "\n".join(blocks)


def save_sources(records, path="output/research-sources.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
