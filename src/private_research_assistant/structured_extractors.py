from __future__ import annotations

import re
from datetime import date
from typing import Any

from .dates import is_active_deadline
from .models import UNKNOWN, Opportunity
from .evidence import clear_unsupported_fields, normalize_excerpt


AI_TERMS = (
    "agentic",
    "artificial intelligence",
    "medical data science",
    "ai in medicine",
    "machine learning",
    "deep learning",
    "reinforcement learning",
    "generative",
    "computer vision",
    "nlp",
    "natural language processing",
    "trustworthy ai",
    "explainable ai",
    "xai",
    "health ai",
    "representation learning",
    "self-supervised",
    "contrastive learning",
    "multimodal",
    "foundation model",
    "uncertainty quantification",
    "domain adaptation",
    "information acquisition",
)


def is_phd_advert(title: str, text: str) -> bool:
    """Accept an explicit doctoral title or project label, not merely a required PhD degree."""
    mixed_role = re.search(
        r"\b(?:phd|ph\.d\.?|doctoral)(?:\s+(?:student|candidate|researcher|position))?"
        r"\s*(?:/|or|and)\s*postdoc|"
        r"\bpostdoc\w*(?:\s+(?:researcher|position))?\s*(?:/|or|and)\s*(?:phd|ph\.d\.?|doctoral)\b",
        title, re.I,
    )
    if mixed_role:
        return True
    if re.search(r"\b(?:postdoc\w*|professor|lecturer)\b", title, re.I):
        return False
    if re.search(r"\b(?:phd|ph\.d\.?|doctoral|doctorate)\b", title, re.I):
        return True
    return bool(re.search(
        r"Qualification Type:\s*\|\s*PhD\b|"
        r"\b(?:phd|ph\.d\.?)\s+(?:research\s+)?(?:project|studentship|position|fellowship)\b|"
        r"\bdoctoral\s+(?:project|studentship|position|fellowship)\b", text, re.I))


def extract_known_source_opportunities(
    doc_id: str,
    chunks: list[dict[str, Any]],
    crawl_date: date,
    warnings: list[dict[str, Any]] | None = None,
) -> list[Opportunity]:
    """Parse a jobs.ac.uk advert and attach the chunks supporting each field."""
    if not chunks or str(chunks[0].get("source_id", "")) != "jobs_ac_uk":
        return []
    first_chunk = chunks[0]
    page_text = "\n".join(str(chunk.get("text", "")) for chunk in chunks)

    if "the job you're looking for is no longer being advertised" in page_text.lower():
        if warnings is not None:
            warnings.append({"doc_id": doc_id, "kind": "closed"})
        return []
    if "| Qualification Type: | PhD |" not in page_text:
        return []

    title = _first_match(page_text, r"(?m)^#\s+(.+?)\s*$")
    institution = _first_match(page_text, r"(?m)^###\s+\*\*(.+?)\*\*")
    location = _table_value(page_text, "Location")
    funding = _table_value(page_text, "Funding amount")
    deadline = _table_value(page_text, "Closes") or _table_value(page_text, "Expires")
    url = str(first_chunk.get("url") or UNKNOWN)

    if not title or not is_phd_advert(title, page_text):
        return []
    if not _is_ai_related(page_text):
        return []
    if not is_active_deadline(deadline, crawl_date):
        if warnings is not None:
            warnings.append({"doc_id": doc_id, "kind": "inactive_or_unparseable_deadline", "deadline": deadline})
        return []

    eligibility = _find_sentence(
        chunks,
        (
            "applicants should",
            "candidate should",
            "candidates should",
            "you should",
            "you must have",
            "eligibility",
            "requirements",
        ),
    )
    topic_fit = _find_sentence(chunks, AI_TERMS)

    opportunity = Opportunity(
        title=_clean(title),
        university_or_lab=_clean(institution or UNKNOWN),
        country=_infer_country(location, institution),
        deadline=_clean(deadline or UNKNOWN),
        funding=_clean(funding or UNKNOWN),
        eligibility=_clean(eligibility),
        topic_fit=_clean(topic_fit),
        application_url=url,
    )
    fields = ["title", "university_or_lab", "country", "deadline", "funding", "application_url"]
    if eligibility != UNKNOWN:
        fields.append("eligibility")
    if topic_fit != UNKNOWN:
        fields.append("topic_fit")

    for name in fields:
        value = getattr(opportunity, name)
        opportunity.evidence_refs[name] = []
        for chunk in chunks:
            if name == "application_url":
                supported = value == chunk.get("url")
            else:
                supported = normalize_excerpt(value) in normalize_excerpt(str(chunk.get("text", "")))
            if supported:
                opportunity.evidence_refs[name].append(str(chunk["evidence_id"]))
    clear_unsupported_fields(opportunity, {c["evidence_id"]: c for c in chunks})
    return [opportunity] if opportunity.title != UNKNOWN else []


def _table_value(text: str, label: str) -> str | None:
    pattern = rf"\|\s*{re.escape(label)}:\s*\|\s*(.*?)\s*\|"
    return _first_match(text, pattern)


def _first_match(text: str, pattern: str) -> str | None:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return _clean(match.group(1))


def _find_sentence(chunks: list[dict[str, Any]], needles: tuple[str, ...]) -> str:
    for chunk in chunks:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", str(chunk.get("text", "")))
        for sentence in sentences:
            if any(needle.casefold() in sentence.casefold() for needle in needles):
                return _clean(sentence)
    return UNKNOWN


def _is_ai_related(text: str) -> bool:
    lower = text.lower()
    return any(term in lower for term in AI_TERMS)


def _infer_country(location: str | None, institution: str | None) -> str:
    value = f"{location or ''} {institution or ''}".lower()
    for country in ("denmark", "germany", "sweden", "switzerland", "france", "spain", "netherlands", "norway", "italy"):
        if country in value:
            return country.title()
    if "united kingdom" in value:
        return "United Kingdom"
    return UNKNOWN


def _clean(value: str | None) -> str:
    if value is None:
        return UNKNOWN
    cleaned = re.sub(r"<br\s*/?>", " ", str(value), flags=re.IGNORECASE)
    cleaned = cleaned.replace("\\-", "-")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or UNKNOWN
