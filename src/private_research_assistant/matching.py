"""Explainable profile matching; not an admission or cost-of-living prediction."""

import json
import re
from datetime import date

from .dates import ROLLING_PHRASES, is_active_deadline, parse_deadline_text
from .paths import data_dir


DEFAULT_PROFILE = {
    "primary_topics": ["representation learning", "multimodal", "multi-modal", "foundation model",
                       "self-supervised", "contrastive learning", "vision-language", "agentic",
                       "AI agent", "LLM agent", "information acquisition", "active learning",
                       "uncertainty estimation", "uncertainty quantification", "calibration",
                       "interpretability", "explainable AI", "trustworthy AI", "robustness",
                       "domain adaptation", "domain generalization", "domain generalisation",
                       "distribution shift", "out-of-distribution"],
    "secondary_topics": ["machine learning", "deep learning", "artificial intelligence", "AI",
                         "computer vision", "medical image analysis", "image segmentation",
                         "natural language processing", "NLP", "retrieval augmented generation",
                         "evidence-grounded reasoning", "information retrieval", "clinical prediction",
                         "large language model", "LLM", "RAG"],
    "biomedical_topics": ["medical", "biomedical", "clinical", "healthcare", "health care", "patient",
                          "personalised medicine", "personalized medicine", "precision medicine",
                          "computational biology", "biological", "molecular", "genomic", "omics",
                          "pathology", "histopathology", "radiology", "radiogenomics", "biomarker",
                          "electronic health record", "EHR", "cancer", "mammography"],
    "search_queries": ["PhD representation learning healthcare", "PhD multimodal clinical data",
                       "PhD medical foundation models", "PhD uncertainty machine learning healthcare",
                       "PhD agentic AI healthcare", "PhD machine learning computational biology"],
    "preferred_countries": ["Switzerland", "Germany", "Denmark", "Netherlands", "Sweden",
                            "Norway", "United States", "United Arab Emirates", "Qatar"],
    "lower_priority_countries": ["Italy", "Spain"],
    "excluded_countries": ["Saudi Arabia"],
    "background": "Add your degree, experience and funding constraints locally.",
}


def load_profile(base_dir=None):
    path = data_dir(base_dir) / "profile.json"
    if not path.exists():
        return DEFAULT_PROFILE.copy()
    return {**DEFAULT_PROFILE, **json.loads(path.read_text(encoding="utf-8"))}


def topic_matches(text, terms):
    """Match whole phrases and simple plurals; 'AI' must not match 'paid'."""
    text = re.sub(r"[-\s]+", " ", text.casefold())
    matches = []
    for term in terms:
        phrase = re.sub(r"[-\s]+", " ", term.strip().casefold())
        if not phrase:
            continue
        pattern = r"(?<!\w)" + re.escape(phrase) + r"s?(?!\w)"
        if re.search(pattern, text):
            matches.append(term)
    return matches


def research_match(text, profile):
    """Rank method and biomedical signals separately; missing context is not a rejection."""
    primary = topic_matches(text, profile["primary_topics"])
    secondary = topic_matches(text, profile["secondary_topics"])
    if not secondary:
        primary = [term for term in primary if term.casefold() not in {"calibration", "robustness", "interpretability"}]
    biomedical = topic_matches(text, profile.get("biomedical_topics", DEFAULT_PROFILE["biomedical_topics"]))
    if primary and biomedical:
        rank, priority = 3, "Core method + biomedical context"
    elif secondary and biomedical:
        rank, priority = 2, "Related ML + biomedical context"
    elif primary or secondary:
        rank, priority = 1, "Method match; medical link unclear"
    elif biomedical:
        rank, priority = 0, "Biomedical context; ML unclear"
    else:
        rank, priority = 0, "Research fit unclear"
    development = topic_matches(text, ["develop new methods", "develop novel methods", "novel algorithms",
                                      "method development", "methodological research", "new architectures"])
    return {"priority": priority, "research_rank": rank, "matched_topics": primary + secondary,
            "biomedical_matches": biomedical, "method_development_signals": development}


def restriction_is_unclear(text, pattern):
    """Keep negated or qualified restrictions for review; this is not a language parser."""
    for match in re.finditer(pattern, text):
        prefix = re.split(r"[.;\n]", text[:match.start()])[-1]
        if re.search(r"\b(?:no|not|never|without)\b", prefix):
            return True
    return bool(re.search(r"\b(?:optional|preferred|recommended|alternatively|except|unless)\b", text))


def assess_fit(opportunity, chunks, profile, as_of=None, *, deadline_reference=None):
    as_of = as_of or date.today()
    deadline_reference = deadline_reference or as_of
    text = "\n".join(c["text"] for c in chunks)
    research = research_match(text, profile)
    exclusions = []
    questions = []
    country = opportunity.country
    if country.casefold() in {c.casefold() for c in profile["excluded_countries"]}:
        exclusions.append(f"Excluded country: {country}")
    funding = opportunity.funding.casefold()
    unfunded_pattern = r"\b(?:self[- ]funded|unfunded|no funding (?:is )?available)\b"
    funding_conflict = False
    if re.search(unfunded_pattern, funding):
        funding_conflict = restriction_is_unclear(funding, unfunded_pattern) or bool(
            re.search(r"\b(?:fully funded|scholarships?|stipends?|salary)\b", funding))
        if funding_conflict:
            questions.append("Funding wording is negated or mixed; check which support applies")
        else:
            exclusions.append("Advert explicitly states no funded PhD support")
    eligibility = opportunity.eligibility.casefold()
    eligibility_exclusions = []
    medical_pattern = r"(?:medical degree|medical licen[cs]e) (?:is )?(?:mandatory|required)"
    if re.search(medical_pattern, eligibility):
        medical_negation = re.search(r"(?:medical degree|medical licen[cs]e) (?:is )?not (?:mandatory|required)", eligibility)
        if restriction_is_unclear(eligibility, medical_pattern) or medical_negation:
            questions.append("Medical-qualification wording needs manual review")
        else:
            eligibility_exclusions.append("Mandatory medical qualification")
    citizenship_pattern = (r"(?:only (?:uk|eu|us|british|american) (?:citizens|nationals)|"
                           r"(?:uk|eu|us|british|american) (?:citizens|nationals) only)")
    if re.search(citizenship_pattern, eligibility):
        if restriction_is_unclear(eligibility, citizenship_pattern):
            questions.append("Citizenship wording needs manual review")
        else:
            eligibility_exclusions.append("Explicit citizenship restriction")
    minimum = re.search(r"(?:minimum|required|at least)\s+(?:cgpa|gpa)\s*(?:of|:)?\s*(\d+(?:\.\d+)?)\s*/\s*10\b", eligibility)
    cgpa = profile.get("cgpa_out_of_10")
    if minimum and cgpa is not None and float(minimum[1]) > float(cgpa):
        if restriction_is_unclear(eligibility, re.escape(minimum[0])):
            questions.append("Grade-minimum wording needs manual review")
        else:
            eligibility_exclusions.append("Mandatory grade minimum exceeds stated CGPA on the same /10 scale")
    exclusions.extend(eligibility_exclusions)
    deadline_active = is_active_deadline(opportunity.deadline, as_of, snapshot_date=deadline_reference)
    if not deadline_active:
        exclusions.append("Expired or unparseable deadline")
    parsed = parse_deadline_text(opportunity.deadline, deadline_reference)
    rolling = any(phrase in opportunity.deadline.casefold() for phrase in ROLLING_PHRASES)
    if parsed:
        deadline = "Dated deadline"
    elif rolling:
        deadline = "Rolling stated"
    else:
        deadline = "Unclear"
    if deadline == "Unclear":
        questions.append("Confirm that recruitment is still open")
    tuition = bool(re.search(r"full tuition|tuition (?:fees )?(?:covered|waived)|"
                             r"tuition and (?:a |an )?(?:monthly )?stipend|"
                             r"(?:covers?|covered|waived) (?:all |the )?(?:tuition|fees)", funding))
    living = bool(re.search(r"stipend|salary|living allowance", funding))
    funding_status = "Tuition and living support stated" if tuition and living else "Needs checking"
    if funding_conflict or "home fees" in funding or re.search(r"not (?:fully funded|covered)|fees (?:must|need to) be paid", funding):
        funding_status = "Needs checking"
    if funding_status == "Needs checking":
        questions.append("Confirm full tuition coverage and living support for international applicants")
    reminders = [
        "Check official doctoral admission, degree equivalence and language requirements",
        "Confirm funding eligibility for your citizenship and sufficient local living costs",
    ]
    if eligibility == "unknown":
        questions.append("The advert's eligibility requirements are missing")
    if country == "unknown":
        questions.append("Confirm the position's country")
    if not research["matched_topics"]:
        questions.append("Research-method fit is not established by the collected text")
    elif not research["biomedical_matches"]:
        questions.append("Check whether the ML research has a meaningful biomedical application")
    if not research["method_development_signals"]:
        questions.append("Check whether the project develops ML methods or mainly applies existing models")
    if country in profile["preferred_countries"]:
        geography = "Preferred"
    elif country in profile["lower_priority_countries"]:
        geography = "Lower priority"
    else:
        geography = "Review"
    return {
        **research,
        "fit_basis": "Method and biomedical phrases matched in advert text. Their presence does not prove project fit or methodological novelty.",
        "geography": geography,
        "funding": funding_status, "eligibility": "Ineligible" if eligibility_exclusions else "Unclear",
        "deadline": deadline, "needs_checking": bool(questions),
        "deadline_active": deadline_active,
        "deadline_reference_date": deadline_reference.isoformat(),
        "deadline_date": parsed.isoformat() if parsed else None,
        "questions": questions, "reminders": reminders, "exclusions": exclusions,
    }
