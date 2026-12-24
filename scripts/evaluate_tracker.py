"""Opt-in real Ollama evaluation: uv run python scripts/evaluate_tracker.py.

Synthetic adverts, fixed snapshot date, temporary database. No Firecrawl calls.
Writes answers and evidence locally for manual review; not a general accuracy benchmark.
"""

import json
import tempfile
from dataclasses import asdict
from datetime import date
from pathlib import Path

from private_research_assistant.config import runtime_config_from_env
from private_research_assistant.matching import DEFAULT_PROFILE
from private_research_assistant.retrieval import ask_selected
from private_research_assistant.tracker import Tracker
from private_research_assistant.workflow import process_documents


DOCUMENTS = [
    {"source_id": "jobs_ac_uk", "source_name": "Synthetic jobs.ac.uk format",
     "url": "https://example.org/atlas", "title": "PhD in Medical Machine Learning",
     "markdown": "# PhD in Medical Machine Learning\n### **Atlas University**\n"
                 "| Qualification Type: | PhD |\n| Location: | Germany |\n"
                 "| Closes: | 30 September 2027 |\n| Funding amount: | Tuition and a stipend of EUR 2400 per month |\n"
                 "Applicants should hold a master's degree in computer science or a related subject. "
                 "The project develops machine learning methods for medical images."},
    {"source_id": "euraxess", "source_name": "Synthetic free-text advert",
     "url": "https://example.org/cedar", "title": "PhD in Multimodal Medical AI",
     "markdown": "# PhD in Multimodal Medical AI\nCedar University\nCountry: Sweden.\n"
                 "Deadline: 15 October 2027.\nFunding: Full tuition and a monthly stipend of SEK 30000.\n"
                 "Applicants should hold a master's degree in data science.\n"
                 "The project develops multimodal machine learning for clinical data. "
                 "International applicants may apply."},
]

QUESTIONS = [
    (0, "Which university hosts this PhD?", "Atlas University"),
    (0, "In which country is this PhD?", "Germany"),
    (0, "What monthly stipend is stated?", "2400"),
    (0, "What master's degree background does this advert ask for?", "computer science"),
    (1, "Which university hosts this PhD?", "Cedar University"),
    (1, "In which country is this PhD?", "Sweden"),
    (1, "What monthly stipend is stated?", "30000"),
    (1, "What master's degree background does this advert ask for?", "data science"),
    (0, "What is the supervisor's email address?", None),
    (1, "How many GPUs does this laboratory own?", None),
]


def main():
    report = {"synthetic": True, "snapshot_date": "2026-12-04",
              "models": asdict(runtime_config_from_env()), "questions": []}
    with tempfile.TemporaryDirectory(prefix="pra-model-eval-") as directory:
        tracker = Tracker(directory)
        result = process_documents(DOCUMENTS, tracker, DEFAULT_PROFILE, date(2026, 12, 4))
        report["extraction"] = result
        report["rows"] = tracker.list_adverts()
        if result["saved"] != 2:
            report["passing"] = False
        else:
            for index, (document, question, expected) in enumerate(QUESTIONS, 1):
                key = tracker.identity(DOCUMENTS[document]["url"])
                answer = ask_selected(tracker, [key], question)
                retrieved = any(item.url == DOCUMENTS[document]["url"] for item in answer.evidence)
                supported = expected.casefold() in answer.answer.casefold() if expected else answer.answer.startswith("Insufficient evidence")
                passed = supported and retrieved and (answer.verified if expected else not answer.verified)
                report["questions"].append({"question": question, "expected": expected,
                    "retrieval_hit": retrieved, "citation_ids_valid": answer.verified,
                    "expected_text_or_abstention": supported, "passing": passed,
                    "answer": answer.answer, "evidence": [asdict(item) for item in answer.evidence]})
                print(f"{index}/10 {'PASS' if passed else 'FAIL'}: {question}", flush=True)
            report["passing"] = all(case["passing"] for case in report["questions"])
    path = Path("data/outputs/tracker-model-evaluation.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Manual review report: {path}")
    return 0 if report["passing"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
