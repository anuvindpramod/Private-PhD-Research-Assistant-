import json
import os
import runpy
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from private_research_assistant import UserFacingError
from private_research_assistant.demo import sample_chunks
from private_research_assistant.dates import is_active_deadline
from private_research_assistant.extraction import extract_document
from private_research_assistant.matching import DEFAULT_PROFILE, assess_fit, research_match, topic_matches
from private_research_assistant.models import Opportunity
from private_research_assistant.retrieval import AnswerResult, RetrievedEvidence, answer_from_evidence, ask_selected
from private_research_assistant.sources import CURATED_SOURCES
from private_research_assistant.tracker import Tracker, normalize_url
from private_research_assistant.workflow import advert_text, collect_adverts, planned_queries, process_documents, refresh


def sample_document(name="Example", url="https://www.jobs.ac.uk/job/ABC/phd-medical-ai"):
    return {"source_id": "jobs_ac_uk", "source_name": "jobs.ac.uk", "url": url,
            "title": f"PhD in Medical AI at {name}", "markdown":
            f"# PhD in Medical AI at {name}\n### **{name} University**\n"
            "| Qualification Type: | PhD |\n| Location: | Germany |\n"
            "| Closes: | 30 September 2027 |\n| Funding amount: | Tuition and a stipend |\n"
            "Applicants should hold a relevant master's degree. The project studies medical machine learning."}


class TrackerTests(unittest.TestCase):
    def setUp(self):
        from llama_index.core.embeddings import MockEmbedding
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tracker = Tracker(self.temp.name)
        self.embedding = Mock(wraps=MockEmbedding(embed_dim=8))
        replacement = patch("private_research_assistant.tracker.create_embed_model", return_value=self.embedding)
        replacement.start()
        self.addCleanup(replacement.stop)
        environment = patch.dict(os.environ, {"ANONYMIZED_TELEMETRY": "False"})
        environment.start()
        self.addCleanup(environment.stop)

    def refresh(self, *documents):
        return process_documents(documents or [sample_document()], self.tracker, DEFAULT_PROFILE,
                                 date(2026, 12, 4), progress=lambda _: None)

    def test_refresh_restart_and_changed_text_preserve_decisions(self):
        self.assertEqual(self.refresh()["saved"], 1)
        row = self.tracker.list_adverts()[0]
        self.tracker.update_decision(row["id"], "shortlist", "Applied", "2026-12-04", "Contacted PI")
        calls = self.embedding.get_text_embedding_batch.call_count
        self.assertEqual(self.refresh()["unchanged"], 1)
        self.assertEqual(self.embedding.get_text_embedding_batch.call_count, calls)
        doc = sample_document()
        doc["markdown"] += " New research details."
        self.refresh(doc)
        restarted = Tracker(self.temp.name)
        row = restarted.list_adverts()[0]
        self.assertEqual((row["review"], row["status"], row["notes"], row["applied_on"]),
                         ("shortlist", "Applied", "Contacted PI", "2026-12-04"))
        self.assertEqual(set(restarted.collection().get()["ids"]), {c["evidence_id"] for c in row["chunks"]})

    def test_yearless_deadline_stays_expired_after_restart_and_refresh(self):
        document = sample_document()
        document["markdown"] = document["markdown"].replace("30 September 2027", "15 December")
        self.refresh(document)
        original = self.tracker.list_adverts()[0]
        self.tracker.update_decision(original["id"], "shortlist", "Applied", "2026-12-04", "Keep my notes")
        restarted = Tracker(self.temp.name)
        next_year = date(2027, 1, 1)
        result = process_documents([document], restarted, DEFAULT_PROFILE, next_year, progress=lambda _: None)
        self.assertEqual(result["unchanged"], 1)
        saved = restarted.get(original["id"])
        self.assertEqual(saved["assessment"]["deadline_date"], "2026-12-15")
        self.assertFalse(saved["assessment"]["deadline_active"])
        self.assertEqual(saved["facts"]["deadline"], "15 December")
        self.assertEqual(saved["facts"]["evidence_refs"], original["facts"]["evidence_refs"])

        document["markdown"] += " Updated project description."
        result = process_documents([document], restarted, DEFAULT_PROFILE, next_year, progress=lambda _: None)
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(restarted.get(original["id"])["assessment"]["deadline_date"], "2026-12-15")

        document["markdown"] = document["markdown"].replace("15 December", "20 December")
        result = process_documents([document], restarted, DEFAULT_PROFILE, next_year, progress=lambda _: None)
        self.assertEqual(result["saved"], 1)
        saved = restarted.get(original["id"])
        self.assertEqual(saved["assessment"]["deadline_date"], "2027-12-20")
        self.assertEqual((saved["review"], saved["status"], saved["notes"]), ("shortlist", "Applied", "Keep my notes"))

    def test_empty_cleaned_page_skips_model_and_preserves_existing_evidence(self):
        empty = {**sample_document(url="https://academicpositions.com/ad/lab/2026/empty"),
                 "source_id": "academic_positions", "markdown": "#### Jobs from this employer\nOther jobs"}
        with patch("private_research_assistant.workflow.create_llm") as model:
            result = self.refresh(empty, sample_document())
            self.assertEqual((result["saved"], result["rejected"]), (1, 1))
            self.assertEqual(result["warnings"][0]["kind"], "missing_page_text")
            model.assert_not_called()
            original = self.tracker.list_adverts()[0]
            self.tracker.update_decision(original["id"], "shortlist", "Applied", notes="Keep evidence")
            result = self.refresh({**empty, "url": original["url"]})
            self.assertEqual(result["rejected"], 1)
            saved = self.tracker.get(original["id"])
            self.assertEqual(saved["chunks"], original["chunks"])
            self.assertEqual((saved["status"], saved["notes"]), ("Applied", "Keep evidence"))
            model.assert_not_called()

    def test_negated_restrictions_survive_real_parser_and_tracking(self):
        document = sample_document()
        document["markdown"] = document["markdown"].replace(
            "Tuition and a stipend", "This is not a self-funded PhD. Tuition and a stipend are covered")
        document["markdown"] = document["markdown"].replace(
            "Applicants should hold a relevant master's degree.", "Applicants should note: no medical degree is required.")
        result = self.refresh(document)
        self.assertEqual(result["saved"], 1)
        saved = self.tracker.list_adverts()[0]
        self.assertEqual(saved["assessment"]["exclusions"], [])
        self.assertTrue(saved["assessment"]["needs_checking"])
        self.assertIn("not a self-funded", saved["facts"]["funding"])

    def test_dismiss_cleanup_suppresses_rediscovery_and_alias(self):
        self.refresh()
        row = self.tracker.list_adverts()[0]
        alias = "https://jobs.ac.uk/job/alternate/phd"
        self.tracker.confirm_alias(row["id"], alias)
        self.tracker.update_decision(row["id"], "dismissed")
        self.assertEqual(self.tracker.list_adverts(), [])
        self.assertEqual(self.tracker.cleanup_dismissed(), 1)
        self.assertEqual(self.tracker.collection().count(), 0)
        self.assertIsNone(self.tracker.get(row["id"]))
        self.assertTrue(self.tracker.is_dismissed(self.tracker.identity(alias)))
        self.assertEqual(self.refresh()["dismissed"], 1)

    def test_embedding_failure_preserves_previous_evidence(self):
        self.refresh()
        before = self.tracker.list_adverts()[0]
        doc = sample_document()
        doc["markdown"] += " Changed text."
        self.embedding.get_text_embedding_batch.side_effect = RuntimeError("embedding unavailable")
        with self.assertRaisesRegex(RuntimeError, "embedding unavailable"):
            self.refresh(doc)
        self.assertEqual(self.tracker.list_adverts()[0], before)

    def test_chat_retrieval_is_restricted_to_selected_position(self):
        self.refresh(sample_document("First"), sample_document("Second", "https://jobs.ac.uk/job/DEF/phd"))
        first = next(r for r in self.tracker.list_adverts() if "First" in r["facts"]["title"])
        passages = self.tracker.retrieve([first["id"]], "funding")
        self.assertTrue(passages)
        self.assertTrue(all("First" in c["title"] for c in passages))
        ref = passages[0]["evidence_id"]
        with patch("private_research_assistant.retrieval.create_llm") as model:
            model.return_value.complete.return_value = f"Tuition and a stipend [{ref}]"
            answer = ask_selected(self.tracker, [first["id"]], "What funding?")
            self.assertTrue(answer.verified)
            prompt = model.return_value.complete.call_args.args[0]
            self.assertNotIn("Second", prompt)

    def test_closed_shortlisted_advert_is_retained(self):
        self.refresh()
        row = self.tracker.list_adverts()[0]
        self.tracker.update_decision(row["id"], "shortlist", "Applied")
        doc = sample_document()
        doc["markdown"] = "Applications are closed."
        self.refresh(doc)
        row = self.tracker.get(row["id"])
        self.assertEqual(row["availability"], "closed")
        self.assertEqual(row["status"], "Applied")
        self.assertTrue(row["chunks"])

    def test_different_urls_with_same_title_are_not_merged(self):
        self.refresh(sample_document(), sample_document(url="https://jobs.ac.uk/job/DEF/phd"))
        self.assertEqual(len(self.tracker.list_adverts()), 2)

    def test_generation_is_released_before_embedding_and_unchanged_skips_model(self):
        document = {**sample_document(), "source_id": "euraxess"}
        events = []
        with patch("private_research_assistant.workflow.create_llm") as create:
            model = create.return_value
            model.complete.return_value = json.dumps({"opportunities": [{
                "title": document["title"], "evidence_refs": {"title": ["passage-1"]}}]})
            model.client.generate.side_effect = lambda **kwargs: events.append("unload")
            self.embedding.get_text_embedding_batch.side_effect = lambda texts: (
                events.append("embed") or [[0.1] * 8 for text in texts])
            result = self.refresh(document)
            self.assertEqual(result["saved"], 1)
            self.assertEqual(events, ["unload", "embed"])
            self.assertEqual(create.call_args.kwargs["keep_alive"], "5m")
            self.assertEqual(model.client.generate.call_args.kwargs["keep_alive"], 0)
            self.assertEqual(self.refresh(document)["unchanged"], 1)
            self.assertEqual(model.complete.call_count, 1)
            self.assertEqual(events, ["unload", "embed"])

    def test_failed_extraction_releases_model_and_preserves_previous_row(self):
        self.refresh()
        previous = self.tracker.list_adverts()[0]
        document = {**sample_document(), "source_id": "euraxess"}
        document["markdown"] += " Changed advert."
        with patch("private_research_assistant.workflow.create_llm") as create:
            model = create.return_value
            model.complete.side_effect = TimeoutError("Model timed out")
            with self.assertRaisesRegex(TimeoutError, "Model timed out"):
                self.refresh(document)
            model.client.generate.assert_called_once()
        self.assertEqual(self.tracker.list_adverts()[0], previous)

    def test_refresh_saves_phase_timings_and_reports_progress(self):
        messages = []
        with patch("private_research_assistant.workflow.FirecrawlClient") as client:
            client.return_value.search.return_value = [sample_document()]
            result = refresh("jobs_ac_uk", self.temp.name, progress=messages.append)
            client.return_value.scrape.assert_not_called()
        self.assertEqual(result["saved"], 1)
        self.assertEqual(self.tracker.last_refresh(), result)
        self.assertGreaterEqual(result["timings_seconds"]["total"], result["timings_seconds"]["collection"])
        self.assertIn("extraction", result["timings_seconds"])
        self.assertIn("indexing", result["timings_seconds"])
        self.assertTrue(any("Search finished" in message for message in messages))
        self.assertTrue(any("Indexing and saving finished" in message for message in messages))

    def test_multiple_sources_use_explicit_query_and_keep_individual_budgets(self):
        with patch("private_research_assistant.workflow.FirecrawlClient") as client:
            client.return_value.search.return_value = []
            result = refresh(["jobs_ac_uk", "findaphd"], self.temp.name, progress=lambda _: None,
                             query="PhD multimodal learning")
            self.assertEqual(client.return_value.search.call_count, 2)
            for call in client.return_value.search.call_args_list:
                self.assertEqual(call.args[0], "PhD multimodal learning")
                self.assertEqual(call.kwargs["limit"], 5)
            client.return_value.scrape.assert_not_called()
        self.assertEqual(result["searches"], 2)
        self.assertEqual(len(result["sources"]), 2)
        with self.assertRaises(UserFacingError):
            refresh([], self.temp.name)
        with self.assertRaises(UserFacingError):
            refresh([source.source_id for source in CURATED_SOURCES[:4]], self.temp.name)

    def test_rejected_advert_retains_review_link_in_report(self):
        document = {**sample_document(), "source_id": "euraxess"}
        model = Mock()
        model.complete.return_value = '{"opportunities": []}'
        report = process_documents([document], self.tracker, DEFAULT_PROFILE, date(2026, 12, 5),
                                   progress=lambda _: None, llm=model)
        self.assertEqual(report["rejected"], 1)
        self.assertEqual(report["warnings"][0]["url"], document["url"])
        self.assertEqual(report["warnings"][0]["kind"], "unsupported_title")

    def test_manual_refresh_rotates_queries_after_restart_without_extra_requests(self):
        sources = ["findaphd", "jobs_ac_uk"]
        preview = planned_queries([CURATED_SOURCES[1], CURATED_SOURCES[0]], DEFAULT_PROFILE)
        with patch("private_research_assistant.workflow.FirecrawlClient") as client:
            client.return_value.search.return_value = []
            first = refresh(sources, self.temp.name, progress=lambda _: None)
            self.assertEqual([call.args[0] for call in client.return_value.search.call_args_list], preview)
            self.assertEqual(first["next_query_index"], 1)
            self.assertEqual([item["name"] for item in first["sources"]], ["FindAPhD", "jobs.ac.uk"])
            second = refresh(sources, self.temp.name, progress=lambda _: None)
            calls = client.return_value.search.call_args_list
            self.assertEqual([call.args[0] for call in calls[2:]], DEFAULT_PROFILE["search_queries"][1:3])
            self.assertEqual(second["next_query_index"], 2)
            custom = refresh(sources, self.temp.name, progress=lambda _: None, query="  PhD medical agents  ")
            self.assertEqual(custom["next_query_index"], 2)
            self.assertEqual(client.return_value.search.call_count, 6)
            self.assertEqual(client.return_value.search.call_args.args[0], "PhD medical agents")
            client.return_value.scrape.assert_not_called()


class CollectionTests(unittest.TestCase):
    def test_budget_domains_duplicates_and_missing_text(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = Tracker(directory)
            client = Mock()
            urls = [f"https://www.jobs.ac.uk/job/{i}/phd" for i in range(5)]
            client.search.return_value = [{"url": url, "description": "Snippet only"} for url in urls]
            client.scrape.side_effect = lambda url: {"url": url, "markdown": "Full text"}
            documents, warnings, scrapes = collect_adverts(CURATED_SOURCES[0], tracker, client)
            self.assertEqual(len(documents), 3)
            self.assertEqual(scrapes, 3)
            self.assertEqual(client.search.call_count, 1)
            self.assertEqual(client.scrape.call_count, 3)
            self.assertEqual(warnings[0]["count"], 2)
            client.search.return_value = [
                {"url": urls[0], "markdown": "Text"}, {"url": urls[0] + "?utm_source=x", "markdown": "Text"},
                {"url": "https://jobs.ac.uk.evil.example/job/1/phd", "markdown": "Text"}]
            documents, warnings, _ = collect_adverts(CURATED_SOURCES[0], tracker, client)
            self.assertEqual(len(documents), 1)
            self.assertEqual(warnings[0]["kind"], "outside_source_domain")

    def test_listing_links_are_followed_within_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            client = Mock()
            client.search.return_value = [{"url": "https://www.jobs.ac.uk/search", "markdown":
                "[PhD](/job/ABC/phd-ai) [Other](https://evil.example/job/DEF/phd)"}]
            client.scrape.return_value = {"url": "https://www.jobs.ac.uk/job/ABC/phd-ai", "markdown": "Advert"}
            docs, _, calls = collect_adverts(CURATED_SOURCES[0], Tracker(directory), client)
            self.assertEqual((len(docs), calls), (1, 1))

    def test_scrape_budget_prioritizes_research_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            client = Mock()
            client.search.return_value = [{"url": "https://www.jobs.ac.uk/search", "markdown":
                "[PhD Accounting](/job/A/phd-accounting) [PhD Medical AI](/job/B/phd-medical-ai)"}]
            client.scrape.side_effect = lambda url: {"url": url, "markdown": "Advert"}
            docs, _, calls = collect_adverts(CURATED_SOURCES[0], Tracker(directory), client, scrape_limit=1)
            self.assertEqual(calls, 1)
            self.assertIn("phd-medical-ai", docs[0]["url"])

    def test_duplicate_listing_link_reuses_already_collected_page(self):
        with tempfile.TemporaryDirectory() as directory:
            client = Mock()
            url = "https://www.jobs.ac.uk/job/B/phd-medical-ai"
            client.search.return_value = [
                {"url": "https://www.jobs.ac.uk/search", "markdown": f"[PhD Medical AI]({url})"},
                {"url": url, "title": "PhD Medical AI", "markdown": "Complete advert"}]
            docs, _, calls = collect_adverts(CURATED_SOURCES[0], Tracker(directory), client)
            self.assertEqual((len(docs), calls), (1, 0))
            client.scrape.assert_not_called()

    def test_new_relevant_advert_gets_budget_before_existing_one_or_postdoc(self):
        with tempfile.TemporaryDirectory() as directory:
            tracker = Tracker(directory)
            tracker.save("https://www.jobs.ac.uk/job/A/phd-medical-ai", "hash", Opportunity(), {}, [], "2026-12-05")
            client = Mock()
            client.search.return_value = [{"url": "https://www.jobs.ac.uk/search", "markdown":
                "[Postdoctoral researcher medical AI](/job/P/postdoc-medical-ai) "
                "[PhD Medical AI](/job/A/phd-medical-ai) [PhD Medical AI](/job/B/phd-medical-ai)"}]
            client.scrape.side_effect = lambda url: {"url": url, "markdown": "Advert"}
            docs, warnings, calls = collect_adverts(CURATED_SOURCES[0], tracker, client, scrape_limit=1)
            self.assertEqual(calls, 1)
            self.assertIn("/job/B/", docs[0]["url"])
            self.assertIn("non_phd_role", [warning["kind"] for warning in warnings])

    def test_mixed_answer_and_abstention_is_rejected(self):
        from private_research_assistant.retrieval import RetrievedEvidence, citation_errors
        evidence = [RetrievedEvidence("c1", "title", "https://example.org", "text")]
        self.assertIn("response mixes an answer with abstention", citation_errors("Answer [c1] INSUFFICIENT_EVIDENCE", evidence))


class ExtractionRegressionTests(unittest.TestCase):
    def test_research_examples_prioritize_methods_with_biomedical_context(self):
        cases = [
            ("Develop novel methods for multimodal learning from clinical records and images.", 3),
            ("Self-supervised learning of rare molecular signals in single-cell genomics.", 3),
            ("AI agents acquiring patient information for personalised healthcare.", 3),
            ("Domain generalisation for histopathology across different hospitals.", 3),
            ("Deep learning to analyse clinical records.", 2),
            ("Representation learning for satellite observations.", 1),
            ("Wet-lab cancer biology using immunostaining.", 0),
            ("Clinical recruitment and medical service administration.", 0),
            ("Calibration of clinical thermometers and medical equipment.", 0),
            ("Paid training in Spain.", 0),
        ]
        for text, expected_rank in cases:
            with self.subTest(text=text):
                self.assertEqual(research_match(text, DEFAULT_PROFILE)["research_rank"], expected_rank)

    def test_absent_medical_context_is_a_review_question_not_exclusion(self):
        row = Opportunity(title="PhD in representation learning", deadline="30 September 2027")
        result = assess_fit(row, [{"text": "Representation learning for satellite observations."}],
                            DEFAULT_PROFILE, date(2026, 12, 5))
        self.assertEqual(result["research_rank"], 1)
        self.assertEqual(result["exclusions"], [])
        self.assertTrue(any("biomedical application" in question for question in result["questions"]))

    def test_method_development_wording_is_a_signal_not_assumed_from_ml(self):
        routine = research_match("Apply foundation models to medical images.", DEFAULT_PROFILE)
        novel = research_match("Develop novel methods for foundation models on medical images.", DEFAULT_PROFILE)
        self.assertEqual(routine["research_rank"], novel["research_rank"])
        self.assertFalse(routine["method_development_signals"])
        self.assertTrue(novel["method_development_signals"])

    def test_query_plan_wraps_and_supports_blank_and_explicit_overrides(self):
        sources = list(CURATED_SOURCES[:2])
        self.assertEqual(planned_queries(sources, DEFAULT_PROFILE, {"next_query_index": 5}, " "),
                         [DEFAULT_PROFILE["search_queries"][5], DEFAULT_PROFILE["search_queries"][0]])
        self.assertEqual(planned_queries(sources, {"search_queries": []}), [source.query for source in sources])
        self.assertEqual(planned_queries(sources, DEFAULT_PROFILE, query="PhD clinical NLP"),
                         ["PhD clinical NLP"] * 2)

    def test_representation_learning_advert_uses_source_parser(self):
        document = sample_document()
        document["markdown"] = document["markdown"].replace("medical machine learning", "representation learning")
        chunk = {**document, "doc_id": "demo", "evidence_id": "demo#chunk-1", "text": document["markdown"]}
        model = Mock()
        rows = extract_document("demo", [chunk], date(2026, 12, 5), model).opportunities
        self.assertEqual(len(rows), 1)
        model.complete.assert_not_called()

    def test_qualification_word_is_not_accepted_as_funding(self):
        chunk = {"doc_id": "demo", "evidence_id": "demo#chunk-1", "source_id": "euraxess",
                 "text": "PhD in medical AI", "url": "https://example.org/phd"}
        model = Mock()
        model.complete.return_value = json.dumps({"opportunities": [{
            "title": "PhD in medical AI", "funding": "PhD",
            "evidence_refs": {"title": ["passage-1"], "funding": ["passage-1"]}}]})
        result = extract_document("demo", [chunk], date(2026, 12, 5), model)
        row, = result.opportunities
        self.assertEqual(row.funding, "unknown")
        self.assertNotIn("funding", row.evidence_refs)
        self.assertEqual(result.warnings[0]["kind"], "qualification_used_as_funding")

    def test_phd_project_label_can_be_in_body_instead_of_title(self):
        title = "Learning from Medical Images"
        for source in ("jobs_ac_uk", "euraxess"):
            with self.subTest(source=source):
                chunk = {"evidence_id": "demo#chunk-1", "doc_id": "demo", "source_id": source,
                         "text": f"# {title}\n| Qualification Type: | PhD |\n"
                                 "Funded PhD Project. Research in medical machine learning.",
                         "url": "https://example.org/project"}
                model = Mock()
                model.complete.return_value = json.dumps({"opportunities": [{
                    "title": title, "evidence_refs": {"title": ["passage-1"]}}]})
                row, = extract_document("demo", [chunk], date(2026, 12, 5), model).opportunities
                self.assertEqual(row.title, title)

    def test_phd_degree_requirement_does_not_make_a_job_a_phd_position(self):
        from private_research_assistant.structured_extractors import is_phd_advert
        self.assertFalse(is_phd_advert("Research scientist", "Applicants must have a PhD degree."))
        self.assertFalse(is_phd_advert("Postdoctoral research in medical AI", "Work on a PhD project."))

    def test_mixed_phd_postdoc_roles_keep_the_doctoral_option(self):
        from private_research_assistant.structured_extractors import is_phd_advert
        for title in ("PhD or Postdoctoral Researcher in Medical AI", "PhD/Postdoc in AI",
                      "Postdoc or PhD student in AI", "Doctoral researcher and postdoctoral researcher"):
            with self.subTest(title=title):
                self.assertTrue(is_phd_advert(title, "Research in medical machine learning."))
                for source in ("jobs_ac_uk", "euraxess"):
                    chunk = {"doc_id": "test", "evidence_id": "test#chunk-1", "source_id": source,
                             "url": "https://example.org/phd", "text": f"# {title}\n"
                             "| Qualification Type: | PhD |\nResearch in medical machine learning."}
                    model = Mock()
                    model.complete.return_value = json.dumps({"opportunities": [{
                        "title": title, "evidence_refs": {"title": ["passage-1"]}}]})
                    result = extract_document("test", [chunk], date(2026, 12, 6), model)
                    self.assertEqual(result.opportunities[0].title, title)
        self.assertFalse(is_phd_advert("Postdoc (PhD required) in AI", "A PhD degree is required."))
        self.assertFalse(is_phd_advert("Professor supervising PhD students", "Medical AI research."))

    def test_extraction_reports_model_need_without_reading_warning_text(self):
        chunk = {"doc_id": "test", "evidence_id": "test#chunk-1", "source_id": "euraxess",
                 "url": "https://example.org/phd", "text": "PhD in Medical AI"}
        self.assertTrue(extract_document("test", [chunk], date(2026, 12, 6)).needs_model)
        model = Mock()
        for text in ("", "   ", "Applications are closed."):
            with self.subTest(text=text):
                result = extract_document("test", [{**chunk, "text": text}], date(2026, 12, 6), model)
                self.assertFalse(result.needs_model)
                self.assertEqual(result.opportunities, [])
                self.assertTrue(result.warnings)
        model.complete.assert_not_called()
        model.complete.return_value = "not JSON"
        result = extract_document("test", [chunk], date(2026, 12, 6), model)
        self.assertFalse(result.needs_model)
        self.assertEqual(result.warnings[0]["kind"], "invalid_json")

    def test_topic_matching_uses_whole_phrases_and_ignores_empty_terms(self):
        self.assertEqual(topic_matches("Paid training in Spain", ["AI", "", "   "]), [])
        self.assertEqual(topic_matches("medical AI and self-supervised learning", ["AI", "self supervised"]),
                         ["AI", "self supervised"])
        self.assertEqual(topic_matches("foundation models for biomarkers", ["foundation model", "biomarker"]),
                         ["foundation model", "biomarker"])

    def test_advert_body_excludes_site_navigation_and_neighbouring_jobs(self):
        document = {"source_id": "academic_positions", "markdown":
                    "## Choose your region\nSweden Denmark\n# PhD in Medical AI\nActual advert.\n"
                    "#### Job details\nApplication deadline\n2027-09-30\nField\nAll scientific fields\n"
                    "#### Jobs from this employer\nAnother PhD in Australia"}
        text = advert_text(document)
        self.assertIn("2027-09-30", text)
        self.assertNotIn("Australia", text)
        self.assertNotIn("Sweden Denmark", text)
        self.assertNotIn("All scientific fields", text)

    def test_closed_unsupported_source_never_calls_model(self):
        chunks = sample_chunks()
        chunks[0]["source_id"] = "euraxess"
        chunks[0]["text"] = "Applications are closed."
        model = Mock()
        self.assertEqual(extract_document("demo", chunks, date(2026, 9, 5), model).opportunities, [])
        model.complete.assert_not_called()

    def test_model_sees_late_complete_chunk_and_keeps_its_reference(self):
        chunks = [{"evidence_id": f"demo#chunk-{i}", "doc_id": "demo", "source_id": "euraxess",
                   "text": "PhD in Medical AI" if i == 1 else "extra text", "url": "https://example.org"}
                  for i in range(1, 11)]
        chunks[-1]["text"] = "Tuition and a stipend"
        model = Mock()
        def respond(prompt):
            row = {"title": "PhD in Medical AI", "evidence_refs": {"title": ["demo#chunk-1"]}}
            if "Tuition and a stipend" in prompt:
                row.update(funding="Tuition and a stipend")
                row["evidence_refs"]["funding"] = ["demo#chunk-10"]
            return json.dumps({"opportunities": [row]})
        model.complete.side_effect = respond
        messages = []
        row, = extract_document("demo", chunks, date(2026, 9, 5), model, progress=messages.append).opportunities
        self.assertEqual(row.funding, "Tuition and a stipend")
        self.assertEqual(row.evidence_refs["funding"], ["demo#chunk-10"])
        self.assertEqual(model.complete.call_count, 3)
        self.assertEqual(messages, ["Extracting passages 1–4 of 10", "Extracting passages 5–8 of 10",
                                    "Extracting passages 9–10 of 10"])

    def test_expired_date_wins_over_rolling_text(self):
        self.assertFalse(is_active_deadline("30 September 2026; applications will be reviewed", date(2026, 12, 4)))
        self.assertFalse(is_active_deadline("31 February 2027; rolling", date(2026, 12, 4)))

    def test_abstention_and_no_evidence(self):
        with patch("private_research_assistant.retrieval.create_llm") as model:
            answer = answer_from_evidence("funding?", [])
            model.assert_not_called()
            self.assertFalse(answer.verified)

    def test_unknown_eligibility_is_not_rejection(self):
        row = Opportunity(title="PhD in medical AI")
        assessment = assess_fit(row, sample_chunks(), DEFAULT_PROFILE)
        self.assertEqual(assessment["exclusions"], [])
        self.assertTrue(assessment["needs_checking"])
        self.assertEqual(assessment["eligibility"], "Unclear")

    def test_negated_and_mixed_restrictions_are_reviewable(self):
        cases = [
            Opportunity(eligibility="No medical degree is required."),
            Opportunity(eligibility="A medical degree is not required."),
            Opportunity(eligibility="A medical degree is required. A medical degree is not required."),
            Opportunity(eligibility="Not only EU citizens can apply."),
            Opportunity(eligibility="Minimum GPA of 9/10 is preferred, not mandatory."),
            Opportunity(funding="This is not a self-funded PhD. Tuition and a stipend are covered."),
            Opportunity(funding="Self-funded applicants or fully funded scholarship applicants may apply."),
        ]
        profile = {**DEFAULT_PROFILE, "cgpa_out_of_10": 8.0}
        for opportunity in cases:
            with self.subTest(opportunity=opportunity):
                result = assess_fit(opportunity, sample_chunks(), profile, date(2026, 12, 6))
                self.assertEqual(result["exclusions"], [])
                self.assertNotEqual(result["eligibility"], "Ineligible")

    def test_clear_restrictions_still_exclude(self):
        cases = [
            Opportunity(eligibility="A medical degree is required."),
            Opportunity(eligibility="EU citizens only."),
            Opportunity(eligibility="Minimum GPA of 9/10."),
            Opportunity(funding="Self-funded PhD."),
            Opportunity(funding="No funding is available."),
            Opportunity(country="Saudi Arabia"),
        ]
        for opportunity in cases:
            with self.subTest(opportunity=opportunity):
                result = assess_fit(opportunity, sample_chunks(),
                                    {**DEFAULT_PROFILE, "cgpa_out_of_10": 8.0}, date(2026, 12, 6))
                self.assertTrue(result["exclusions"])

    def test_general_reminders_do_not_make_every_advert_need_checking(self):
        opportunity = Opportunity(country="Germany", deadline="30 September 2027", funding="Tuition and a stipend",
                                  eligibility="Applicants should hold a relevant master's degree.")
        chunks = [{"text": "Develop new methods in multimodal learning for clinical data."}]
        result = assess_fit(opportunity, chunks, DEFAULT_PROFILE, date(2026, 12, 6))
        self.assertFalse(result["needs_checking"])
        self.assertEqual(result["questions"], [])
        self.assertTrue(result["reminders"])
        self.assertNotEqual(result["eligibility"], "Eligible")
        for field in ("funding", "eligibility", "deadline", "country"):
            with self.subTest(field=field):
                incomplete = Opportunity.from_mapping({**opportunity.to_dict(), field: "unknown"})
                result = assess_fit(incomplete, chunks, DEFAULT_PROFILE, date(2026, 12, 6))
                self.assertTrue(result["needs_checking"])
                self.assertEqual(result["exclusions"], [])

    def test_stipend_does_not_imply_tuition_coverage(self):
        row = Opportunity(title="PhD in medical AI", funding="A stipend is paid but tuition fees are not covered")
        self.assertEqual(assess_fit(row, sample_chunks(), DEFAULT_PROFILE)["funding"], "Needs checking")

    def test_url_normalization_preserves_vacancy_query_ids(self):
        self.assertEqual(normalize_url("http://www.example.org/phd/?id=123&utm_source=x#top"),
                         "https://example.org/phd?id=123")
        self.assertEqual(normalize_url("https://www.findaphd.com/phds/project/example/?p198682&utm_source=x"),
                         "https://findaphd.com/phds/project/example?p198682")
        self.assertNotEqual(normalize_url("https://findaphd.com/phds/project/example/?p123"),
                            normalize_url("https://findaphd.com/phds/project/example/?p456"))


class BrowserAppTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.app_path = str(root / "app.py")
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "PRA_PROJECT_ROOT": self.directory,
            "PRA_API_URL": "http://testserver",
            "FIRECRAWL_API_KEY": "offline-test-only",
        }))
        self.enterContext(patch("private_research_assistant.crawl.FirecrawlClient._post",
                                side_effect=AssertionError("Unexpected Firecrawl call")))
        self.api = runpy.run_path(str(root / "api.py"))
        self.tracker = self.api["tracker"]
        self.client = self.enterContext(TestClient(self.api["app"]))
        self.enterContext(patch("httpx.request", self.request))
        self.enterContext(patch("httpx.get", lambda url, **kw: self.request("GET", url, **kw)))

    def request(self, method, url, **kwargs):
        # Route the UI through FastAPI in memory, even when a personal server is running.
        kwargs.pop("timeout", None)
        response = self.client.request(method, url, **kwargs)
        return httpx.Response(response.status_code, content=response.content,
                              headers=response.headers, request=httpx.Request(method, url))

    def test_refresh_requires_key_and_keeps_dashboard_visible(self):
        with patch.dict(os.environ, FIRECRAWL_API_KEY=""):
            app = AppTest.from_file(self.app_path, default_timeout=60).run()
            app.button(key="refresh").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Firecrawl is not configured", app.error[0].value)
        self.assertNotIn("refresh_id", app.session_state)
        self.assertEqual(app.radio[0].value, "Inbox")

    def test_polling_running_failed_and_expired_jobs_does_not_repeat_search(self):
        app = AppTest.from_file(self.app_path, default_timeout=60).run()
        job = self.api["latest_job"]
        job.update(job_id="test", status="running", message="Reading sample adverts")
        app.session_state["refresh_id"] = "test"
        app.run()
        self.assertTrue(app.button(key="refresh").disabled)
        self.assertTrue(any("Reading sample adverts" in item.value for item in app.info))
        job.update(status="failed", message="Refresh interrupted")
        app.run()
        self.assertIn("Refresh interrupted", app.error[0].value)
        self.assertNotIn("refresh_id", app.session_state)
        app.session_state["refresh_id"] = "expired"
        app.run()
        self.assertIn("expired", app.error[0].value)
        self.assertFalse(app.button(key="refresh").disabled)
        self.assertNotIn("refresh_id", app.session_state)
        self.assertIsNone(self.tracker.last_refresh())

    def test_dashboard_limits_private_data_and_respects_dismissal(self):
        url = "https://example.org/phd"
        key = self.tracker.identity(url)
        self.tracker.save(url, "test", Opportunity(title="PhD"), {}, sample_chunks(), "2026-12-04")
        route = f"/opportunities/{key}"
        self.client.patch(route, json={"notes": "Private", "review": "shortlist"})
        row = self.client.get("/dashboard").json()[0]
        self.assertNotIn("notes", row)
        self.assertNotIn("chunks", row)
        details = self.client.get(f"/dashboard/{key}").json()
        self.assertEqual(details["notes"], "Private")
        self.assertEqual(details["version"], row["version"])
        alias = {"url": "https://example.org/alternate"}
        self.assertEqual(self.client.post(route + "/aliases", json=alias).status_code, 200)
        self.assertEqual(self.tracker.identity(alias["url"]), key)
        self.client.patch(route, json={"review": "dismissed"})
        self.assertEqual(self.client.get(f"/dashboard/{key}").status_code, 404)
        self.assertEqual(self.client.get("/dashboard").json(), [])
        self.assertEqual(self.client.post(route + "/aliases", json=alias).status_code, 404)

    def test_selected_chat_clears_on_changed_evidence(self):
        url = "https://example.org/phd"
        key = self.tracker.identity(url)
        row = Opportunity(title="PhD in medical AI")
        self.tracker.save(url, "original", row, {}, sample_chunks(), "2026-12-04")
        app = AppTest.from_file(self.app_path, default_timeout=60).run()
        app.session_state[f"table-Inbox-{key}"] = {
            "edited_rows": {0: {"Select": True}}, "added_rows": [], "deleted_rows": [],
        }
        app.run()
        evidence = RetrievedEvidence("demo#1", row.title, url, "Tuition is covered")
        answer = AnswerResult("Tuition [demo#1]", [evidence])
        ask = Mock(return_value=answer)
        with patch.dict(self.api["ask"].__globals__, ask_selected=ask):
            app.chat_input[0].set_value("Funding?").run()
        ask.assert_called_once_with(self.tracker, [key], "Funding?")
        self.assertEqual(app.session_state["messages"][-1]["sources"][0]["url"], url)
        self.tracker.save(url, "updated", row, {}, sample_chunks(), "2026-12-05")
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["messages"], [])

    def test_needs_checking_shows_only_adverts_with_specific_questions(self):
        tracker = self.tracker
        chunks = [{"evidence_id": "test#chunk-1", "text": "Develop new methods in multimodal learning for clinical data."}]
        for title, funding in (("Complete advert", "Tuition and a stipend"), ("Missing funding", "unknown")):
            opportunity = Opportunity(title=title, country="Germany", deadline="30 September 2099",
                                      funding=funding, eligibility="Applicants need a relevant master's degree.")
            tracker.save(f"https://example.org/{title.replace(' ', '-')}", title, opportunity,
                         assess_fit(opportunity, chunks, DEFAULT_PROFILE), chunks, "2026-12-06")
        app = AppTest.from_file(self.app_path, default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(set(app.dataframe[0].value["Title"]), {"Complete advert", "Missing funding"})
        app.radio[0].set_value("Needs checking").run()
        self.assertFalse(app.exception)
        self.assertEqual(list(app.dataframe[0].value["Title"]), ["Missing funding"])

    def test_legacy_yearless_deadline_uses_first_seen_and_retains_shortlist(self):
        tracker = self.tracker
        opportunity = Opportunity(title="PhD in multimodal clinical learning", deadline="15 December")
        chunks = [{"evidence_id": "test#chunk-1", "text": "Multimodal learning. Deadline: 15 December."}]
        tracker.save("https://example.org/phd", "test", opportunity, {}, chunks, "2026-12-04")
        saved = tracker.list_adverts()[0]
        tracker.update_decision(saved["id"], "shortlist", "Applied", notes="Preserve")
        with patch("private_research_assistant.matching.date") as clock:
            clock.today.return_value = date(2027, 1, 1)
            app = AppTest.from_file(self.app_path, default_timeout=60).run()
            app.radio[0].set_value("Shortlist").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Deadline has passed" in warning.value for warning in app.warning))
        self.assertTrue(any("Interpreted deadline: 2026-12-15" in caption.value for caption in app.caption))
        unchanged = tracker.get(saved["id"])
        self.assertEqual(unchanged["assessment"], {})
        self.assertEqual((unchanged["status"], unchanged["notes"]), ("Applied", "Preserve"))

    def test_details_use_the_same_current_assessment_as_the_table(self):
        tracker = self.tracker
        row = Opportunity(title="PhD in multimodal clinical learning", deadline="30 September 2027")
        chunks = [{"evidence_id": "test#chunk-1", "text": "Multimodal learning for clinical data."}]
        saved_assessment = assess_fit(row, chunks, DEFAULT_PROFILE)
        saved_assessment["matched_topics"] = ["old profile match"]
        tracker.save("https://example.org/phd", "test", row, saved_assessment, chunks, "2026-12-05")

        app = AppTest.from_file(self.app_path, default_timeout=60).run()

        self.assertFalse(app.exception)
        detail_text = "\n".join(item.value for item in app.markdown)
        self.assertIn("**Research matches:** multimodal", detail_text)
        self.assertNotIn("old profile match", detail_text)
        self.assertEqual(tracker.list_adverts()[0]["assessment"]["matched_topics"], ["old profile match"])

    def test_blank_query_uses_visible_plan_and_profile_changes_are_saved(self):
        with patch("private_research_assistant.workflow.FirecrawlClient") as client:
            client.return_value.search.return_value = []
            app = AppTest.from_file(self.app_path, default_timeout=60).run()
            self.assertTrue(any(DEFAULT_PROFILE["search_queries"][0] in item.value for item in app.markdown))
            self.assertEqual(next(item for item in app.text_input if "Research search terms" in item.label).value, "")
            next(item for item in app.button if item.label == "Refresh opportunities").click().run()
            self.assertFalse(app.exception)
            client.return_value.search.assert_called_once()
            self.assertNotIn("refresh_id", app.session_state)
            self.assertEqual(client.return_value.search.call_args.args[0], DEFAULT_PROFILE["search_queries"][0])
            app.run()
            self.assertTrue(any(DEFAULT_PROFILE["search_queries"][1] in item.value for item in app.markdown))
        next(item for item in app.text_area if "Biomedical context phrases" in item.label).set_value("clinical\npathology")
        next(item for item in app.text_area if "Research search queries" in item.label).set_value("PhD personalised healthcare")
        next(item for item in app.button if item.label == "Save private profile").click().run()
        saved = json.loads((Path(self.directory) / "data/profile.json").read_text())
        self.assertEqual(saved["biomedical_topics"], ["clinical", "pathology"])
        self.assertEqual(saved["search_queries"], ["PhD personalised healthcare"])

    def test_source_budget_and_extraction_failure_are_visible(self):
        Tracker(self.directory).save_refresh_report({
            "checked_at": "2026-12-05", "documents": 1,
            "warnings": [{"kind": "scrape_budget_reached", "count": 15},
                         {"kind": "unsupported_title", "title": "Medical AI project",
                          "url": "https://example.org/missed-advert"}]})
        app = AppTest.from_file(self.app_path, default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("15 candidate links" in item.value for item in app.info))
        self.assertTrue(any("title could not be supported" in item.value for item in app.markdown))
        app.multiselect[0].set_value([s.source_id for s in CURATED_SOURCES[:2]]).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("2 searches, up to 10 search results and 6 additional" in item.value for item in app.caption))
        app.multiselect[0].set_value([]).run()
        self.assertTrue(next(item for item in app.button if item.label == "Refresh opportunities").disabled)

    def test_table_selection_keeps_then_dismisses_position(self):
        tracker = self.tracker
        row = Opportunity(title="PhD in medical AI", deadline="30 September 2027")
        tracker.save("https://example.org/phd", "test", row,
                     assess_fit(row, sample_chunks(), DEFAULT_PROFILE), sample_chunks(), "2026-12-04")
        key = tracker.identity("https://example.org/phd")
        app = AppTest.from_file(self.app_path, default_timeout=60).run()
        app.session_state[f"table-Inbox-{key}"] = {"edited_rows": {0: {"Select": True}}, "added_rows": [], "deleted_rows": []}
        app.run()
        keep = next(button for button in app.button if button.label == "Keep selected")
        self.assertFalse(keep.disabled)
        keep.click().run()
        self.assertEqual(tracker.get(key)["review"], "shortlist")
        app.radio[0].set_value("Shortlist").run()
        app.session_state[f"table-Shortlist-{key}"] = {"edited_rows": {0: {"Select": True}}, "added_rows": [], "deleted_rows": []}
        app.run()
        next(button for button in app.button if button.label == "Dismiss selected").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(tracker.list_adverts(), [])

    def test_shortlist_form_persists_after_restart(self):
        tracker = self.tracker
        opportunity = Opportunity(title="PhD in medical AI", country="Germany", deadline="30 September 2027")
        chunks = sample_chunks()
        tracker.save("https://example.org/phd", "test", opportunity,
                     assess_fit(opportunity, chunks, DEFAULT_PROFILE), chunks, "2026-12-04")
        key = tracker.identity("https://example.org/phd")
        tracker.update_decision(key, "shortlist")
        app = AppTest.from_file(self.app_path, default_timeout=60).run()
        app.radio[0].set_value("Shortlist").run()
        self.assertFalse(app.exception)
        next(item for item in app.selectbox if item.label == "Application status").set_value("Applied")
        next(item for item in app.text_area if item.label == "Personal notes").set_value("Application submitted")
        next(item for item in app.button if item.label == "Save tracking").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(Tracker(self.directory).get(key)["status"], "Applied")
        self.assertEqual(Tracker(self.directory).get(key)["notes"], "Application submitted")
        restarted = AppTest.from_file(self.app_path, default_timeout=60).run()
        restarted.radio[0].set_value("Shortlist").run()
        self.assertEqual(next(item for item in restarted.selectbox if item.label == "Application status").value, "Applied")

    def test_empty_app_and_profile_form(self):
        app = AppTest.from_file(self.app_path, default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "PhD Research Tracker")
        app.radio[0].set_value("Shortlist").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.chat_input[0].disabled)
