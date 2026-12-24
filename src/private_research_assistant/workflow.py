"""Manual refresh: collect individual adverts, extract, assess, index, save."""

import hashlib
import re
from datetime import date
from time import perf_counter
from urllib.parse import urlsplit, urljoin

from . import UserFacingError
from .config import create_llm, get_firecrawl_api_key, unload_llm
from .crawl import FirecrawlClient, _normalize_search_result
from .extraction import closed_advert, extract_document
from .matching import assess_fit, load_profile, research_match
from .models import Opportunity
from .sources import get_sources
from .tracker import Tracker, normalize_url


def allowed_url(url, source):
    parts = urlsplit(url)
    return parts.scheme in ("http", "https") and parts.hostname in source.include_domains and not parts.username


def advert_url(url, source_id):
    path = urlsplit(url).path.lower()
    patterns = {
        "jobs_ac_uk": r"/job/[^/]+/", "academic_positions": r"/ad/",
        "euraxess": r"/jobs/\d+", "findaphd": r"/phds/project/",
        "ellis_jobs": r"/jobs/[^/]+", "phdscanner": r"/(?:phd|position|job)s?/[^/]+",
    }
    return bool(re.search(patterns[source_id], path))


def planned_queries(sources, profile, previous=None, query=None):
    """One query per source; rotate themes only when a manual refresh is requested."""
    query = (query or "").strip()
    if query:
        return [query] * len(sources)
    themes = [value.strip() for value in profile.get("search_queries", []) if value.strip()]
    if not themes:
        return [source.query for source in sources]
    offset = (previous or {}).get("next_query_index", 0)
    return [themes[(offset + index) % len(themes)] for index in range(len(sources))]


def collect_adverts(source, tracker, client, search_limit=5, scrape_limit=3, progress=None, query=None):
    """One search and at most three direct scrapes, never recursive crawling."""
    if not 1 <= search_limit <= 5 or not 0 <= scrape_limit <= 3:
        raise UserFacingError("Refresh is limited to 1-5 search results and 0-3 additional scrapes.")
    started = perf_counter()
    results = client.search(query or source.query, limit=search_limit, include_domains=source.include_domains)
    if progress:
        progress(f"Search finished in {perf_counter() - started:.1f}s: {len(results)} results")
    documents = []
    warnings = []
    pending = []
    if not results:
        warnings.append({"kind": "no_search_results", "source": source.source_id})
    for item in results[:search_limit]:
        url = item.get("url", "")
        if not allowed_url(url, source):
            warnings.append({"kind": "outside_source_domain", "url": url})
            continue
        if advert_url(url, source.source_id):
            pending.append((url, item))
        else:
            warnings.append({"kind": "listing_not_an_advert", "url": url})
            for title, link in re.findall(r"\[([^\]]+)\]\(([^\s)]+)", item.get("markdown", "")):
                target = urljoin(url, link)
                if allowed_url(target, source) and advert_url(target, source.source_id):
                    pending.append((target, {"title": title}))
    candidates = {}
    for url, item in pending:
        key = normalize_url(url)
        if key not in candidates or item.get("markdown"):
            candidates[key] = (url, item)
    profile = load_profile(tracker.base_dir)
    tracked_urls = {normalize_url(row["url"]) for row in tracker.list_adverts()}

    def priority(candidate):
        url, item = candidate
        text = url + " " + item.get("title", "") + " " + (item.get("description") or "")
        match = research_match(text, profile)
        return (match["research_rank"], bool(match["method_development_signals"]),
                normalize_url(url) not in tracked_urls, bool(item.get("markdown")))

    ranked_candidates = sorted(candidates.values(), key=priority, reverse=True)
    scrapes = 0
    budget_skipped = 0
    for url, item in ranked_candidates:
        if tracker.is_dismissed(tracker.identity(url)):
            continue
        title = item.get("title", "")
        if (re.search(r"\b(?:postdoc\w*|professor|lecturer)\b", title, re.I)
                and not re.search(r"\b(?:phd|doctoral|doctorate)\b", title, re.I)):
            warnings.append({"kind": "non_phd_role", "url": url, "title": title})
            continue
        if not item.get("markdown"):
            if scrapes >= scrape_limit:
                budget_skipped += 1
                continue
            scrapes += 1
            if progress:
                progress(f"Collecting advert {scrapes}/{scrape_limit}: {item.get('title') or url}")
            started = perf_counter()
            item = client.scrape(url)
            if progress:
                progress(f"Page collected in {perf_counter() - started:.1f}s")
        final_url = item.get("url") or url
        if not allowed_url(final_url, source):
            warnings.append({"kind": "redirect_outside_source", "url": url})
            continue
        document = _normalize_search_result(source, {**item, "url": url}, 1)
        if document["markdown"]:
            documents.append(document)
        else:
            warnings.append({"kind": "missing_page_text", "url": url})
    if budget_skipped:
        warnings.append({"kind": "scrape_budget_reached", "count": budget_skipped})
    return documents, warnings, scrapes


def chunk_advert(document, advert_id, content_hash):
    from llama_index.core.node_parser import SentenceSplitter

    splitter = SentenceSplitter(chunk_size=600, chunk_overlap=80)
    doc_id = f"{advert_id}-{content_hash[:12]}"
    chunks = []
    for index, text in enumerate(splitter.split_text(document["markdown"]), 1):
        chunks.append({
            "doc_id": doc_id,
            "evidence_id": f"{doc_id}#chunk-{index}",
            "text": text,
            "title": document["title"],
            "url": document["url"],
            "source_id": document["source_id"],
            "source_name": document.get("source_name", ""),
        })
    return chunks


def advert_text(document):
    """Remove known site navigation, job-taxonomy lists and neighbouring adverts."""
    text = document["markdown"]
    if document["source_id"] == "academic_positions":
        start = re.search(r"(?m)^#{1,6} (?!Choose your\b).+", text)
        if start:
            text = text[start.start():]
        text = re.split(r"(?m)^#### (?:Jobs from this employer|About the employer|Find similar jobs)\s*$", text)[0]
        if "#### Job details" in text:
            body, details = text.split("#### Job details", 1)
            details = re.split(r"(?m)^Field\s*$", details)[0]
            text = body + "#### Job details" + details
    return text.strip()


def process_documents(documents, tracker, profile, checked_at, progress=print, llm=None):
    started = perf_counter()
    timings = {"extraction": 0.0, "indexing": 0.0}
    owns_model = llm is None
    counts = {"saved": 0, "unchanged": 0, "dismissed": 0, "rejected": 0}
    warnings = []
    for number, document in enumerate(documents, 1):
        document = {**document, "markdown": advert_text(document)}
        progress(f"Processing advert {number}/{len(documents)}: {document['title']}")
        advert_id = tracker.identity(document["url"])
        if tracker.is_dismissed(advert_id):
            counts["dismissed"] += 1
            continue
        old = tracker.get(advert_id)
        deadline_reference = checked_at
        if old:
            saved_reference = old["assessment"].get("deadline_reference_date", old["first_seen"])
            deadline_reference = date.fromisoformat(saved_reference)
        if not document["markdown"]:
            warnings.append({"url": document["url"], "title": document["title"], "kind": "missing_page_text"})
            counts["rejected"] += 1
            if old:
                tracker.mark_availability(advert_id, "changed; needs recheck", checked_at.isoformat())
            continue
        content_hash = hashlib.sha256(document["markdown"].encode()).hexdigest()
        if old and old["content_hash"] == content_hash:
            opportunity = Opportunity.from_mapping(old["facts"])
            assessment = assess_fit(opportunity, old["chunks"], profile, checked_at,
                                    deadline_reference=deadline_reference)
            tracker.save(document["url"], content_hash, opportunity, assessment, old["chunks"], checked_at.isoformat())
            tracker.prune_vectors(advert_id)
            counts["unchanged"] += 1
            progress("Unchanged text: reused extraction and embeddings")
            continue
        if closed_advert(document["markdown"]):
            if old:
                tracker.mark_availability(advert_id, "closed", checked_at.isoformat())
            warnings.append({"url": document["url"], "kind": "closed"})
            counts["rejected"] += 1
            continue
        chunks = chunk_advert(document, advert_id, content_hash)
        doc_id = chunks[0]["doc_id"]
        extraction_started = perf_counter()
        extraction = extract_document(doc_id, chunks, checked_at)
        if extraction.needs_model:
            if llm is None:
                llm = create_llm(json_mode=True, base_dir=tracker.base_dir, keep_alive="5m")
            try:
                extraction = extract_document(doc_id, chunks, checked_at, llm, progress=progress)
            finally:
                if owns_model:
                    unload_llm(llm)
        elapsed = perf_counter() - extraction_started
        timings["extraction"] += elapsed
        progress(f"Extraction finished in {elapsed:.1f}s")
        warnings.extend({**warning, "url": document["url"], "title": document["title"]}
                        for warning in extraction.warnings)
        if len(extraction.opportunities) != 1:
            counts["rejected"] += 1
            if old:
                tracker.mark_availability(advert_id, "changed; needs recheck", checked_at.isoformat())
            continue
        opportunity = extraction.opportunities[0]
        if old and opportunity.deadline != old["facts"]["deadline"]:
            deadline_reference = checked_at
        assessment = assess_fit(opportunity, chunks, profile, checked_at, deadline_reference=deadline_reference)
        if assessment["exclusions"]:
            counts["rejected"] += 1
            warnings.append({"url": document["url"], "kind": "excluded", "reasons": assessment["exclusions"]})
            if old:
                tracker.mark_availability(advert_id, "no longer meets criteria; review source", checked_at.isoformat())
            continue
        progress("Indexing new or changed passages")
        indexing_started = perf_counter()
        tracker.index_chunks(advert_id, chunks)
        tracker.save(document["url"], content_hash, opportunity, assessment, chunks, checked_at.isoformat())
        tracker.prune_vectors(advert_id)
        counts["saved"] += 1
        elapsed = perf_counter() - indexing_started
        timings["indexing"] += elapsed
        progress(f"Indexing and saving finished in {elapsed:.1f}s")
    timings["processing"] = perf_counter() - started
    return {**counts, "warnings": warnings,
            "timings_seconds": {name: round(value, 2) for name, value in timings.items()}}


def refresh(source_ids, base_dir=None, progress=print, query=None):
    """One manual refresh. Each successfully processed advert is committed independently."""
    tracker = Tracker(base_dir)
    if isinstance(source_ids, str):
        source_ids = [source_ids]
    source_ids = list(dict.fromkeys(source_ids))
    if not 1 <= len(source_ids) <= 3:
        raise UserFacingError("Select between one and three sources for a refresh.")
    sources = sorted(get_sources(source_ids), key=lambda source: source_ids.index(source.source_id))
    profile = load_profile(base_dir)
    previous = tracker.last_refresh() or {}
    queries = planned_queries(sources, profile, previous, query)
    client = FirecrawlClient(api_key=get_firecrawl_api_key(base_dir))
    started = perf_counter()
    result = {"saved": 0, "unchanged": 0, "dismissed": 0, "rejected": 0, "documents": 0,
              "searches": 0, "additional_scrapes": 0, "warnings": [], "sources": [],
              "requested_sources": source_ids, "checked_at": date.today().isoformat(),
              "next_query_index": previous.get("next_query_index", 0),
              "timings_seconds": {"collection": 0.0, "extraction": 0.0, "indexing": 0.0, "processing": 0.0}}
    for source, search_query in zip(sources, queries):
        progress(f"Searching {source.name}: {search_query} · up to 5 results and 3 additional scrapes")
        collection_started = perf_counter()
        documents, warnings, scrapes = collect_adverts(source, tracker, client, progress=progress, query=search_query)
        result["timings_seconds"]["collection"] += round(perf_counter() - collection_started, 2)
        batch = process_documents(documents, tracker, profile, date.today(), progress)
        for name in ("saved", "unchanged", "dismissed", "rejected"):
            result[name] += batch[name]
        for name, seconds in batch["timings_seconds"].items():
            result["timings_seconds"][name] = round(result["timings_seconds"][name] + seconds, 2)
        result["warnings"].extend(warnings + batch["warnings"])
        result["documents"] += len(documents)
        result["searches"] += 1
        if not (query or "").strip():
            result["next_query_index"] = previous.get("next_query_index", 0) + 1
        result["additional_scrapes"] += scrapes
        result["sources"].append({"name": source.name, "query": search_query, "documents": len(documents),
                                  "saved": batch["saved"], "not_added": batch["rejected"]})
        result["timings_seconds"]["total"] = round(perf_counter() - started, 2)
        tracker.save_refresh_report(result)
    return result
