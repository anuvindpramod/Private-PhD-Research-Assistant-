"""Local browser entry point: uv run streamlit run app.py."""

import json
from datetime import date

import pandas as pd
import streamlit as st
from httpx import RequestError
from ollama import ResponseError

from private_research_assistant import UserFacingError
from private_research_assistant.matching import assess_fit, load_profile
from private_research_assistant.models import Opportunity
from private_research_assistant.paths import data_dir
from private_research_assistant.retrieval import ask_selected
from private_research_assistant.sources import CURATED_SOURCES
from private_research_assistant.tracker import APPLICATION_STATUSES, Tracker
from private_research_assistant.workflow import planned_queries, refresh


def show_discovery(tracker, profile):
    with st.sidebar:
        st.header("Discovery")
        selected_sources = st.multiselect("Sources", CURATED_SOURCES, default=[CURATED_SOURCES[0]],
                                          max_selections=3, format_func=lambda item: item.name)
        search_query = st.text_input("Research search terms (optional)", placeholder="PhD multimodal medical imaging")
        st.caption("Leave blank to cycle through your research themes on manual refresh. Enter research terms only; queries go to Firecrawl.")
        with st.expander("Queries for the next refresh", expanded=True):
            for source, planned in zip(selected_sources, planned_queries(selected_sources, profile, tracker.last_refresh(), search_query)):
                st.write(f"**{source.name}:** {planned}")
        count = len(selected_sources)
        st.caption(f"Per refresh: {count} searches, up to {count * 5} search results and {count * 3} additional advert scrapes. "
                   "More sources take longer and may use more Firecrawl credits. No automatic retries.")
        if st.button("Refresh opportunities", icon=":material/refresh:", type="primary", disabled=not selected_sources):
            with st.status("Refreshing opportunities", expanded=True) as status:
                try:
                    result = refresh([source.source_id for source in selected_sources], progress=st.write, query=search_query)
                except (UserFacingError, ConnectionError, TimeoutError, RequestError, ResponseError) as error:
                    status.update(label="Refresh incomplete; saved decisions are preserved", state="error")
                    st.error(str(error))
                else:
                    status.update(label=f"Saved {result['saved']} · Unchanged {result['unchanged']} · Not added {result['rejected']}", state="complete")
                    st.rerun()
        last_refresh = tracker.last_refresh()
        if last_refresh:
            result = last_refresh
            st.caption(f"Last refresh: {result['checked_at']} · {result['documents']} advert pages")
            if timings := result.get("timings_seconds"):
                st.caption(f"Collection {timings['collection']:.1f}s · Extraction {timings['extraction']:.1f}s · "
                           f"Indexing {timings['indexing']:.1f}s · Total {timings['total']:.1f}s")
            skipped = sum(item.get("count", 0) for item in result["warnings"] if item["kind"] == "scrape_budget_reached")
            if skipped:
                st.info(f"{skipped} candidate links were not visited because the scrape limit was reached. "
                        "This is a limited search, not all available positions.")
            with st.expander("Search coverage and extraction notes"):
                for item in result.get("sources", []):
                    st.write(f"**{item['name']}** · {item['documents']} pages · {item['saved']} saved · {item['not_added']} not added")
                    st.caption(item["query"])
                reasons = {
                    "unsupported_title": "The title could not be supported by a source excerpt",
                    "not_a_phd_advert": "No explicit doctoral opportunity label was found",
                    "non_phd_role": "The title names another role, such as a postdoc",
                    "multiple_adverts_use_detail_page": "The page was interpreted as several adverts",
                    "inactive_or_unparseable_deadline": "The deadline is past, conflicting or cannot be read",
                    "invalid_json": "The model's output could not be read",
                    "closed": "The advert says applications are closed",
                    "excluded": "The advert states an incompatibility with your criteria",
                    "missing_page_text": "The page returned no usable text",
                    "no_search_results": "The search returned no results",
                    "qualification_used_as_funding": "The model gave a qualification as funding; funding was set to unknown",
                }
                for item in result["warnings"]:
                    if item["kind"] in reasons:
                        st.write(reasons[item["kind"]])
                        if item.get("url"):
                            st.link_button(item.get("title") or "Review source", item["url"])
                st.caption("Not added does not always mean unsuitable: extraction can fail. Source links are available for manual review.")
            with st.expander("Refresh report"):
                st.json(result)
        st.divider()
        st.header("Storage")
        st.metric("Tracker data", f"{tracker.storage_bytes() / 1024**2:.1f} MB")
        legacy = sum(path.stat().st_size for name in ("raw", "processed", "chroma", "outputs")
                     for path in (data_dir() / name).rglob("*") if path.is_file())
        st.caption(f"Historical CLI data: {legacy / 1024**2:.1f} MB · Untouched")
        if st.button("Clean dismissed evidence", icon=":material/delete_sweep:"):
            count = tracker.cleanup_dismissed()
            st.success(f"Removed evidence for {count} dismissed positions. Suppression records retained.")
        st.caption("Vector storage may retain allocated disk space after deletion. Shortlisted evidence is retained.")


def show_opportunities(tracker, profile):
    rows = tracker.list_adverts()
    for row in rows:
        opportunity = Opportunity.from_mapping(row["facts"])
        saved_reference = row["assessment"].get("deadline_reference_date", row["first_seen"])
        row["assessment"] = assess_fit(opportunity, row["chunks"], profile,
                                       deadline_reference=date.fromisoformat(saved_reference))
    st.caption(f"{len(rows)} tracked positions · {sum(row['review'] == 'shortlist' for row in rows)} shortlisted. "
               "Kept positions move out of Inbox into Shortlist.")
    view = st.radio("View", ["Inbox", "Needs checking", "Shortlist"], horizontal=True, label_visibility="collapsed")
    visible = []
    for row in rows:
        shortlisted = row["review"] == "shortlist"
        expired = not row["assessment"]["deadline_active"]
        excluded = bool(row["assessment"]["exclusions"])
        if view == "Shortlist" and shortlisted:
            visible.append(row)
        elif view != "Shortlist" and not shortlisted and not excluded and not expired:
            if row["availability"] != "closed" and (view == "Inbox" or row["assessment"]["needs_checking"]):
                visible.append(row)

    st.subheader(f"{view} · {len(visible)}")
    visible.sort(key=lambda row: (row["assessment"]["research_rank"],
                                  bool(row["assessment"]["method_development_signals"])), reverse=True)
    visible_by_id = {row["id"]: row for row in visible}
    selected_ids = []
    if not visible:
        st.info("No opportunities in this view.")
    else:
        table = []
        for row in visible:
            opportunity = row["facts"]
            assessment = row["assessment"]
            table.append({
                "Select": False, "Title": opportunity["title"],
                "Institution": opportunity["university_or_lab"], "Country": opportunity["country"],
                "Research fit": assessment["priority"], "Funding": assessment["funding"],
                "Eligibility": assessment["eligibility"], "Deadline": opportunity["deadline"],
                "Status": row["status"], "Checked": row["checked_at"], "Source": row["url"],
            })
        edited = st.data_editor(pd.DataFrame(table), hide_index=True, width="stretch",
                               key=f"table-{view}-{'-'.join(r['id'] for r in visible)}",
                               disabled=[key for key in table[0] if key != "Select"],
                               column_config={"Select": st.column_config.CheckboxColumn(width="small"),
                                              "Source": st.column_config.LinkColumn(display_text="Open advert")})
        selected_ids = [row["id"] for row, selected in zip(visible, edited["Select"]) if selected]
        keep, dismiss, export = st.columns([1, 1, 2])
        review = None
        if keep.button("Keep selected", icon=":material/bookmark_add:", disabled=not selected_ids):
            review = "shortlist"
        if dismiss.button("Dismiss selected", icon=":material/close:", disabled=not selected_ids):
            review = "dismissed"
        if review:
            for key in selected_ids:
                row = tracker.get(key)
                tracker.update_decision(key, review, row["status"], row["applied_on"], row["notes"])
            st.rerun()
        export.download_button("Export this view", pd.DataFrame(table).drop(columns="Select").to_csv(index=False),
                               "phd-opportunities.csv", "text/csv", icon=":material/download:")

    return visible_by_id, selected_ids


def show_details(tracker, visible_by_id):
    st.subheader("Opportunity details")
    if visible_by_id:
        detail_id = st.selectbox("Position", list(visible_by_id),
                                format_func=lambda key: visible_by_id[key]["facts"]["title"])
        row = visible_by_id[detail_id]
        st.write(row["facts"]["university_or_lab"])
        st.link_button("Official advert / source page", row["url"], icon=":material/open_in_new:")
        st.caption(f"Evidence snapshot checked {row['checked_at']} · {row['availability']}")
        if not row["assessment"]["deadline_active"]:
            st.warning("Deadline has passed or cannot be parsed. Retained for your records.")
        assessment = row["assessment"]
        if assessment["deadline_date"]:
            st.caption(f"Interpreted deadline: {assessment['deadline_date']} · "
                       f"year reference: {assessment['deadline_reference_date']}")
        st.write("**Research matches:** " + (", ".join(assessment["matched_topics"]) or "Not established"))
        st.write("**Biomedical context:** " + (", ".join(assessment["biomedical_matches"]) or "Not established"))
        st.write("**Method-development wording:** " + (", ".join(assessment["method_development_signals"]) or "Not established"))
        st.caption(assessment["fit_basis"])
        for issue in assessment["exclusions"]:
            st.error(issue)
        with st.expander("Requirements to verify", expanded=True):
            for question in assessment["questions"]:
                st.write(f"- {question}")
            if not assessment["questions"]:
                st.write("No specific missing-information flags. Admission and funding eligibility still need personal verification.")
            st.write("**General application reminders:**")
            for reminder in assessment["reminders"]:
                st.write(f"- {reminder}")
            st.write("**Advert eligibility:**", row["facts"]["eligibility"])
            st.write("**Advert funding:**", row["facts"]["funding"])
        with st.expander("Field citations and source passages"):
            st.json(row["facts"])
            for chunk in row["chunks"]:
                st.caption(chunk["evidence_id"])
                st.text(chunk["text"])
        if row["review"] == "shortlist":
            with st.form(f"decision-{detail_id}"):
                status = st.selectbox("Application status", APPLICATION_STATUSES,
                                      index=APPLICATION_STATUSES.index(row["status"]))
                applied = st.date_input("Date applied", value=date.fromisoformat(row["applied_on"]) if row["applied_on"] else None)
                notes = st.text_area("Personal notes", row["notes"])
                if st.form_submit_button("Save tracking", icon=":material/save:"):
                    tracker.update_decision(detail_id, "shortlist", status, applied.isoformat() if applied else "", notes)
                    st.rerun()
        with st.expander("Confirm another URL for this same vacancy"):
            with st.form(f"alias-{detail_id}"):
                alias = st.text_input("Alternate advert URL")
                confirmed = st.checkbox("I checked that this is the same vacancy")
                if st.form_submit_button("Save alternate URL") and confirmed:
                    try:
                        tracker.confirm_alias(detail_id, alias)
                    except UserFacingError as error:
                        st.error(str(error))
                    else:
                        st.success("Alternate URL saved.")


def show_chat(tracker, selected_ids):
    st.subheader("Ask about selected positions")
    st.caption(f"{len(selected_ids)} selected · Answers use only selected advert evidence")
    scope = tuple(sorted(selected_ids))
    if st.session_state.get("chat_scope") != scope:
        st.session_state["chat_scope"] = scope
        st.session_state["messages"] = []
    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.write(message["text"])
            if message.get("sources"):
                with st.expander("Sources supplied to the model"):
                    for item in message["sources"]:
                        st.caption(f"[{item.evidence_id}] {item.title}")
                        st.write(item.url)
                        st.text(item.text)
    question = st.chat_input("Ask about funding, eligibility or research", disabled=not selected_ids)
    if question:
        st.session_state["messages"].append({"role": "user", "text": question})
        with st.spinner("Reading selected evidence..."):
            try:
                result = ask_selected(tracker, selected_ids, question)
            except (UserFacingError, ConnectionError, TimeoutError, RequestError, ResponseError) as error:
                st.error(str(error))
            else:
                st.session_state["messages"].append({"role": "assistant", "text": result.answer,
                                                      "sources": result.evidence})
                st.rerun()
    st.caption("Citation IDs are checked, not factual correctness. Each question is answered independently.")


def show_profile(profile):
    with st.expander("Private research profile"):
        with st.form("profile"):
            primary = st.text_area("Core method phrases (one per line)", "\n".join(profile["primary_topics"]))
            secondary = st.text_area("Related ML phrases (one per line)", "\n".join(profile["secondary_topics"]))
            biomedical = st.text_area("Biomedical context phrases (one per line)", "\n".join(profile["biomedical_topics"]))
            queries = st.text_area("Research search queries (one per line)", "\n".join(profile["search_queries"]))
            background = st.text_area("Background and selection criteria (local only)", profile["background"], height=220)
            cgpa = st.number_input("CGPA on a /10 scale (optional)", min_value=0.0, max_value=10.0,
                                   value=profile.get("cgpa_out_of_10"), step=0.1)
            st.caption("Method and biomedical phrases drive local ranking. Search queries go to Firecrawl; background, grades and citizenship stay local.")
            if st.form_submit_button("Save private profile", icon=":material/save:"):
                profile.update(primary_topics=[term.strip() for term in primary.splitlines() if term.strip()],
                               secondary_topics=[term.strip() for term in secondary.splitlines() if term.strip()],
                               biomedical_topics=[term.strip() for term in biomedical.splitlines() if term.strip()],
                               search_queries=[term.strip() for term in queries.splitlines() if term.strip()],
                               background=background, cgpa_out_of_10=cgpa)
                (data_dir() / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
                st.success("Saved locally; excluded from Git.")


def main():
    st.set_page_config(page_title="PhD Research Tracker", page_icon=":material/school:", layout="wide")
    tracker = Tracker()
    profile = load_profile()
    st.title("PhD Research Tracker")
    st.caption("Private workspace · Manual refresh · Source-backed research")
    show_discovery(tracker, profile)
    visible_by_id, selected_ids = show_opportunities(tracker, profile)
    details, chat = st.columns([1, 1], gap="large")
    with details:
        show_details(tracker, visible_by_id)
    with chat:
        show_chat(tracker, selected_ids)
    show_profile(profile)


if __name__ == "__main__":
    main()
