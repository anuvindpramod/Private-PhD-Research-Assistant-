"""Local browser entry point: uv run streamlit run app.py."""

import os
from datetime import date

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv(
    "PRA_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


def api_request(method, path, *, timeout=10, stop_on_error=True, **kwargs):
    try:
        response = httpx.request(
            method,
            API_URL + path,
            timeout=timeout,
            **kwargs
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPStatusError as error:
        response = error.response
        message = "Check your input and try again."
        if response.headers.get("content-type", "").startswith("application/json"):
            detail = response.json().get("detail")
            if isinstance(detail, str):
                message = detail
        st.error(f"{method} {path} returned {response.status_code}. {message}")
    except httpx.TimeoutException:
        st.error("FastAPI took too long. Check the saved state before repeating the request.")
    except httpx.RequestError:
        st.error("Could not reach FastAPI. Start the API server and reload this page.")

    if stop_on_error:
        st.stop()
    return None


@st.fragment(run_every=2)
def show_refresh_progress(job_id):
    try:
        response = httpx.get(f"{API_URL}/refresh/{job_id}", timeout=5)
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            st.session_state.pop("refresh_id", None)
            st.session_state["refresh_error"] = "Job expired. Check the last report before refreshing."
            st.rerun()
        st.warning("Could not read job status.")
        return
    except httpx.RequestError:
        st.warning("Waiting for the API to reconnect.")
        return

    job = response.json()
    if job["status"] in ("queued", "running"):
        st.info(job["message"])
        return

    st.session_state.pop("refresh_id", None)
    if job["status"] == "failed":
        st.session_state["refresh_error"] = job["message"]
    st.rerun()


def show_discovery(workspace):
    with st.sidebar:
        st.header("Discovery")
        sources = workspace["sources"]
        selected_sources = st.multiselect(
            "Sources", list(sources), default=list(sources)[:1],
            max_selections=3, format_func=sources.get,
        )
        search_query = st.text_input("Research search terms (optional)", placeholder="PhD multimodal medical imaging")
        st.caption("Leave blank to cycle through your research themes on manual refresh. Enter research terms only; queries go to Firecrawl.")
        body = {"source_ids": selected_sources, "query": search_query}
        if selected_sources:
            with st.expander("Queries for the next refresh", expanded=True):
                queries = api_request("POST", "/preview", json=body)
                for key, query in zip(selected_sources, queries):
                    st.write(f"**{sources[key]}** {query}")
        count = len(selected_sources)
        st.caption(f"Per refresh: {count} searches, up to {count * 5} search results and {count * 3} additional advert scrapes. "
                   "More sources take longer and may use more Firecrawl credits. No automatic retries.")
        job_id = st.session_state.get("refresh_id")
        if st.button("Refresh opportunities", key="refresh", icon=":material/refresh:", type="primary",
                     disabled=not selected_sources or bool(job_id)):
            job = api_request("POST", "/refresh", json=body, stop_on_error=False)
            if job:
                st.session_state["refresh_id"] = job["job_id"]
                st.rerun()
        if job_id:
            st.caption("You can browse while refreshing. Editing and chat resume when it finishes.")
            show_refresh_progress(job_id)
        if "refresh_error" in st.session_state:
            st.error(st.session_state.pop("refresh_error"))
        result = workspace["last_refresh"]
        if result:
            if "saved" in result:
                st.caption(f"Saved {result['saved']} · Unchanged {result['unchanged']} · Not added {result['rejected']}")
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
        st.metric("Tracker data", f"{workspace['tracker_bytes'] / 1024**2:.1f} MB")
        st.caption(f"Historical CLI data: {workspace['legacy_bytes'] / 1024**2:.1f} MB · Untouched")
        if st.button("Clean dismissed evidence", disabled=bool(job_id)):
            result = api_request("POST", "/cleanup/dismissed", timeout=60)
            st.success(f"Removed evidence for {result['removed']} dismissed positions.")
        st.caption("Vector storage may retain allocated disk space after deletion. Shortlisted evidence is retained.")


def show_opportunities():
    rows = api_request("GET", "/dashboard")
    st.caption(f"{len(rows)} tracked positions · {sum(row['review'] == 'shortlist' for row in rows)} shortlisted. "
               "Kept positions move out of Inbox into Shortlist.")
    view = st.radio("View", ["Inbox", "Needs checking", "Shortlist"], horizontal=True, label_visibility="collapsed", key="view")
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
                               alt=f"{view} positions with research fit, funding, deadlines and source links. Select rows to review or ask questions.",
                               key=f"table-{view}-{'-'.join(r['id'] for r in visible)}",
                               disabled=[key for key in table[0] if key != "Select"],
                               column_config={"Select": st.column_config.CheckboxColumn(width="small"),
                                              "Source": st.column_config.LinkColumn(display_text="Open advert")})
        selected_ids = [row["id"] for row, selected in zip(visible, edited["Select"]) if selected]
        keep, dismiss, export = st.columns([1, 1, 2])
        review = None
        disabled = not selected_ids or "refresh_id" in st.session_state
        if keep.button("Keep selected", icon=":material/bookmark_add:", disabled=disabled):
            review = "shortlist"
        if dismiss.button("Dismiss selected", icon=":material/close:", disabled=disabled):
            review = "dismissed"
        if review:
            for key in selected_ids:
                api_request("PATCH", f"/opportunities/{key}", json={"review": review})
            st.rerun()
        export.download_button("Export this view", pd.DataFrame(table).drop(columns="Select").to_csv(index=False),
                               "phd-opportunities.csv", "text/csv", icon=":material/download:")

    return visible_by_id, selected_ids


def show_details(visible_by_id, statuses):
    st.subheader("Opportunity details")
    if visible_by_id:
        detail_id = st.selectbox("Position", list(visible_by_id),
                                format_func=lambda key: visible_by_id[key]["facts"]["title"])
        summary = visible_by_id[detail_id]
        details = api_request("GET", f"/dashboard/{detail_id}")
        if details["version"] != summary["version"]:
            st.warning("Evidence changed. Reload to view the latest version.")
            st.stop()
        row = {**summary, **details}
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
                status = st.selectbox("Application status", statuses, index=statuses.index(row["status"]))
                applied = st.date_input("Date applied", value=date.fromisoformat(row["applied_on"]) if row["applied_on"] else None)
                notes = st.text_area("Personal notes", row["notes"])
                if st.form_submit_button("Save tracking", icon=":material/save:", disabled="refresh_id" in st.session_state):
                    api_request("PATCH", f"/opportunities/{detail_id}", json={
                        "status": status,
                        "applied_on": applied.isoformat() if applied else None,
                        "notes": notes,
                    })
                    st.rerun()
        with st.expander("Confirm another URL for this same vacancy"):
            with st.form(f"alias-{detail_id}"):
                alias = st.text_input("Alternate advert URL")
                confirmed = st.checkbox("I checked that this is the same vacancy")
                if st.form_submit_button("Save alternate URL", disabled="refresh_id" in st.session_state) and confirmed:
                    api_request("POST", f"/opportunities/{detail_id}/aliases", json={"url": alias})
                    st.success("Alternate URL saved.")


def show_chat(visible_by_id, selected_ids):
    st.subheader("Ask about selected positions")
    st.caption(f"{len(selected_ids)} selected · Answers use only selected advert evidence")
    scope = tuple(sorted((key, visible_by_id[key]["version"]) for key in selected_ids))
    if st.session_state.get("chat_scope") != scope:
        st.session_state["chat_scope"] = scope
        st.session_state["messages"] = []
    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.write(message["text"])
            if message.get("sources"):
                with st.expander("Sources supplied to the model"):
                    for item in message["sources"]:
                        st.caption(f"[{item['evidence_id']}] {item['title']}")
                        st.write(item["url"])
                        st.text(item["text"])
    question = st.chat_input("Ask about funding, eligibility or research",
                             disabled=not selected_ids or "refresh_id" in st.session_state)
    if question:
        with st.spinner("Reading selected evidence..."):
            result = api_request("POST", "/ask", timeout=240, json={
                "advert_ids": selected_ids, "question": question,
            })
        st.session_state["messages"].append({"role": "user", "text": question})
        st.session_state["messages"].append({
            "role": "assistant", "text": result["answer"], "sources": result["evidence"],
        })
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
            if st.form_submit_button("Save private profile", icon=":material/save:", disabled="refresh_id" in st.session_state):
                api_request("PATCH", "/profile", json={
                    "primary_topics": [s.strip() for s in primary.splitlines() if s.strip()],
                    "secondary_topics": [s.strip() for s in secondary.splitlines() if s.strip()],
                    "biomedical_topics": [s.strip() for s in biomedical.splitlines() if s.strip()],
                    "search_queries": [s.strip() for s in queries.splitlines() if s.strip()],
                    "background": background, "cgpa_out_of_10": cgpa,
                })
                st.rerun()


def main():
    st.set_page_config(page_title="PhD Research Tracker", page_icon=":material/school:", layout="wide")
    workspace = api_request("GET", "/workspace")
    st.title("PhD Research Tracker")
    st.caption("Private workspace · Manual refresh · Source-backed research")
    show_discovery(workspace)
    visible_by_id, selected_ids = show_opportunities()
    details, chat = st.columns([1, 1], gap="large")
    with details:
        show_details(visible_by_id, workspace["statuses"])
    with chat:
        show_chat(visible_by_id, selected_ids)
    show_profile(workspace["profile"])


if __name__ == "__main__":
    main()
