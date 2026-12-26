import json
import logging
from contextlib import contextmanager
from datetime import date
from threading import Lock
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException
from httpx import RequestError
from ollama import ResponseError
from pydantic import BaseModel, ConfigDict, Field, field_validator

from private_research_assistant import UserFacingError
from private_research_assistant.config import get_firecrawl_api_key
from private_research_assistant.matching import assess_fit, load_profile
from private_research_assistant.models import Opportunity
from private_research_assistant.paths import data_dir
from private_research_assistant.retrieval import AnswerResult, ask_selected
from private_research_assistant.sources import CURATED_SOURCES, get_sources
from private_research_assistant.tracker import APPLICATION_STATUSES, Tracker
from private_research_assistant.workflow import planned_queries, refresh


app = FastAPI()
tracker = Tracker()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/opportunities")
def list_opportunities() -> list[dict[str, str]]:
    rows = tracker.list_adverts()

    opportunities = []

    for row in rows:
        facts = row["facts"]

        opportunities.append({
            "id": row["id"],
            "title": facts["title"],
            "university_or_lab": facts["university_or_lab"],
            "country": facts["country"],
            "deadline": facts["deadline"],
            "url": row["url"]
        })

    return opportunities


class OpportunityDetail(BaseModel):
    id: str
    url: str
    checked_at: str
    availability: str
    title: str
    university_or_lab: str
    country: str
    deadline: str
    funding: str
    eligibility: str
    topic_fit: str
    application_url: str
    evidence_refs: dict[str, list[str]]

def visible_advert(advert_id: str):
    row = tracker.get(advert_id)
    if row is None or row["review"] == "dismissed":
        raise HTTPException(404, "Opportunity not found")
    return row


@app.get("/opportunities/{advert_id}")
def get_opportunity(advert_id: str) -> OpportunityDetail:
    row = visible_advert(advert_id)
    return OpportunityDetail(
        id=row["id"],
        url=row["url"],
        checked_at=row["checked_at"],
        availability=row["availability"],
        **row["facts"]
    )


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_ids: list[str] = Field(
        min_length=1,
        max_length=3
    )

    query: str | None = None

    @field_validator("source_ids")
    @classmethod
    def check_sources(cls, ids):
        if len(set(ids)) != len(ids):
            raise ValueError("Select each source only once")
        get_sources(ids)
        return ids


work_lock = Lock()
state_lock = Lock()
latest_job = {}


def run_refresh(body: RefreshRequest):

    def progress(message):
        with state_lock:
            latest_job.update(
                status="running",
                message=message
            )

    try:
        progress("Starting refresh")

        report = refresh(
            body.source_ids,
            query=body.query,
            progress=progress
        )

        with state_lock:
            latest_job.update(
                status="completed",
                message="Refresh finished",
                report=report
            )

    except Exception:
        logging.exception("Refresh failed")

        with state_lock:
            latest_job.update(
                status="failed",
                message="Refresh interrupted. Check server logs."
            )

    finally:
        work_lock.release()


@app.post("/refresh", status_code=202)
def start_refresh(
    body: RefreshRequest,
    tasks: BackgroundTasks
):
    if not get_firecrawl_api_key():
        raise HTTPException(
            status_code=503,
            detail="Firecrawl is not configured"
        )

    if not work_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Another operation is running"
        )

    job_id = uuid4().hex

    with state_lock:
        latest_job.clear()

        latest_job.update(
            job_id=job_id,
            status="queued",
            message="Waiting to start"
        )

    tasks.add_task(run_refresh, body)

    return {
        "job_id": job_id,
        "status": "queued"
    }


@app.get("/refresh/{job_id}")
def refresh_status(job_id: str):

    with state_lock:

        if latest_job.get("job_id") != job_id:
            raise HTTPException(
                status_code=404,
                detail="Unknown or expired refresh ID"
            )

        return latest_job.copy()


@contextmanager
def exclusive_work():
    """Keep writes and model calls separate from a running refresh."""
    if not work_lock.acquire(blocking=False):
        raise HTTPException(409, "Another operation is running")
    try:
        yield
    finally:
        work_lock.release()


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    advert_ids: list[str] = Field(min_length=1)
    question: str = Field(min_length=1)


@app.post("/ask")
def ask(body: AskRequest) -> AnswerResult:
    with exclusive_work():
        for advert_id in body.advert_ids:
            visible_advert(advert_id)
        try:
            return ask_selected(tracker, body.advert_ids, body.question)
        except UserFacingError as error:
            raise HTTPException(422, str(error)) from error
        except (ConnectionError, TimeoutError, RequestError, ResponseError) as error:
            raise HTTPException(503, "Local model unavailable") from error


class DecisionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    review: str | None = None
    status: str | None = None
    applied_on: date | None = None
    notes: str | None = None


@app.patch("/opportunities/{advert_id}")
def update_opportunity(advert_id: str, body: DecisionUpdate):
    changes = body.model_dump(exclude_unset=True, mode="json")
    if not changes:
        raise HTTPException(422, "Supply at least one change")
    if changes.get("review", "inbox") not in ("inbox", "shortlist", "dismissed"):
        raise HTTPException(422, "Invalid review")
    if changes.get("status", "Not applied") not in APPLICATION_STATUSES:
        raise HTTPException(422, "Invalid application status")
    if "notes" in changes and changes["notes"] is None:
        raise HTTPException(422, "Use an empty string to clear notes")
    if "applied_on" in changes and changes["applied_on"] is None:
        changes["applied_on"] = ""

    with exclusive_work():
        row = visible_advert(advert_id)
        row.update(changes)
        tracker.update_decision(advert_id, row["review"], row["status"], row["applied_on"], row["notes"])
        return {"id": advert_id, "review": row["review"], "status": row["status"]}


@app.get("/dashboard")
def dashboard_rows():
    profile = load_profile()
    rows = []
    for row in tracker.list_adverts():
        opportunity = Opportunity.from_mapping(row["facts"])
        reference = row["assessment"].get("deadline_reference_date", row["first_seen"])
        assessment = assess_fit(
            opportunity, row["chunks"], profile,
            deadline_reference=date.fromisoformat(reference),
        )
        rows.append({
            "id": row["id"], "url": row["url"], "facts": row["facts"],
            "assessment": assessment, "review": row["review"], "status": row["status"],
            "availability": row["availability"], "checked_at": row["checked_at"],
            "version": row["content_hash"],
        })
    return rows


@app.get("/dashboard/{advert_id}")
def dashboard_details(advert_id: str):
    row = visible_advert(advert_id)
    return {
        "chunks": row["chunks"], "notes": row["notes"],
        "applied_on": row["applied_on"], "version": row["content_hash"],
    }


@app.get("/workspace")
def workspace():
    legacy_bytes = sum(
        path.stat().st_size
        for name in ("raw", "processed", "chroma", "outputs")
        for path in (data_dir() / name).rglob("*") if path.is_file()
    )
    return {
        "sources": {s.source_id: s.name for s in CURATED_SOURCES},
        "statuses": APPLICATION_STATUSES,
        "profile": load_profile(), "last_refresh": tracker.last_refresh(),
        "tracker_bytes": tracker.storage_bytes(), "legacy_bytes": legacy_bytes,
    }


@app.post("/preview")
def preview(body: RefreshRequest):
    sources = sorted(get_sources(body.source_ids), key=lambda s: body.source_ids.index(s.source_id))
    return planned_queries(sources, load_profile(), tracker.last_refresh(), body.query)


class AlternateURL(BaseModel):
    url: str


@app.post("/opportunities/{advert_id}/aliases")
def add_alias(advert_id: str, body: AlternateURL):
    with exclusive_work():
        visible_advert(advert_id)
        try:
            tracker.confirm_alias(advert_id, body.url)
            return {"saved": True}
        except (UserFacingError, ValueError) as error:
            raise HTTPException(422, "Check the URL and vacancy selection") from error


@app.post("/cleanup/dismissed")
def cleanup():
    with exclusive_work():
        try:
            return {"removed": tracker.cleanup_dismissed()}
        except UserFacingError as error:
            raise HTTPException(422, str(error)) from error


class ProfileForm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    primary_topics: list[str]
    secondary_topics: list[str]
    biomedical_topics: list[str]
    search_queries: list[str]
    background: str
    cgpa_out_of_10: float | None = Field(ge=0, le=10)


@app.patch("/profile")
def save_profile(body: ProfileForm):
    with exclusive_work():
        profile = load_profile()
        profile.update(body.model_dump())
        path = data_dir() / "profile.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        temp.replace(path)
        return {"saved": True}
