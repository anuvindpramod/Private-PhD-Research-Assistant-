from fastapi import FastAPI, HTTPException
from private_research_assistant.tracker import Tracker
from pydantic import Field, BaseModel
import logging
from threading import Lock
from uuid import uuid4
from private_research_assistant.config import get_firecrawl_api_key
from private_research_assistant.sources import get_sources
from private_research_assistant.tracker import Tracker
from private_research_assistant.workflow import refresh


app=FastAPI()

@app.get("/health")
def health_check():
    return {"status":"ok"}

tracker=Tracker()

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

@app.get("/opportunities/{advert_id}")
def get_opportunity(advert_id: str) -> OpportunityDetail:

    row = tracker.get(advert_id)

    if row is None or row["review"] == "dismissed":
        raise HTTPException(
            status_code=404,
            detail="Opportunity not found"
        )

    return OpportunityDetail(
        id=row["id"],
        url=row["url"],
        checked_at=row["checked_at"],
        availability=row["availability"],
        **row["facts"]
    )