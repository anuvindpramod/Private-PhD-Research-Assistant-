"""Persistent advert facts and user decisions, separate from historical CLI runs."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import date
from urllib.parse import parse_qsl, quote_plus, urlencode, urlsplit, urlunsplit

from . import UserFacingError
from .config import create_embed_model, normalized_model_name, runtime_config_from_env
from .paths import data_dir


APPLICATION_STATUSES = ("Not applied", "Preparing", "Applied", "Interview", "Rejected", "Offer")


def normalize_url(url):
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
        raise UserFacingError("An advert must have a public HTTP or HTTPS URL.")
    query = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
             if not key.lower().startswith("utm_") and key.lower() not in ("fbclid", "gclid")]
    query = "&".join(urlencode({key: value}) if value else quote_plus(key) for key, value in sorted(query))
    return urlunsplit(("https", parts.netloc.lower().removeprefix("www."),
                       parts.path.rstrip("/"), query, ""))


def _decode_advert(row):
    """Read the JSON fields stored in one SQLite row."""
    advert = dict(row)
    for name in ("facts", "assessment", "chunks"):
        advert[name] = json.loads(advert[name])
    return advert


class Tracker:
    def __init__(self, base_dir=None):
        self.base_dir = base_dir
        self.directory = data_dir(base_dir) / "tracker"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "tracker.sqlite3"
        with closing(self.connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS adverts (
                    id TEXT PRIMARY KEY, url TEXT UNIQUE NOT NULL,
                    content_hash TEXT NOT NULL, facts TEXT NOT NULL,
                    assessment TEXT NOT NULL, chunks TEXT NOT NULL,
                    first_seen TEXT NOT NULL, checked_at TEXT NOT NULL,
                    review TEXT NOT NULL DEFAULT 'inbox',
                    status TEXT NOT NULL DEFAULT 'Not applied',
                    applied_on TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
                    availability TEXT NOT NULL DEFAULT 'snapshot'
                );
                CREATE TABLE IF NOT EXISTS urls (
                    url TEXT PRIMARY KEY, advert_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dismissed (
                    id TEXT PRIMARY KEY, dismissed_on TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def identity(self, url):
        url = normalize_url(url)
        with closing(self.connect()) as db:
            alias = db.execute("SELECT advert_id FROM urls WHERE url=?", (url,)).fetchone()
        return alias[0] if alias else hashlib.sha256(url.encode()).hexdigest()[:24]

    def is_dismissed(self, advert_id):
        with closing(self.connect()) as db:
            return db.execute("SELECT 1 FROM dismissed WHERE id=?", (advert_id,)).fetchone() is not None

    def get(self, advert_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM adverts WHERE id=?", (advert_id,)).fetchone()
        if row is None:
            return None
        return _decode_advert(row)

    def list_adverts(self):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT * FROM adverts WHERE review != 'dismissed' ORDER BY first_seen DESC, id").fetchall()
        return [_decode_advert(row) for row in rows]

    def save(self, url, content_hash, opportunity, assessment, chunks, checked_at):
        """Upsert facts only; the user's review, notes and status are never replaced."""
        advert_id = self.identity(url)
        if self.is_dismissed(advert_id):
            return False
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO adverts(id,url,content_hash,facts,assessment,chunks,first_seen,checked_at)
                VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET content_hash=excluded.content_hash,
                    facts=excluded.facts, assessment=excluded.assessment, chunks=excluded.chunks,
                    checked_at=excluded.checked_at, availability='snapshot'
            """, (advert_id, normalize_url(url), content_hash, json.dumps(opportunity.to_dict()),
                  json.dumps(assessment), json.dumps(chunks), checked_at, checked_at))
            db.execute("INSERT OR IGNORE INTO urls VALUES(?,?)", (normalize_url(url), advert_id))
        return True

    def update_decision(self, advert_id, review, status="Not applied", applied_on="", notes=""):
        if review not in ("inbox", "shortlist", "dismissed") or status not in APPLICATION_STATUSES:
            raise UserFacingError("Unknown review or application status.")
        if applied_on:
            date.fromisoformat(applied_on)
        with closing(self.connect()) as db, db:
            cursor = db.execute("UPDATE adverts SET review=?,status=?,applied_on=?,notes=? WHERE id=?",
                                (review, status, applied_on, notes, advert_id))
            if cursor.rowcount != 1:
                raise UserFacingError("This opportunity is no longer in the tracker.")
            if review == "dismissed":
                db.execute("INSERT OR IGNORE INTO dismissed VALUES(?,?)", (advert_id, date.today().isoformat()))

    def mark_availability(self, advert_id, availability, checked_at):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE adverts SET availability=?,checked_at=? WHERE id=?",
                       (availability, checked_at, advert_id))

    def confirm_alias(self, advert_id, url):
        if not self.get(advert_id):
            raise UserFacingError("Select an existing opportunity first.")
        other = self.identity(url)
        if other != advert_id and (self.get(other) or self.is_dismissed(other)):
            raise UserFacingError("That URL already belongs to another tracked or dismissed opportunity.")
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO urls VALUES(?,?)", (normalize_url(url), advert_id))

    def collection(self):
        import chromadb

        config = runtime_config_from_env(self.base_dir)
        model = normalized_model_name(config.embed_model)
        with closing(self.connect()) as db, db:
            old = db.execute("SELECT value FROM settings WHERE key='embed_model'").fetchone()
            if old and old[0] != model:
                raise UserFacingError("Tracker embeddings use a different model. Restore the previous model setting.")
            db.execute("INSERT OR IGNORE INTO settings VALUES('embed_model',?)", (model,))
        client = chromadb.PersistentClient(path=str(self.directory / "vectors"))
        return client.get_or_create_collection("phd_tracker", metadata={"hnsw:space": "cosine"})

    def index_chunks(self, advert_id, chunks):
        """Stage new vectors before replacing facts; unchanged chunk IDs cost no embeddings."""
        collection = self.collection()
        existing = set(collection.get(ids=[c["evidence_id"] for c in chunks])["ids"])
        missing = [c for c in chunks if c["evidence_id"] not in existing]
        if not missing:
            return
        previous = collection.get(where={"advert_id": advert_id}, include=["documents", "embeddings"])
        cached = dict(zip(previous["documents"], previous["embeddings"]))
        new_text = list(dict.fromkeys(c["text"] for c in missing if c["text"] not in cached))
        if new_text:
            model = create_embed_model(runtime_config_from_env(self.base_dir))
            cached.update(zip(new_text, model.get_text_embedding_batch(new_text)))
        vectors = [cached[c["text"]] for c in missing]
        collection.upsert(ids=[c["evidence_id"] for c in missing], embeddings=vectors,
                          documents=[c["text"] for c in missing],
                          metadatas=[{"advert_id": advert_id} for c in missing])

    def prune_vectors(self, advert_id):
        row = self.get(advert_id)
        keep = {c["evidence_id"] for c in row["chunks"]} if row else set()
        collection = self.collection()
        ids = collection.get(where={"advert_id": advert_id})["ids"]
        stale = [key for key in ids if key not in keep]
        if stale:
            collection.delete(ids=stale)

    def cleanup_dismissed(self):
        with closing(self.connect()) as db:
            ids = [row[0] for row in db.execute("SELECT id FROM adverts WHERE review='dismissed'")]
        if not ids:
            return 0
        collection = self.collection()
        for advert_id in ids:
            collection.delete(where={"advert_id": advert_id})
            with closing(self.connect()) as db, db:
                db.execute("DELETE FROM adverts WHERE id=?", (advert_id,))
        with closing(self.connect()) as db:
            db.execute("VACUUM")
        return len(ids)

    def retrieve(self, advert_ids, question, per_advert=3):
        if not advert_ids:
            raise UserFacingError("Select at least one opportunity before asking a question.")
        collection = self.collection()
        model = create_embed_model(runtime_config_from_env(self.base_dir))
        vector = model.get_query_embedding(question)
        evidence = []
        for advert_id in dict.fromkeys(advert_ids):
            row = self.get(advert_id)
            if not row or row["review"] == "dismissed":
                continue
            chunks = {c["evidence_id"]: c for c in row["chunks"]}
            if not chunks:
                continue
            # Restrict before ranking; never retrieve unrelated adverts and filter afterward.
            result = collection.query(query_embeddings=[vector], ids=list(chunks),
                                      n_results=min(per_advert, len(chunks)))
            for key, distance in zip(result["ids"][0], result["distances"][0]):
                evidence.append({**chunks[key], "score": 1 - distance,
                                 "checked_at": row["checked_at"], "availability": row["availability"]})
        return evidence

    def storage_bytes(self):
        return sum(path.stat().st_size for path in self.directory.rglob("*") if path.is_file())

    def save_refresh_report(self, report):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO settings VALUES('last_refresh',?)", (json.dumps(report),))

    def last_refresh(self):
        with closing(self.connect()) as db:
            row = db.execute("SELECT value FROM settings WHERE key='last_refresh'").fetchone()
        return json.loads(row[0]) if row else None
