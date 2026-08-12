"""
CRUD and routing tests for the custom vocabulary.

Mounts only the vocabulary router against an in-memory SQLite database
rather than importing the whole app — the same "minimal mirror app" shape
``test_audio_failed_generation.py`` uses, and it keeps the test off torch
and the model backends entirely.
"""

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Repo root on sys.path so ``backend`` imports as a package.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from backend.database import Base, get_db
from backend.routes.vocabulary import router as vocabulary_router
from backend.services import vocabulary as vocabulary_service


def _client() -> tuple[TestClient, sessionmaker]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    app = FastAPI()
    app.include_router(vocabulary_router)

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app), session_factory


# ── CRUD ──────────────────────────────────────────────────────────────


def test_list_starts_empty():
    client, _ = _client()
    res = client.get("/vocabulary")
    assert res.status_code == 200
    assert res.json() == []


def test_create_and_list():
    client, _ = _client()
    res = client.post("/vocabulary", json={"spoken": "github", "written": "GitHub"})
    assert res.status_code == 201
    body = res.json()
    assert body["spoken"] == "github"
    assert body["written"] == "GitHub"
    # Defaults the client does not have to send.
    assert body["language"] == "all"
    assert body["enabled"] is True

    assert len(client.get("/vocabulary").json()) == 1


def test_duplicate_spoken_for_same_language_is_rejected():
    client, _ = _client()
    client.post("/vocabulary", json={"spoken": "github", "written": "GitHub"})
    res = client.post("/vocabulary", json={"spoken": "GitHub", "written": "GitHub Inc"})
    # Case-insensitive: "GitHub" collides with the stored "github".
    assert res.status_code == 409


def test_same_spoken_form_allowed_for_a_different_language():
    client, _ = _client()
    assert client.post("/vocabulary", json={"spoken": "point", "written": "Point", "language": "en"}).status_code == 201
    assert client.post("/vocabulary", json={"spoken": "point", "written": "Point", "language": "fr"}).status_code == 201


def test_update_partial_fields():
    client, _ = _client()
    entry_id = client.post("/vocabulary", json={"spoken": "github", "written": "GitHub"}).json()["id"]
    res = client.put(f"/vocabulary/{entry_id}", json={"enabled": False})
    assert res.status_code == 200
    body = res.json()
    assert body["enabled"] is False
    # Untouched fields survive a partial update.
    assert body["written"] == "GitHub"


def test_update_into_a_duplicate_is_rejected():
    client, _ = _client()
    client.post("/vocabulary", json={"spoken": "github", "written": "GitHub"})
    second = client.post("/vocabulary", json={"spoken": "gitlab", "written": "GitLab"}).json()
    res = client.put(f"/vocabulary/{second['id']}", json={"spoken": "github"})
    assert res.status_code == 409


def test_update_missing_entry_is_404():
    client, _ = _client()
    assert client.put("/vocabulary/nope", json={"written": "X"}).status_code == 404


def test_delete_entry():
    client, _ = _client()
    entry_id = client.post("/vocabulary", json={"spoken": "github", "written": "GitHub"}).json()["id"]
    res = client.delete(f"/vocabulary/{entry_id}")
    # A body, not 204 — the frontend's request() helper always parses JSON.
    assert res.status_code == 200
    assert res.json() == {"deleted": entry_id}
    assert client.get("/vocabulary").json() == []


def test_delete_missing_entry_is_404():
    client, _ = _client()
    assert client.delete("/vocabulary/nope").status_code == 404


def test_rejects_empty_spoken_form():
    client, _ = _client()
    assert client.post("/vocabulary", json={"spoken": "", "written": "X"}).status_code == 422


def test_rejects_unknown_language():
    client, _ = _client()
    res = client.post("/vocabulary", json={"spoken": "a", "written": "b", "language": "de"})
    assert res.status_code == 422


# ── the loader the refine path uses ───────────────────────────────────


def test_load_entries_skips_disabled_rows():
    client, session_factory = _client()
    client.post("/vocabulary", json={"spoken": "github", "written": "GitHub"})
    off = client.post("/vocabulary", json={"spoken": "gitlab", "written": "GitLab"}).json()
    client.put(f"/vocabulary/{off['id']}", json={"enabled": False})

    db = session_factory()
    try:
        loaded = vocabulary_service.load_entries(db)
    finally:
        db.close()

    assert [e.spoken for e in loaded] == ["github"]


def test_load_entries_respects_sort_order():
    # Application order is the user's, so later rules can build on earlier
    # ones predictably.
    client, session_factory = _client()
    client.post("/vocabulary", json={"spoken": "b", "written": "B", "sort_order": 200})
    client.post("/vocabulary", json={"spoken": "a", "written": "A", "sort_order": 100})

    db = session_factory()
    try:
        loaded = vocabulary_service.load_entries(db)
    finally:
        db.close()

    assert [e.spoken for e in loaded] == ["a", "b"]
