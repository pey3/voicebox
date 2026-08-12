"""
CRUD for the user's custom vocabulary, plus the loader the refine path uses.

The replacements themselves are applied by
``text_normalization.apply_vocabulary``; this module only owns storage. The
split keeps ``text_normalization`` importable without a database, which is
what lets the eval harness and the unit tests exercise it standalone.
"""

from sqlalchemy.orm import Session

from ..database.models import VocabularyEntry as DBVocabularyEntry
from .text_normalization import VocabEntry


def list_entries(db: Session) -> list[DBVocabularyEntry]:
    """All entries, in the order they will be applied."""
    return db.query(DBVocabularyEntry).order_by(DBVocabularyEntry.sort_order, DBVocabularyEntry.spoken).all()


def load_entries(db: Session) -> list[VocabEntry]:
    """Enabled entries as plain dataclasses for the normalization pass.

    Read fresh on every refine. The table holds tens of rows at most, so a
    single indexed read is invisible next to a Qwen3 forward pass, and
    skipping the cache means there is no invalidation bug to have.
    """
    return [
        VocabEntry(
            spoken=row.spoken,
            written=row.written,
            language=row.language or "all",
            enabled=bool(row.enabled),
        )
        for row in list_entries(db)
        if row.enabled
    ]


def get_entry(db: Session, entry_id: str) -> DBVocabularyEntry | None:
    return db.query(DBVocabularyEntry).filter(DBVocabularyEntry.id == entry_id).first()


def create_entry(db: Session, spoken: str, written: str, language: str, sort_order: int) -> DBVocabularyEntry:
    row = DBVocabularyEntry(
        spoken=spoken.strip(),
        written=written.strip(),
        language=language,
        sort_order=sort_order,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def find_duplicate(db: Session, spoken: str, language: str, exclude_id: str | None = None) -> DBVocabularyEntry | None:
    """Same spoken form for the same language — the route turns this into a 409.

    Enforced here rather than with a UNIQUE constraint because the check is
    case-insensitive, which SQLite cannot express in a plain unique index.
    """
    query = db.query(DBVocabularyEntry).filter(
        DBVocabularyEntry.spoken.ilike(spoken.strip()),
        DBVocabularyEntry.language == language,
    )
    if exclude_id:
        query = query.filter(DBVocabularyEntry.id != exclude_id)
    return query.first()


def update_entry(db: Session, entry_id: str, patch: dict) -> DBVocabularyEntry | None:
    row = db.query(DBVocabularyEntry).filter(DBVocabularyEntry.id == entry_id).first()
    if not row:
        return None

    columns = DBVocabularyEntry.__table__.columns
    for key, value in patch.items():
        col = columns.get(key)
        if col is None or (value is None and not col.nullable):
            continue
        setattr(row, key, value.strip() if isinstance(value, str) else value)

    db.commit()
    db.refresh(row)
    return row


def delete_entry(db: Session, entry_id: str) -> bool:
    row = db.query(DBVocabularyEntry).filter(DBVocabularyEntry.id == entry_id).first()
    if not row:
        return False
    db.delete(row)
    db.commit()
    return True
