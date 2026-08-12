"""Custom vocabulary endpoints — user-defined replacements for refined text."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from .. import models
from ..database import get_db
from ..services import vocabulary as vocabulary_service

router = APIRouter(prefix="/vocabulary", tags=["vocabulary"])


@router.get("", response_model=list[models.VocabularyEntryResponse])
async def list_vocabulary(db: Session = Depends(get_db)):
    return vocabulary_service.list_entries(db)


@router.post("", response_model=models.VocabularyEntryResponse, status_code=201)
async def create_vocabulary_entry(
    data: models.VocabularyEntryCreate,
    db: Session = Depends(get_db),
):
    # Case-insensitive duplicate check lives in the service; SQLite cannot
    # express it as a unique index.
    if vocabulary_service.find_duplicate(db, data.spoken, data.language):
        raise HTTPException(
            status_code=409,
            detail=f'"{data.spoken}" already has a replacement for this language',
        )
    return vocabulary_service.create_entry(
        db,
        spoken=data.spoken,
        written=data.written,
        language=data.language,
        sort_order=data.sort_order,
    )


@router.put("/{entry_id}", response_model=models.VocabularyEntryResponse)
async def update_vocabulary_entry(
    entry_id: str,
    data: models.VocabularyEntryUpdate,
    db: Session = Depends(get_db),
):
    patch = data.model_dump(exclude_unset=True)

    # Only re-check for duplicates when the identifying pair actually moves.
    if "spoken" in patch or "language" in patch:
        existing = vocabulary_service.get_entry(db, entry_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Vocabulary entry not found")
        spoken = patch.get("spoken", existing.spoken)
        language = patch.get("language", existing.language)
        if vocabulary_service.find_duplicate(db, spoken, language, exclude_id=entry_id):
            raise HTTPException(
                status_code=409,
                detail=f'"{spoken}" already has a replacement for this language',
            )

    row = vocabulary_service.update_entry(db, entry_id, patch)
    if not row:
        raise HTTPException(status_code=404, detail="Vocabulary entry not found")
    return row


@router.delete("/{entry_id}")
async def delete_vocabulary_entry(entry_id: str, db: Session = Depends(get_db)):
    # Returns a body rather than 204 because the frontend's shared
    # ``request()`` helper always calls ``response.json()``.
    if not vocabulary_service.delete_entry(db, entry_id):
        raise HTTPException(status_code=404, detail="Vocabulary entry not found")
    return {"deleted": entry_id}
