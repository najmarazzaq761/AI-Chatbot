from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from auth.supabase_auth import get_current_user_id, scope_session
from config import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    ConfigurationError,
    FileProcessingError,
)
from database.pinecone_store import clear_session
from schemas.chat import UploadResponse
from services.rag_service import ingest_file

router = APIRouter()


@router.post("/upload", response_model=UploadResponse)
def upload_document(
    session_id: str = Form(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
) -> UploadResponse:
    """Extract, chunk, embed, and store an uploaded file for the current session."""
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()

    if not filename or ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a PDF, DOCX, PNG, JPG, or JPEG file.",
        )

    file_bytes = file.file.read(MAX_FILE_SIZE_BYTES + 1)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 15 MB size limit.",
        )

    scoped_session_id = scope_session(user_id, session_id)
    try:
        file_id, chunk_count = ingest_file(
            session_id=scoped_session_id,
            filename=filename,
            file_bytes=file_bytes,
        )
    except ConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except (FileProcessingError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to process and index '{filename}': {exc}",
        ) from exc

    return UploadResponse(
        file_id=file_id,
        filename=filename,
        chunks=chunk_count,
        session_id=session_id,
    )


@router.delete("/session/{session_id}")
def delete_session(
    session_id: str,
    user_id: str = Depends(get_current_user_id),
) -> dict[str, str]:
    """Clear all uploaded document vectors for the given chat session."""
    try:
        clear_session(scope_session(user_id, session_id))
    except ConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "cleared", "session_id": session_id}
