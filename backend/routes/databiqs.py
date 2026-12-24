import json
from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from groq import APIError, RateLimitError

from auth.supabase_auth import get_current_user_id
from config import ConfigurationError
from schemas.chat import ChatRequest
from services.databiqs_service import ingest_databiqs, stream_databiqs_answer

router = APIRouter(prefix="/databiqs", tags=["databiqs"])


def _sse_event(payload: dict) -> str:
    """Format a dictionary as a single Server-Sent Event frame."""
    return f"data: {json.dumps(payload)}\n\n"


@router.post("/ingest")
def ingest_databiqs_website(
    _user_id: str = Depends(get_current_user_id),
) -> dict:
    """Scrape databiqs.com and index its pages into PINECONE_INDEX_NAME2."""
    try:
        return ingest_databiqs(clear_existing=True)
    except ConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to ingest Databiqs website: {exc}",
        ) from exc


@router.post("/chat/stream")
def databiqs_chat_stream(
    request: ChatRequest,
    _user_id: str = Depends(get_current_user_id),
) -> StreamingResponse:
    """Stream Databiqs RAG responses over Server-Sent Events (SSE)."""
    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message must be from the user.",
        )

    serialized_messages = [message.model_dump() for message in request.messages]

    def event_generator() -> Iterator[str]:
        try:
            for event in stream_databiqs_answer(messages=serialized_messages):
                yield _sse_event(event)
        except ConfigurationError as exc:
            yield _sse_event({"type": "error", "detail": str(exc)})
        except RateLimitError:
            yield _sse_event(
                {"type": "error", "detail": "API limit reached. Please try again later."}
            )
        except APIError:
            yield _sse_event(
                {"type": "error", "detail": "Unable to connect to the AI service."}
            )
        except Exception as exc:
            yield _sse_event(
                {"type": "error", "detail": f"Error generating Databiqs response: {exc}"}
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
