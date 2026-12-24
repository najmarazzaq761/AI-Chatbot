import json
from typing import Iterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from groq import APIError, RateLimitError

from auth.supabase_auth import get_current_user_id, scope_session
from config import GROQ_MODEL, ConfigurationError
from database.pinecone_store import session_has_documents
from schemas.chat import ChatRequest, ChatResponse
from services.rag_service import (
    generate_answer,
    get_direct_groq_client,
    stream_answer,
)
from system_prompt import SYSTEM_PROMPT

router = APIRouter()


@router.get("/")
def home() -> dict[str, str]:
    """Public health check endpoint."""
    return {"message": "Chatbot backend is running"}


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    user_id: str = Depends(get_current_user_id),
) -> ChatResponse:
    """Answer user queries via standard Groq chat or LangChain RAG if files were uploaded."""
    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message must be from the user.",
        )

    scoped_session_id = (
        scope_session(user_id, request.session_id) if request.session_id else None
    )

    if scoped_session_id and session_has_documents(scoped_session_id):
        try:
            reply, sources = generate_answer(
                session_id=scoped_session_id,
                messages=[message.model_dump() for message in request.messages],
                file_ids=request.file_ids,
            )
            if not reply:
                raise HTTPException(
                    status_code=502,
                    detail="The AI returned an empty response.",
                )
            return ChatResponse(reply=reply, sources=sources)
        except ConfigurationError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except RateLimitError as exc:
            raise HTTPException(
                status_code=429,
                detail="API limit reached. Please try again later.",
            ) from exc
        except APIError as exc:
            raise HTTPException(
                status_code=502,
                detail="Unable to connect to the AI service.",
            ) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Error generating RAG response: {exc}",
            ) from exc

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(message.model_dump() for message in request.messages[-20:])

    try:
        completion = get_direct_groq_client().chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.7,
            max_completion_tokens=2048,
        )

        reply = completion.choices[0].message.content
        if not reply:
            raise HTTPException(
                status_code=502,
                detail="The AI returned an empty response.",
            )

        return ChatResponse(reply=reply)
    except ConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="API limit reached. Please try again later.",
        ) from exc
    except APIError as exc:
        raise HTTPException(
            status_code=502,
            detail="Unable to connect to the AI service.",
        ) from exc


def _sse_event(payload: dict) -> str:
    """Format a dictionary as a single Server-Sent Event frame."""
    return f"data: {json.dumps(payload)}\n\n"


@router.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    user_id: str = Depends(get_current_user_id),
) -> StreamingResponse:
    """Stream AI responses over Server-Sent Events (SSE)."""
    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message must be from the user.",
        )

    scoped_session_id = (
        scope_session(user_id, request.session_id) if request.session_id else None
    )
    use_rag = bool(scoped_session_id and session_has_documents(scoped_session_id))
    serialized_messages = [message.model_dump() for message in request.messages]

    def event_generator() -> Iterator[str]:
        try:
            if use_rag and scoped_session_id:
                for event in stream_answer(
                    session_id=scoped_session_id,
                    messages=serialized_messages,
                    file_ids=request.file_ids,
                ):
                    yield _sse_event(event)
                return

            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            messages.extend(serialized_messages[-20:])

            stream = get_direct_groq_client().chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=0.7,
                max_completion_tokens=2048,
                stream=True,
            )

            emitted = False
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    emitted = True
                    yield _sse_event({"type": "token", "content": delta})

            if not emitted:
                yield _sse_event(
                    {"type": "error", "detail": "The AI returned an empty response."}
                )
                return

            yield _sse_event({"type": "done", "sources": []})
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
                {"type": "error", "detail": f"Error generating response: {exc}"}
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
