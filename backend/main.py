import json
import os
from pathlib import Path
from typing import Iterator, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from groq import APIError, Groq, RateLimitError
from pydantic import BaseModel, Field

try:
    from system_prompt import SYSTEM_PROMPT
    from rag_pipeline import (
        ALLOWED_EXTENSIONS,
        MAX_FILE_SIZE_BYTES,
        ConfigurationError,
        FileProcessingError,
        clear_session,
        generate_answer,
        ingest_file,
        session_has_documents,
        stream_answer,
    )
except ImportError:
    from .system_prompt import SYSTEM_PROMPT
    from .rag_pipeline import (
        ALLOWED_EXTENSIONS,
        MAX_FILE_SIZE_BYTES,
        ConfigurationError,
        FileProcessingError,
        clear_session,
        generate_answer,
        ingest_file,
        session_has_documents,
        stream_answer,
    )

# Load environment variables from backend/.env (and fallback to current working dir)
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing")

# Initialize Groq for standard chat
client = Groq(api_key=api_key, timeout=30.0)

# Create FastAPI application
app = FastAPI(title="AI Chatbot")

# Allow the Next.js frontend to access the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ai-chatbot-ecru-three-19.vercel.app",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"https://ai-chatbot.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    file_ids: list[str] | None = Field(default=None)


class ChatResponse(BaseModel):
    reply: str
    sources: list[str] = Field(default_factory=list)


class UploadResponse(BaseModel):
    file_id: str
    filename: str
    chunks: int
    session_id: str


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "Chatbot backend is running"}


@app.post("/upload", response_model=UploadResponse)
def upload_document(
    session_id: str = Form(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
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

    try:
        file_id, chunk_count = ingest_file(
            session_id=session_id,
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


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer user queries via standard Groq chat or LangChain RAG if files were uploaded."""
    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message must be from the user.",
        )

    # Use the LangChain + Pinecone RAG pipeline only when this session has uploaded files.
    if request.session_id and session_has_documents(request.session_id):
        try:
            reply, sources = generate_answer(
                session_id=request.session_id,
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

    # Standard chat flow (unchanged behavior when no files are uploaded).
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(message.model_dump() for message in request.messages[-20:])

    try:
        completion = client.chat.completions.create(
            model=model,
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


@app.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Stream AI responses over Server-Sent Events (SSE)."""
    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message must be from the user.",
        )

    use_rag = bool(request.session_id and session_has_documents(request.session_id))
    serialized_messages = [message.model_dump() for message in request.messages]

    def event_generator() -> Iterator[str]:
        try:
            if use_rag and request.session_id:
                for event in stream_answer(
                    session_id=request.session_id,
                    messages=serialized_messages,
                    file_ids=request.file_ids,
                ):
                    yield _sse_event(event)
                return

            # Standard Groq streaming chat flow when no files are uploaded.
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            messages.extend(serialized_messages[-20:])

            stream = client.chat.completions.create(
                model=model,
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


@app.delete("/session/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    """Clear all uploaded document vectors for the given chat session."""
    try:
        clear_session(session_id)
    except ConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"status": "cleared", "session_id": session_id}
