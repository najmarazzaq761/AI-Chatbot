import io
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

import pymupdf
from docx import Document as DocxDocument
from groq import Groq
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
from rapidocr import RapidOCR

from config import (
    ALLOWED_EXTENSIONS,
    GEMINI_CHAT_MODEL,
    GROQ_MODEL,
    IMAGE_EXTENSIONS,
    FileProcessingError,
    get_gemini_api_key,
    get_groq_api_key,
)
from database.pinecone_store import (
    ACTIVE_RAG_SESSIONS,
    SESSION_FILES,
    get_vector_store,
    sanitize_session_id,
    session_has_documents,
)
from system_prompt import SYSTEM_PROMPT

_IMAGE_KEYWORDS = (
    "image",
    "photo",
    "picture",
    "pic",
    "screenshot",
    "diagram",
    "chart",
    "ocr",
    "png",
    "jpg",
    "jpeg",
)
_DOCUMENT_KEYWORDS = (
    "pdf",
    "doc",
    "docx",
    "document",
    "report",
    "page",
)

_ESCAPED_SYSTEM_PROMPT = SYSTEM_PROMPT.strip().replace("{", "{{").replace("}", "}}")

RAG_SYSTEM_PROMPT = f"""{_ESCAPED_SYSTEM_PROMPT}

When retrieved document or OCR image context is provided below:
- Use it as your primary source to answer the user's question accurately.
- Mention the source file name (and page number if available) when helpful.
- If the provided context does not contain enough information to answer, say so clearly instead of guessing.

Retrieved context:
{{context}}"""

SCOPED_RAG_SYSTEM_PROMPT = f"""{_ESCAPED_SYSTEM_PROMPT}

A new document or image was uploaded specifically for this question.
- Answer strictly using the retrieved context from the newly uploaded file(s) below.
- Do NOT mix in or rely on content from earlier uploaded files discussed in previous chat messages.
- Mention the source file name (and page number if available) when helpful.
- If the newly uploaded file's context does not contain the answer, say so clearly instead of using older documents.

Retrieved context from newly uploaded file(s):
{{context}}"""


@lru_cache(maxsize=1)
def get_direct_groq_client() -> Groq:
    """Return a cached Groq SDK client for non-RAG standard chat."""
    return Groq(api_key=get_groq_api_key(), timeout=30.0)


@lru_cache(maxsize=1)
def get_ocr_engine() -> RapidOCR:
    """Return a cached RapidOCR instance."""
    return RapidOCR()


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    """Return a cached ChatGroq LLM instance."""
    return ChatGroq(
        model_name=GROQ_MODEL,
        groq_api_key=get_groq_api_key(),
        temperature=0.7,
        max_tokens=2048,
        request_timeout=30.0,
    )


@lru_cache(maxsize=1)
def get_gemini_llm() -> ChatGoogleGenerativeAI:
    """Return a cached Gemini chat model for image-based queries."""
    return ChatGoogleGenerativeAI(
        model=GEMINI_CHAT_MODEL,
        google_api_key=get_gemini_api_key(),
        temperature=0.7,
        max_output_tokens=2048,
        timeout=30.0,
    )


def _ocr_image_bytes(image_bytes: bytes) -> str:
    """Run RapidOCR on image bytes and join recognized lines."""
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise FileProcessingError("Could not decode the uploaded image.") from exc

    result = get_ocr_engine()(image)
    lines = [line.strip() for line in (result.txts or []) if line and line.strip()]
    return "\n".join(lines)


def _extract_pdf_documents(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract text per page from a PDF, falling back to OCR on scanned pages."""
    docs: list[Document] = []
    try:
        pdf = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise FileProcessingError("Could not read the uploaded PDF file.") from exc

    with pdf:
        for page_index, page in enumerate(pdf, start=1):
            text = (page.get_text("text") or "").strip()
            if not text:
                pixmap = page.get_pixmap(dpi=150)
                text = _ocr_image_bytes(pixmap.tobytes("png")).strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_index},
                    )
                )

    return docs


def _extract_docx_documents(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract paragraphs and tables from a DOCX file."""
    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except Exception as exc:
        raise FileProcessingError("Could not read the uploaded DOCX file.") from exc

    parts: list[str] = []
    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    combined = "\n".join(parts).strip()
    if not combined:
        return []
    return [Document(page_content=combined, metadata={"source": filename})]


def _extract_image_documents(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract text from an image file using RapidOCR."""
    text = _ocr_image_bytes(file_bytes).strip()
    if not text:
        return []
    return [
        Document(
            page_content=text,
            metadata={"source": filename, "type": "image_ocr"},
        )
    ]


def extract_documents(file_bytes: bytes, filename: str) -> list[Document]:
    """Extract LangChain Documents from PDF, DOCX, or image bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise FileProcessingError(
            f"Unsupported file type '{ext}'. Allowed: .pdf, .docx, .png, .jpg, .jpeg"
        )

    if ext == ".pdf":
        docs = _extract_pdf_documents(file_bytes, filename)
    elif ext == ".docx":
        docs = _extract_docx_documents(file_bytes, filename)
    else:
        docs = _extract_image_documents(file_bytes, filename)

    if not docs:
        raise FileProcessingError(
            f"No readable text was found in '{filename}'."
        )
    return docs


def _get_file_type(filename: str) -> Literal["image", "document"]:
    """Classify an uploaded filename as 'image' or 'document'."""
    ext = Path(filename).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return "image"
    return "document"


def ingest_file(session_id: str, filename: str, file_bytes: bytes) -> tuple[str, int]:
    """Extract, chunk, embed, and store a file in the session's Pinecone namespace."""
    docs = extract_documents(file_bytes=file_bytes, filename=filename)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise FileProcessingError(f"No text chunks generated from '{filename}'.")

    namespace = sanitize_session_id(session_id)
    file_id = str(uuid.uuid4())
    file_type = _get_file_type(filename)

    for chunk in chunks:
        chunk.metadata["session_id"] = namespace
        chunk.metadata["file_id"] = file_id
        chunk.metadata["file_type"] = file_type

    vector_store = get_vector_store(namespace)
    vector_store.add_documents(chunks)
    ACTIVE_RAG_SESSIONS.add(namespace)
    SESSION_FILES.setdefault(namespace, {})[file_id] = {
        "filename": filename,
        "file_type": file_type,
    }
    return file_id, len(chunks)


def _to_langchain_history(messages: Sequence[dict[str, str]]) -> list[BaseMessage]:
    """Convert raw role/content dicts (excluding the final user turn) to LangChain messages."""
    history: list[BaseMessage] = []
    for msg in messages:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            history.append(AIMessage(content=msg["content"]))
    return history


def _format_docs_and_sources(docs: list[Document]) -> tuple[str, list[str]]:
    """Format retrieved chunks for the prompt and deduplicate human-readable citations."""
    formatted_chunks: list[str] = []
    sources: list[str] = []
    seen_sources: set[str] = set()

    for doc in docs:
        source = str(doc.metadata.get("source", "uploaded file"))
        page = doc.metadata.get("page")
        label = f"{source} (p. {page})" if page is not None else source
        if label not in seen_sources:
            seen_sources.add(label)
            sources.append(label)
        formatted_chunks.append(f"[Source: {label}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_chunks), sources


def _build_chat_chain(system_template: str, *, use_gemini: bool = False):
    """Build a LangChain LCEL chat chain with Groq or Gemini."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ]
    )
    llm = get_gemini_llm() if use_gemini else get_llm()
    return prompt | llm | StrOutputParser()


def _invoke_chat_chain(
    system_template: str,
    variables: dict[str, Any],
    *,
    use_gemini: bool = False,
) -> str:
    """Build and invoke a LangChain LCEL chat chain with Groq or Gemini."""
    chain = _build_chat_chain(system_template, use_gemini=use_gemini)
    return chain.invoke(variables).strip()


def _contains_keyword(text: str, keywords: tuple[str, ...]) -> bool:
    """Check whether any whole word or extension keyword appears in the prompt."""
    lowered = text.lower()
    return any(re.search(rf"\b{re.escape(kw)}\b", lowered) for kw in keywords)


def route_prompt(
    session_id: str,
    prompt_text: str,
    file_ids: Sequence[str] | None = None,
) -> tuple[Literal["text", "document", "image"], dict[str, Any] | None]:
    """Route a prompt using Python conditionals to text/document (Groq) or image (Gemini)."""
    if not session_has_documents(session_id):
        return "text", None

    namespace = sanitize_session_id(session_id)
    session_files = SESSION_FILES.get(namespace, {})
    scoped_file_ids = [fid for fid in (file_ids or []) if fid]

    if scoped_file_ids:
        metadata_filter: dict[str, Any] = {"file_id": {"$in": scoped_file_ids}}
        attached_types = {
            session_files[fid]["file_type"]
            for fid in scoped_file_ids
            if fid in session_files
        }
        if "image" in attached_types:
            return "image", metadata_filter
        if "document" in attached_types:
            return "document", metadata_filter
        return "document", metadata_filter

    has_images = any(info["file_type"] == "image" for info in session_files.values())
    has_documents = any(info["file_type"] == "document" for info in session_files.values())

    lowered_prompt = prompt_text.lower()
    mentions_image_file = any(
        info["file_type"] == "image" and info["filename"].lower() in lowered_prompt
        for info in session_files.values()
    )
    mentions_doc_file = any(
        info["file_type"] == "document" and info["filename"].lower() in lowered_prompt
        for info in session_files.values()
    )

    if has_images and (mentions_image_file or _contains_keyword(prompt_text, _IMAGE_KEYWORDS)):
        return "image", {"file_type": {"$eq": "image"}}

    if has_documents and (mentions_doc_file or _contains_keyword(prompt_text, _DOCUMENT_KEYWORDS)):
        return "document", {"file_type": {"$eq": "document"}}

    if has_images and not has_documents:
        return "image", None

    return "document", None


def _is_image_context(docs: list[Document]) -> bool:
    """Return True if retrieved chunks came from an image (OCR)."""
    if not docs:
        return False
    top_meta = docs[0].metadata
    return top_meta.get("file_type") == "image" or top_meta.get("type") == "image_ocr"


def _prepare_rag_execution(
    session_id: str,
    messages: Sequence[dict[str, str]],
    file_ids: Sequence[str] | None = None,
) -> tuple[str, dict[str, Any], bool, list[str]]:
    """Resolve routing, retrieval, prompt template, and LLM selection for a query."""
    recent_messages = list(messages[-20:])
    latest_question = recent_messages[-1]["content"]
    history = _to_langchain_history(recent_messages[:-1])

    scoped_file_ids = [fid for fid in (file_ids or []) if fid]
    route, metadata_filter = route_prompt(
        session_id=session_id,
        prompt_text=latest_question,
        file_ids=scoped_file_ids,
    )

    if route != "text":
        search_kwargs: dict[str, Any] = {"k": 4}
        if metadata_filter:
            search_kwargs["metadata_filter"] = metadata_filter

        retriever = get_vector_store(session_id).as_retriever(
            search_kwargs=search_kwargs
        )
        retrieved_docs = retriever.invoke(latest_question)

        if retrieved_docs:
            context_text, sources = _format_docs_and_sources(retrieved_docs)
            system_prompt = (
                SCOPED_RAG_SYSTEM_PROMPT if scoped_file_ids else RAG_SYSTEM_PROMPT
            )
            turn_history = [] if scoped_file_ids else history
            use_gemini = route == "image" or _is_image_context(retrieved_docs)
            return (
                system_prompt,
                {
                    "context": context_text,
                    "history": turn_history,
                    "input": latest_question,
                },
                use_gemini,
                sources,
            )

        if scoped_file_ids:
            return (
                SCOPED_RAG_SYSTEM_PROMPT,
                {
                    "context": "No matching text was retrieved from the newly uploaded file.",
                    "history": [],
                    "input": latest_question,
                },
                route == "image",
                [],
            )

    return (
        _ESCAPED_SYSTEM_PROMPT,
        {"history": history, "input": latest_question},
        False,
        [],
    )


def generate_answer(
    session_id: str,
    messages: Sequence[dict[str, str]],
    file_ids: Sequence[str] | None = None,
) -> tuple[str, list[str]]:
    """Route and answer the query via Groq (text/document) or Gemini (image)."""
    system_prompt, variables, use_gemini, sources = _prepare_rag_execution(
        session_id=session_id,
        messages=messages,
        file_ids=file_ids,
    )
    reply = _invoke_chat_chain(
        system_prompt,
        variables,
        use_gemini=use_gemini,
    )
    return reply, sources


def stream_answer(
    session_id: str,
    messages: Sequence[dict[str, str]],
    file_ids: Sequence[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream tokens via LangChain LCEL, then yield final sources."""
    system_prompt, variables, use_gemini, sources = _prepare_rag_execution(
        session_id=session_id,
        messages=messages,
        file_ids=file_ids,
    )
    chain = _build_chat_chain(system_prompt, use_gemini=use_gemini)
    emitted = False
    for chunk in chain.stream(variables):
        if chunk:
            emitted = True
            yield {"type": "token", "content": chunk}

    if not emitted:
        raise RuntimeError("The AI returned an empty response.")

    yield {"type": "done", "sources": sources}
