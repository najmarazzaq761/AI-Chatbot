import io
import os
import re
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator, Literal, Sequence

import pymupdf
from docx import Document as DocxDocument
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import VectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import NotFoundException
from rapidocr import RapidOCR

try:
    from system_prompt import SYSTEM_PROMPT
except ImportError:
    from .system_prompt import SYSTEM_PROMPT

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".png", ".jpg", ".jpeg"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2-preview"
)
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "chatbot-rag")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
DEFAULT_EMBEDDING_DIMENSION = int(os.getenv("PINECONE_DIMENSION", "768"))

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DOCUMENT_EXTENSIONS = {".pdf", ".docx"}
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
_ACTIVE_RAG_SESSIONS: set[str] = set()
_SESSION_FILES: dict[str, dict[str, dict[str, str]]] = {}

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


class ConfigurationError(RuntimeError):
    """Raised when a required API key or service configuration is missing."""


class FileProcessingError(ValueError):
    """Raised when an uploaded file cannot be parsed or contains no readable text."""


def sanitize_session_id(session_id: str) -> str:
    """Normalize a session ID into a safe Pinecone namespace string."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "-", session_id.strip())
    if not cleaned:
        raise ValueError("session_id must not be empty")
    return cleaned[:128]


@lru_cache(maxsize=1)
def get_ocr_engine() -> RapidOCR:
    """Return a cached RapidOCR instance."""
    return RapidOCR()


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    """Return a cached ChatGroq LLM instance."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ConfigurationError("GROQ_API_KEY is missing in environment variables.")
    return ChatGroq(
        model_name=GROQ_MODEL,
        groq_api_key=groq_api_key,
        temperature=0.7,
        max_tokens=2048,
        request_timeout=30.0,
    )


@lru_cache(maxsize=1)
def get_gemini_llm() -> ChatGoogleGenerativeAI:
    """Return a cached Gemini chat model for image-based queries."""
    gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not gemini_api_key:
        raise ConfigurationError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is missing in environment variables."
        )
    return ChatGoogleGenerativeAI(
        model=GEMINI_CHAT_MODEL,
        google_api_key=gemini_api_key,
        temperature=0.7,
        max_output_tokens=2048,
        timeout=30.0,
    )


@lru_cache(maxsize=1)
def get_pinecone_client() -> Pinecone:
    """Return a cached Pinecone client."""
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise ConfigurationError(
            "PINECONE_API_KEY is missing in environment variables."
        )
    return Pinecone(api_key=pinecone_api_key)


@lru_cache(maxsize=1)
def get_pinecone_index_and_dimension() -> tuple[Any, int]:
    """Ensure the Pinecone index exists and return (Index, dimension)."""
    pc = get_pinecone_client()

    if not pc.has_index(PINECONE_INDEX_NAME):
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=DEFAULT_EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        for _ in range(30):
            desc = pc.describe_index(PINECONE_INDEX_NAME)
            status = getattr(desc, "status", None) or {}
            is_ready = (
                status.get("ready", False)
                if isinstance(status, dict)
                else getattr(status, "ready", False)
            )
            if is_ready:
                break
            time.sleep(1)
        dimension = DEFAULT_EMBEDDING_DIMENSION
    else:
        description = pc.describe_index(PINECONE_INDEX_NAME)
        dimension = int(description.dimension or DEFAULT_EMBEDDING_DIMENSION)

    return pc.Index(PINECONE_INDEX_NAME), dimension


@lru_cache(maxsize=1)
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Return a cached Gemini Embedding 2 model matched to the Pinecone dimension."""
    gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not gemini_api_key:
        raise ConfigurationError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is missing in environment variables."
        )
    _, dimension = get_pinecone_index_and_dimension()
    return GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        google_api_key=gemini_api_key,
        output_dimensionality=dimension,
    )


class PineconeSessionVectorStore(VectorStore):
    """LangChain VectorStore backed by Pinecone namespaces for session isolation."""

    def __init__(
        self,
        index: Any,
        embedding: GoogleGenerativeAIEmbeddings,
        namespace: str,
    ) -> None:
        self._index = index
        self._embedding = embedding
        self._namespace = namespace

    @property
    def embeddings(self) -> GoogleGenerativeAIEmbeddings:
        return self._embedding

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        batch_size: int = 50,
        **kwargs: Any,
    ) -> list[str]:
        text_list = list(texts)
        if not text_list:
            return []

        metadata_list = metadatas or [{} for _ in text_list]
        id_list = ids or [str(uuid.uuid4()) for _ in text_list]
        vectors = self._embedding.embed_documents(text_list)

        records = []
        for vec_id, text, vector, meta in zip(
            id_list, text_list, vectors, metadata_list
        ):
            payload = {**meta, "text": text}
            records.append({"id": vec_id, "values": vector, "metadata": payload})

        for start in range(0, len(records), batch_size):
            self._index.upsert(
                vectors=records[start : start + batch_size],
                namespace=self._namespace,
            )

        return id_list

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        metadata_filter: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        query_vector = self._embedding.embed_query(query)
        query_kwargs: dict[str, Any] = {
            "vector": query_vector,
            "top_k": k,
            "namespace": self._namespace,
            "include_metadata": True,
        }
        if metadata_filter:
            query_kwargs["filter"] = metadata_filter

        response = self._index.query(**query_kwargs)

        docs: list[Document] = []
        for match in response.matches or []:
            meta = dict(match.metadata or {})
            text = str(meta.pop("text", ""))
            if text:
                docs.append(Document(page_content=text, metadata=meta))
        return docs

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Any,
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        index: Any = None,
        namespace: str = "",
        **kwargs: Any,
    ) -> "PineconeSessionVectorStore":
        if index is None:
            index, _ = get_pinecone_index_and_dimension()
        store = cls(index=index, embedding=embedding, namespace=namespace)
        store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        return store


def get_vector_store(session_id: str) -> PineconeSessionVectorStore:
    """Create a session-scoped Pinecone vector store."""
    namespace = sanitize_session_id(session_id)
    index, _ = get_pinecone_index_and_dimension()
    embeddings = get_embeddings()
    return PineconeSessionVectorStore(
        index=index,
        embedding=embeddings,
        namespace=namespace,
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
                # Fallback to OCR if the PDF page is a scanned image.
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
    _ACTIVE_RAG_SESSIONS.add(namespace)
    _SESSION_FILES.setdefault(namespace, {})[file_id] = {
        "filename": filename,
        "file_type": file_type,
    }
    return file_id, len(chunks)


def session_has_documents(session_id: str) -> bool:
    """Return True if the session has uploaded documents indexed in Pinecone."""
    namespace = sanitize_session_id(session_id)
    if namespace in _ACTIVE_RAG_SESSIONS:
        return True

    if not os.getenv("PINECONE_API_KEY"):
        return False

    try:
        index, _ = get_pinecone_index_and_dimension()
        stats = index.describe_index_stats()
    except Exception:
        # Never block normal chatting if Pinecone is unconfigured or unreachable.
        return False

    namespaces = getattr(stats, "namespaces", None) or {}
    ns_stats = namespaces.get(namespace)
    if ns_stats is None:
        return False
    vector_count = (
        ns_stats.get("vector_count", 0)
        if isinstance(ns_stats, dict)
        else getattr(ns_stats, "vector_count", 0)
    )
    has_docs = bool(vector_count and vector_count > 0)
    if has_docs:
        _ACTIVE_RAG_SESSIONS.add(namespace)
    return has_docs


def clear_session(session_id: str) -> None:
    """Delete all vectors stored under the given session's Pinecone namespace."""
    namespace = sanitize_session_id(session_id)
    _ACTIVE_RAG_SESSIONS.discard(namespace)
    _SESSION_FILES.pop(namespace, None)

    if not os.getenv("PINECONE_API_KEY"):
        return

    index, _ = get_pinecone_index_and_dimension()
    try:
        index.delete(delete_all=True, namespace=namespace)
    except NotFoundException:
        # Namespace does not exist yet (no files were uploaded in this session).
        return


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


def _build_chat_chain(
    system_template: str,
    *,
    use_gemini: bool = False,
):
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
    session_files = _SESSION_FILES.get(namespace, {})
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
        # Fallback if _SESSION_FILES wasn't populated (e.g. after a server restart);
        # generate_answer will inspect retrieved chunk metadata to route to Gemini/Groq.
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
            # When a new file was uploaded for this turn, drop older turns' document
            # context so prior uploaded files do not leak into the answer.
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
            # A file was specifically uploaded for this turn, but yielded no matching chunks.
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
