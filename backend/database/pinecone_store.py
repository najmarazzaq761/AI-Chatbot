import os
import re
import time
import uuid
from functools import lru_cache
from typing import Any, Iterable

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from pinecone.exceptions import NotFoundException

from config import (
    DEFAULT_EMBEDDING_DIMENSION,
    GEMINI_EMBEDDING_MODEL,
    PINECONE_CLOUD,
    PINECONE_INDEX_NAME,
    PINECONE_REGION,
    ConfigurationError,
    get_gemini_api_key,
)

# In-memory cache of namespaces & uploaded file metadata for fast routing checks.
ACTIVE_RAG_SESSIONS: set[str] = set()
SESSION_FILES: dict[str, dict[str, dict[str, str]]] = {}


def sanitize_session_id(session_id: str) -> str:
    """Normalize a session ID into a safe Pinecone namespace string."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "-", session_id.strip())
    if not cleaned:
        raise ValueError("session_id must not be empty")
    return cleaned[:128]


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
    gemini_api_key = get_gemini_api_key()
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


def session_has_documents(session_id: str) -> bool:
    """Return True if the session has uploaded documents indexed in Pinecone."""
    namespace = sanitize_session_id(session_id)
    if namespace in ACTIVE_RAG_SESSIONS:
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
        ACTIVE_RAG_SESSIONS.add(namespace)
    return has_docs


def clear_session(session_id: str) -> None:
    """Delete all vectors stored under the given session's Pinecone namespace."""
    namespace = sanitize_session_id(session_id)
    ACTIVE_RAG_SESSIONS.discard(namespace)
    SESSION_FILES.pop(namespace, None)

    if not os.getenv("PINECONE_API_KEY"):
        return

    index, _ = get_pinecone_index_and_dimension()
    try:
        index.delete(delete_all=True, namespace=namespace)
    except NotFoundException:
        # Namespace does not exist yet (no files were uploaded in this session).
        return
