import logging
from collections import deque
from typing import Any, Iterator, Sequence
from urllib.parse import urljoin, urlparse

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone.exceptions import NotFoundException
from playwright.sync_api import sync_playwright

from config import DATABIQS_BASE_URL, DATABIQS_NAMESPACE, PINECONE_INDEX_NAME2
from database.pinecone_store import (
    get_pinecone_index_and_dimension,
    get_vector_store,
    index_namespace_has_documents,
)
from services.rag_service import _to_langchain_history, get_llm
from system_prompt import system_prompt_databiqs

logger = logging.getLogger(__name__)

_SKIP_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".css",
    ".js",
    ".xml",
    ".json",
}


def _normalize_internal_url(
    base_url: str,
    raw_href: str,
    base_netloc: str,
) -> str | None:
    """Resolve and validate an internal HTTP(S) URL for crawling."""
    href = raw_href.strip()
    if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
        return None

    full_url = urljoin(base_url, href).split("#")[0]
    parsed = urlparse(full_url)
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.netloc.lower() != base_netloc:
        return None

    path_lower = parsed.path.lower()
    if any(path_lower.endswith(ext) for ext in _SKIP_EXTENSIONS):
        return None

    normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path or '/'}"
    if parsed.query:
        normalized = f"{normalized}?{parsed.query}"
    return normalized


def _extract_rendered_page(page: Any, url: str, base_netloc: str) -> tuple[str, str, list[str]]:
    """Render a JS SPA page in Playwright and extract title, visible text, and internal links."""
    page.goto(url, wait_until="domcontentloaded", timeout=30000)
    try:
        page.wait_for_load_state("networkidle", timeout=10000)
    except Exception:
        # Proceed even if background analytics/polling keeps network open
        pass
    page.wait_for_timeout(800)

    title = (page.title() or "").strip()
    body_text = (page.evaluate("() => document.body ? document.body.innerText : ''") or "").strip()
    raw_hrefs: list[str] = page.evaluate(
        "() => Array.from(document.querySelectorAll('a[href]')).map(a => a.getAttribute('href') || '')"
    )

    discovered_links: list[str] = []
    for href in raw_hrefs:
        normalized = _normalize_internal_url(url, str(href), base_netloc)
        if normalized:
            discovered_links.append(normalized)

    return title, body_text, discovered_links


def load_data(
    base_url: str = DATABIQS_BASE_URL,
    max_pages: int = 40,
) -> list[Document]:
    """Crawl and render JS pages from the Databiqs website using Playwright Chromium."""
    start_url = base_url.rstrip("/") + "/"
    base_netloc = urlparse(start_url).netloc.lower()

    visited: set[str] = set()
    queue: deque[str] = deque([start_url])
    documents: list[Document] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        try:
            while queue and len(visited) < max_pages:
                current_url = queue.popleft()
                if current_url in visited:
                    continue
                visited.add(current_url)

                try:
                    title, text, links = _extract_rendered_page(
                        page, current_url, base_netloc
                    )
                    for link in links:
                        if link not in visited:
                            queue.append(link)

                    if text:
                        content = f"{title}\n\n{text}" if title else text
                        documents.append(
                            Document(
                                page_content=content,
                                metadata={"source": current_url, "title": title},
                            )
                        )
                except Exception as exc:
                    logger.warning("Failed to render %s: %s", current_url, exc)
        finally:
            browser.close()

    return documents


def split_data(data: list[Document]) -> list[Document]:
    """Split loaded web pages into chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    return text_splitter.split_documents(data)


def ingest_databiqs(clear_existing: bool = True) -> dict[str, Any]:
    """Scrape databiqs.com with Playwright, chunk pages, and upsert into PINECONE_INDEX_NAME2."""
    raw_docs = load_data(DATABIQS_BASE_URL)
    if not raw_docs:
        raise RuntimeError("No content could be loaded from the Databiqs website.")

    chunks = split_data(raw_docs)
    if not chunks:
        raise RuntimeError("No text chunks were generated from Databiqs pages.")

    index, _ = get_pinecone_index_and_dimension(PINECONE_INDEX_NAME2)
    if clear_existing:
        try:
            index.delete(delete_all=True, namespace=DATABIQS_NAMESPACE)
        except NotFoundException:
            pass

    vector_store = get_vector_store(
        DATABIQS_NAMESPACE,
        index_name=PINECONE_INDEX_NAME2,
    )
    vector_store.add_documents(chunks)

    return {
        "index": PINECONE_INDEX_NAME2,
        "pages_loaded": len(raw_docs),
        "urls": [doc.metadata.get("source") for doc in raw_docs],
        "chunks_indexed": len(chunks),
    }


def _format_databiqs_context(docs: list[Document]) -> tuple[str, list[str]]:
    """Format retrieved Databiqs chunks and deduplicate source page URLs."""
    formatted: list[str] = []
    sources: list[str] = []
    seen: set[str] = set()

    for doc in docs:
        source = str(doc.metadata.get("source") or DATABIQS_BASE_URL)
        if source not in seen:
            seen.add(source)
            sources.append(source)
        formatted.append(f"[Source: {source}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted), sources


def stream_databiqs_answer(
    messages: Sequence[dict[str, str]],
) -> Iterator[dict[str, Any]]:
    """Retrieve Databiqs context from Pinecone and stream the Groq LLM response."""
    if not index_namespace_has_documents(
        DATABIQS_NAMESPACE, index_name=PINECONE_INDEX_NAME2
    ):
        raise RuntimeError(
            "Databiqs knowledge base is empty. Run ingestion first."
        )

    recent_messages = list(messages[-20:])
    latest_question = recent_messages[-1]["content"]
    history = _to_langchain_history(recent_messages[:-1])

    retriever = get_vector_store(
        DATABIQS_NAMESPACE,
        index_name=PINECONE_INDEX_NAME2,
    ).as_retriever(search_type="similarity", search_kwargs={"k": 5})

    retrieved_docs = retriever.invoke(latest_question)
    context_text, sources = _format_databiqs_context(retrieved_docs)
    if not context_text:
        context_text = "No matching Databiqs website content was found."

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt_databiqs),
            MessagesPlaceholder("history"),
            ("human", "{input}"),
        ]
    )
    chain = prompt | get_llm() | StrOutputParser()

    emitted = False
    for chunk in chain.stream(
        {
            "context": context_text,
            "history": history,
            "input": latest_question,
        }
    ):
        if chunk:
            emitted = True
            yield {"type": "token", "content": chunk}

    if not emitted:
        raise RuntimeError("The AI returned an empty response.")

    yield {"type": "done", "sources": sources}
