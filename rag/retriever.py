"""RAG retrieval: load the persisted ChromaDB store and expose a simple
get_relevant_docs(query, k) function used by the Prediction and Research agents."""
from __future__ import annotations

from functools import lru_cache

from config.settings import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, RETRIEVAL_K


@lru_cache(maxsize=1)
def _load_vectorstore():
    from langchain_chroma import Chroma

    from rag.ingest import get_embeddings

    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_PERSIST_DIR,
    )


def get_vectorstore():
    return _load_vectorstore()


def get_relevant_docs(query: str, k: int = RETRIEVAL_K) -> list[dict]:
    """Return the top-k most relevant chunks for `query` as
    [{"content": str, "source": str}, ...]."""
    vectorstore = get_vectorstore()
    if vectorstore._collection.count() == 0:  # noqa: SLF001 - quick emptiness check
        return []
    results = vectorstore.similarity_search(query, k=k)
    return [
        {
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
        }
        for doc in results
    ]


def format_context(docs: list[dict]) -> str:
    """Render retrieved chunks into a single context block with inline citation tags."""
    if not docs:
        return "No relevant documents were found in the knowledge base."
    parts = []
    for i, doc in enumerate(docs, start=1):
        parts.append(f"[Source {i}: {doc['source']}]\n{doc['content']}")
    return "\n\n".join(parts)
