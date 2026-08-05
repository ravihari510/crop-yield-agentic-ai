"""Document ingestion: load -> chunk -> embed -> persist to ChromaDB.

Run directly to (re)build the vector store:
    python -m rag.ingest
"""
from __future__ import annotations

import sys
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
)


def get_embeddings():
    """Local, free sentence-transformers embedding model (no API key needed)."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_documents(documents_dir: str = DOCUMENTS_DIR):
    docs_path = Path(documents_dir)
    if not docs_path.exists() or not any(docs_path.iterdir()):
        raise FileNotFoundError(
            f"No documents found in '{documents_dir}'. Add 20+ .txt/.pdf files "
            f"about Sri Lankan agriculture before running ingestion."
        )

    documents = []

    txt_loader = DirectoryLoader(
        documents_dir, glob="**/*.txt", loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}, show_progress=False,
    )
    documents.extend(txt_loader.load())

    pdf_files = list(docs_path.glob("**/*.pdf"))
    if pdf_files:
        from langchain_community.document_loaders import PyPDFLoader

        for pdf_file in pdf_files:
            documents.extend(PyPDFLoader(str(pdf_file)).load())

    return documents


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_vectorstore(persist_directory: str = CHROMA_PERSIST_DIR):
    from langchain_chroma import Chroma

    documents = load_documents()
    chunks = chunk_documents(documents)

    if not chunks:
        raise ValueError("Chunking produced 0 chunks — check the documents folder.")

    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=persist_directory,
    )
    print(
        f"Ingested {len(documents)} source documents -> {len(chunks)} chunks "
        f"into ChromaDB collection '{CHROMA_COLLECTION_NAME}' at '{persist_directory}'."
    )
    return vectorstore


if __name__ == "__main__":
    sys.exit(0 if build_vectorstore() else 1)
