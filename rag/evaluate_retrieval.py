"""Runs the 5 sample queries from the blueprint (Sec. 8.6) against the live
vector store and prints a relevance report.

Run with:
    python -m rag.evaluate_retrieval
"""
from __future__ import annotations

from rag.retriever import get_relevant_docs

SAMPLE_QUERIES = [
    "Rice yield Anuradhapura 2023",
    "Effect of drought on tea production",
    "Coconut yield forecast Kurunegala",
    "Best fertiliser for paddy",
    "Global rice price trends",
]


def run_evaluation():
    print(f"{'Query':<40} | {'Top Source':<45} | Preview")
    print("-" * 120)
    for query in SAMPLE_QUERIES:
        docs = get_relevant_docs(query, k=1)
        if not docs:
            print(f"{query:<40} | {'(no results — is the store built?)':<45} |")
            continue
        top = docs[0]
        preview = top["content"][:80].replace("\n", " ")
        print(f"{query:<40} | {top['source']:<45} | {preview}...")


if __name__ == "__main__":
    run_evaluation()
