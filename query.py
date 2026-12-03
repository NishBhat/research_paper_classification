"""Retrieve matching ECE chunks from ChromaDB and write cited replies."""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
import chromadb
import requests
from dotenv import load_dotenv

try:
    from ingest import DEFAULT_KB_DIR, ingest_directory
except ImportError:
    DEFAULT_KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
    ingest_directory = None

DEFAULT_DB_DIR = Path(__file__).resolve().parent / "chroma_db"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
REFUSAL_MSG = "Insufficient evidence in the indexed knowledge base to answer that question."


def _has_lexical_overlap(question: str, text: str) -> bool:
    stop = {"what", "is", "the", "of", "for", "in", "on", "to", "a", "an", "and", "or", "how", "why", "when", "where", "which", "does", "can", "are", "with", "by", "at", "from"}
    q_tokens = {w for w in re.findall(r"[a-z0-9_+-]{2,}", question.lower()) if w not in stop}
    if not q_tokens:
        return False
    doc_tokens = set(re.findall(r"[a-z0-9_+-]{2,}", text.lower()))
    return len(q_tokens & doc_tokens) >= 1


def retrieve_context(
    question: str,
    db_dir: Path = DEFAULT_DB_DIR,
    top_k: int = 4,
    max_distance: float = 1.15,
    collection_name: str = "ece_knowledge",
) -> list[dict]:
    """Query ChromaDB and keep domain-relevant chunks within the strict max distance cap."""
    if not isinstance(question, str) or not question.strip():
        return []
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)
    count = collection.count()
    if count == 0 and ingest_directory is not None and DEFAULT_KB_DIR.is_dir():
        count = ingest_directory(kb_dir=DEFAULT_KB_DIR, db_dir=db_dir, collection_name=collection_name)
    if count == 0:
        return []

    res = collection.query(
        query_texts=[question],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    hits: list[dict] = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        d_val = float(dist)
        if d_val <= max_distance and _has_lexical_overlap(question, doc):
            hits.append({
                "source": meta.get("source", "unknown"),
                "distance": round(d_val, 4),
                "text": doc,
            })
    return hits


def synthesize_answer(question: str, chunks: list[dict], mock_llm: bool = False) -> str:
    """Write a cited answer using only retrieved text chunks, or refuse out-of-domain queries."""
    if not chunks:
        return REFUSAL_MSG

    context_block = "\n\n".join(
        f"[{c['source']}] (dist={c['distance']}): {c['text']}" for c in chunks
    )
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if mock_llm or not api_key or api_key == "gsk_replace_with_your_real_key":
        top = chunks[0]
        return f"Grounded Answer (from [{top['source']}], dist={top['distance']}):\n{top['text']}"

    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer strictly using ONLY facts explicitly present in the provided technical context. "
                    "Cite every source filename in square brackets, e.g. [irf540n_mosfet.md]. "
                    "If the context does not directly answer the question, reply ONLY with: "
                    "'Insufficient evidence in the indexed knowledge base to answer that question.'"
                ),
            },
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
        ],
        "temperature": 0.0,
        "max_tokens": 350,
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"

    resp = None
    for attempt in range(3):
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=25,
        )
        if resp.status_code not in (400, 429) or attempt == 2:
            break
        time.sleep(min(float(resp.headers.get("Retry-After", 3 * (attempt + 1))), 15.0))
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Query ECE Vector RAG pipeline.")
    parser.add_argument("question", type=str)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--mock-llm", action="store_true")
    args = parser.parse_args()

    chunks = retrieve_context(args.question, db_dir=args.db_dir, top_k=args.top_k)
    print(f"Retrieved {len(chunks)} chunks:")
    for c in chunks:
        print(f"  - [{c['source']}] dist={c['distance']}")
    print("\n" + synthesize_answer(args.question, chunks, mock_llm=args.mock_llm))


if __name__ == "__main__":
    main()
