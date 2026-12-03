"""Clinical Annotation Chatbot — query extracted rules with traceable answers."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Re-export intent classifier for convenience
from .intent import classify_intent, get_casual_response, Intent


def query(
    question: str,
    *,
    db_file: str = "uke_database.db",
    config: dict[str, Any] | None = None,
    chat_history: list[dict[str, str]] | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Answer a clinical question using hybrid search + LLM generation.

    Returns a dict with ``answer``, ``citations``, ``sources_used``, and
    ``tokens_used``.  Each citation carries ``document_id``, ``page``,
    ``section``, ``excerpt``, and ``annotation_id`` so the frontend can
    render a fully traceable evidence trail.
    """
    from .retriever import hybrid_search
    from .answerer import generate_answer

    chunks = hybrid_search(question, db_file=db_file, top_k=top_k)
    if not chunks:
        return {
            "answer": (
                "I could not find relevant information in the indexed guidelines "
                "to answer your question. Please try rephrasing or check whether "
                "the relevant documents have been uploaded and processed."
            ),
            "citations": [],
            "sources_used": 0,
            "tokens_used": 0,
        }

    result = generate_answer(
        question=question,
        chunks=chunks,
        config=config,
        chat_history=chat_history,
    )
    return result


def reindex(db_file: str = "uke_database.db", force: bool = False) -> dict[str, int]:
    """Rebuild / incrementally update the search indexes.

    Returns a dict with counts: ``fts5_inserted``, ``fts5_deleted``,
    ``vectors_indexed``.
    """
    from .indexer import build_indexes

    return build_indexes(db_file, force=force)


def is_available(db_file: str = "uke_database.db") -> bool:
    """Return True if the chatbot can answer queries (indexes exist)."""
    import sqlite3

    conn = sqlite3.connect(db_file)
    try:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE type='table' AND name='chatbot_chunks'"
        ).fetchone()[0]
        return cnt > 0
    finally:
        conn.close()
