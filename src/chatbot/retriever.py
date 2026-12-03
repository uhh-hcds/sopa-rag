"""Hybrid retrieval: FTS5 keyword + vector similarity, merged with RRF."""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from typing import Any

import numpy as np

from .tracing import (
    TraceContext,
    trace_fts5,
    trace_vector,
    trace_rrf_merge,
    trace_error,
)

logger = logging.getLogger(__name__)

# rank constant for Reciprocal Rank Fusion
RRF_K = 60

# bm25() column weights, in chatbot_fts declaration order:
# chunk_id, document_id, chunk_type, chunk_text, section, page,
# source_excerpt, annotation_id.  Identifier columns are zeroed so an OR query
# cannot score a chunk purely because a token appears in its filename or ID.
_BM25_WEIGHTS = "0.0, 0.0, 0.0, 10.0, 3.0, 0.0, 2.0, 0.0"

# German and English function words. Clinically meaningful terms are kept even
# when frequent (e.g. "Dosis", "Patient"), since they still discriminate.
_STOPWORDS: frozenset[str] = frozenset("""
aber alle allen aller alles als am an auch auf aus bei beachten beim bin bis bist
da damit dann darf dass dem den denn der des dem die dies diese diesem diesen
dieser dieses doch dort du durch ein eine einem einen einer eines er es etwa
euer eure für gab gibt hab habe haben hat hatte hatten hier hin ich ihr ihre im
in indem ins ist ja jede jedem jeden jeder jedes jene kann kannst keine keinen
können könnte man mehr mein meine mit muss müssen nach nicht noch nun nur ob
oder ohne sehr sein seine seit sich sie sind so soll sollen sollte sollten
sondern sonst über um und uns unser unter viel vom von vor wann war waren was
weil welche welchem welchen welcher welches wenn wer werde werden wie wieder
wir wird wirst wo wollen wurde wurden würde zu zum zur zwar zwischen nötig
a about after all also am an and any are as at be been before being both but by
can could did do does doing for from had has have having he her here him his
how i if in into is it its me more most must my no nor not of off on once only
or other our out over own same she should so some such than that the their them
then there these they this those to too under until up very was we were what
when where which while who whom why will with would you your
""".split())


def hybrid_search(
    query: str,
    *,
    db_file: str = "uke_database.db",
    top_k: int = 15,
    fts5_weight: float = 0.4,
    vector_weight: float = 0.6,
    trace: TraceContext | None = None,
) -> list[dict[str, Any]]:
    """Run FTS5 + vector search, merge results with RRF, return top-K chunks.

    Returns a list of dicts with chunk text, source metadata, trust metadata,
    and a merged relevance score.
    """
    fts5_results = _fts5_search(query, db_file, top_k * 2, trace=trace)
    vector_results = _vector_search(query, top_k * 2, db_file=db_file, trace=trace)

    # Reciprocal Rank Fusion
    rrf_scores: dict[str, tuple[float, dict[str, Any]]] = {}

    for rank, chunk in enumerate(fts5_results, start=1):
        chunk_id = chunk["chunk_id"]
        score = fts5_weight * (1.0 / (RRF_K + rank))
        if chunk_id in rrf_scores:
            rrf_scores[chunk_id] = (rrf_scores[chunk_id][0] + score, chunk)
        else:
            rrf_scores[chunk_id] = (score, chunk)

    for rank, chunk in enumerate(vector_results, start=1):
        chunk_id = chunk["chunk_id"]
        score = vector_weight * (1.0 / (RRF_K + rank))
        if chunk_id in rrf_scores:
            rrf_scores[chunk_id] = (rrf_scores[chunk_id][0] + score, chunk)
        else:
            rrf_scores[chunk_id] = (score, chunk)

    scored_results = [
        (score * _trust_weight(chunk), chunk)
        for score, chunk in rrf_scores.values()
    ]
    sorted_results = sorted(scored_results, key=lambda x: x[0], reverse=True)
    merged: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for score, chunk in sorted_results:
        if score <= 0:
            continue
        source_key = chunk.get("annotation_id") or chunk["chunk_id"]
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        chunk["score"] = round(float(score), 4)
        merged.append(chunk)
        if len(merged) >= top_k:
            break

    if trace:
        trace_rrf_merge(
            trace,
            fts5_input=len(fts5_results),
            vector_input=len(vector_results),
            merged_output=len(merged),
            top_k=top_k,
        )

    # If vector search added results not in FTS5, ensure text is populated
    ids_to_fetch = [c["chunk_id"] for c in merged if not c.get("chunk_text")]
    if ids_to_fetch:
        conn = sqlite3.connect(db_file, timeout=30.0)
        conn.row_factory = sqlite3.Row
        placeholders = ",".join(["?" for _ in ids_to_fetch])
        rows = conn.execute(
            f"""SELECT id, chunk_text, document_id, annotation_id, page, section,
                       source_excerpt, filename, doc_type, acceptance_level,
                       confirmed_count, final_source, rag_updated_at,
                       recommendation_type
                FROM chatbot_chunks WHERE id IN ({placeholders})""",
            ids_to_fetch,
        ).fetchall()
        row_map = {r["id"]: r for r in rows}
        conn.close()
        for chunk in merged:
            if not chunk.get("chunk_text") and chunk["chunk_id"] in row_map:
                r = row_map[chunk["chunk_id"]]
                chunk["chunk_text"] = r["chunk_text"]
                chunk["document_id"] = r["document_id"]
                chunk["annotation_id"] = r["annotation_id"]
                chunk["page"] = r["page"]
                chunk["section"] = r["section"]
                chunk["source_excerpt"] = r["source_excerpt"]
                chunk["filename"] = r["filename"]
                chunk["doc_type"] = r["doc_type"]
                chunk["acceptance_level"] = r["acceptance_level"]
                chunk["confirmed_count"] = r["confirmed_count"]
                chunk["final_source"] = r["final_source"]
                chunk["rag_updated_at"] = r["rag_updated_at"]
                chunk["recommendation_type"] = r["recommendation_type"]

    return merged


def _trust_weight(chunk: dict[str, Any]) -> float:
    """Give doctor-confirmed rules a small ranking boost."""
    try:
        confirmed_count = int(chunk.get("confirmed_count") or 0)
    except (TypeError, ValueError):
        confirmed_count = 0
    level_bonus = 0.10 if chunk.get("acceptance_level") == "confirmed" else 0.0
    reviewer_bonus = min(max(confirmed_count, 0), 5) * 0.02
    return 1.0 + level_bonus + reviewer_bonus


def _fts5_search(
    query: str,
    db_file: str,
    limit: int,
    trace: TraceContext | None = None,
) -> list[dict[str, Any]]:
    """Run FTS5 search and return matching chunks with BM25 ranking."""
    t0 = time.time()
    conn = sqlite3.connect(db_file, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        safe_query = _escape_fts5(query)
        rows = conn.execute(
            f"""
            SELECT chatbot_fts.chunk_id, chatbot_fts.document_id,
                   chatbot_fts.chunk_type, chatbot_fts.chunk_text,
                   chatbot_fts.section, chatbot_fts.page,
                   chatbot_fts.source_excerpt, chatbot_fts.annotation_id,
                   chatbot_chunks.filename, chatbot_chunks.doc_type,
                   chatbot_chunks.acceptance_level, chatbot_chunks.confirmed_count,
                   chatbot_chunks.final_source, chatbot_chunks.rag_updated_at,
                   chatbot_chunks.recommendation_type,
                   bm25(chatbot_fts, {_BM25_WEIGHTS}) AS score
            FROM chatbot_fts
            JOIN chatbot_chunks ON chatbot_chunks.id = chatbot_fts.chunk_id
            WHERE chatbot_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (safe_query, limit),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if trace:
            trace_error(trace, "retrieval.fts5", type(exc).__name__, str(exc))
        rows = []
    finally:
        conn.close()

    query_ms = (time.time() - t0) * 1000
    if trace:
        trace_fts5(trace, hits=len(rows), query_ms=query_ms, limit=limit)

    # bm25() returns negative values where more negative is more relevant.
    # Normalize against the best hit so the reported score lands in [0, 1].
    best = min((r["score"] for r in rows), default=0.0)
    return [
        {
            "chunk_id": r["chunk_id"],
            "document_id": r["document_id"],
            "annotation_id": r["annotation_id"],
            "chunk_type": r["chunk_type"],
            "chunk_text": r["chunk_text"],
            "page": r["page"],
            "section": r["section"],
            "source_excerpt": r["source_excerpt"],
            "filename": r["filename"],
            "doc_type": r["doc_type"],
            "acceptance_level": r["acceptance_level"],
            "confirmed_count": r["confirmed_count"],
            "final_source": r["final_source"],
            "rag_updated_at": r["rag_updated_at"],
            "recommendation_type": r["recommendation_type"],
            "score": round(r["score"] / best, 4) if best else 0.0,
        }
        for r in rows
    ]


def _vector_search(
    query: str,
    limit: int,
    db_file: str = "uke_database.db",
    trace: TraceContext | None = None,
) -> list[dict[str, Any]]:
    """Run FAISS vector similarity search."""
    from .indexer import (
        _embed,
        _faiss_search,
        _get_faiss,
        _EMBED_DIM,
        load_faiss_from_db,
    )

    # The index lives in memory only; rehydrate it from the stored vectors the
    # first time this process runs a query.
    load_faiss_from_db(db_file)

    t0 = time.time()
    emb = _embed([query])
    if emb is None:
        if trace:
            trace_vector(trace, hits=0, query_ms=0, index_size=0, limit=limit, embedding_dim=0)
        return []

    query_vec = emb[0]
    results = _faiss_search(query_vec, limit)
    query_ms = (time.time() - t0) * 1000

    faiss_index = _get_faiss()
    index_size = faiss_index.ntotal if faiss_index else 0

    if trace:
        trace_vector(
            trace,
            hits=len(results),
            query_ms=query_ms,
            index_size=index_size,
            limit=limit,
            embedding_dim=_EMBED_DIM if faiss_index else 0,
        )

    return [
        {
            "chunk_id": meta["chunk_id"],
            "document_id": meta["document_id"],
            "annotation_id": meta.get("annotation_id"),
            "chunk_type": meta.get("chunk_type", ""),
            "chunk_text": meta.get("chunk_text", ""),
            "page": meta.get("page"),
            "section": meta.get("section", ""),
            "source_excerpt": meta.get("source_excerpt", ""),
            "filename": meta.get("filename"),
            "doc_type": meta.get("doc_type"),
            "acceptance_level": meta.get("acceptance_level"),
            "confirmed_count": meta.get("confirmed_count"),
            "final_source": meta.get("final_source"),
            "rag_updated_at": meta.get("rag_updated_at"),
            "recommendation_type": meta.get("recommendation_type"),
            "score": round(float(score), 4),
        }
        for score, meta in results
    ]


def _escape_fts5(query: str) -> str:
    """Turn a natural-language question into a safe FTS5 OR query.

    Tokens are joined with explicit ``OR`` because FTS5 treats whitespace as
    AND, which would require every word of a question to appear in a single
    chunk.  Each token stays quoted so that words like "and" or "not" in the
    user's sentence are matched as text rather than parsed as operators.

    Stopwords are dropped: under OR they match nearly every chunk, which buries
    the rare clinical terms that actually carry the question.
    """
    # Strip all FTS5-special characters and reserved-word triggers
    cleaned = re.sub(r'[():"*+\-]', ' ', query)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if not cleaned:
        return '""'

    tokens = cleaned.split()
    if not tokens:
        return '""'

    content = [t for t in tokens if t.lower().strip(".,;:!?") not in _STOPWORDS]
    # A question made entirely of stopwords still deserves a best effort.
    terms = content or tokens

    quoted = " OR ".join(f'"{t}"' for t in terms)
    # Prefix-match the final term so partial words still hit while typing.
    return f'{quoted} OR "{terms[-1]}"*'
