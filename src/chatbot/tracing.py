"""Structured JSON tracing for the chatbot retrieval + generation pipeline.

Every query receives a unique ``trace_id`` (UUID4) that flows through:
  1. intent classification
  2. FTS5 retrieval
  3. vector retrieval
  4. RRF merge (rerank)
  5. LLM generation
  6. citation resolution
  7. ingestion (background indexing)

Events are emitted as single-line JSON to stderr so they can be consumed
by log aggregators without interfering with application stdout.  Sensitive
document text is *never* included — only metadata (counts, IDs, timings,
model names, scores, and truncated excerpts).

Usage::

    from src.chatbot.tracing import new_trace, emit_event
    import time

    trace = new_trace()
    emit_event(trace, "retrieval.fts5", {"hits": 12, "query_ms": 3.2})
"""

from __future__ import annotations

import json
import sys
import time as _time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TraceContext:
    """Immutable trace identity carried through a single query pipeline.

    Attributes:
        trace_id: UUID4 string uniquely identifying this query.
        conversation_id: Optional conversation_id from the API request.
        username: Authenticated user who initiated the query.
        started_at: Unix timestamp (float) when the trace was created.
    """

    trace_id: str
    conversation_id: str | None
    username: str | None
    started_at: float = field(default_factory=_time.time)


def new_trace(
    conversation_id: str | None = None,
    username: str | None = None,
) -> TraceContext:
    """Create a new trace context with a fresh UUID."""
    return TraceContext(
        trace_id=str(uuid.uuid4()),
        conversation_id=conversation_id,
        username=username,
    )


def emit_event(
    trace: TraceContext,
    event: str,
    data: dict[str, Any],
) -> None:
    """Write a single-line JSON trace event to stderr.

    Every event automatically carries ``trace_id``, ``event``, and
    ``elapsed_ms`` (milliseconds since the trace was created).

    Args:
        trace: The trace context for this query.
        event: Dot-separated event name (e.g. ``\"retrieval.fts5\"``).
        data: Arbitrary JSON-serializable dict with event metadata.
            Must NOT contain sensitive document text.
    """
    elapsed_ms = round((_time.time() - trace.started_at) * 1000, 3)
    payload: dict[str, Any] = {
        "trace_id": trace.trace_id,
        "event": event,
        "elapsed_ms": elapsed_ms,
    }
    if trace.conversation_id:
        payload["conversation_id"] = trace.conversation_id
    if trace.username:
        payload["username"] = trace.username
    payload.update(data)
    try:
        print(json.dumps(payload, ensure_ascii=False, default=str), file=sys.stderr)
    except Exception:
        # Tracing must never crash the pipeline
        pass


# ── Per-stage event builders ──────────────────────────────────────────────


def trace_intent(
    trace: TraceContext,
    question: str,
    intent: str,
) -> None:
    """Emit an ``intent.classified`` event.

    Args:
        question: The raw user question (redacted to first 80 chars).
        intent: One of ``\"casual\"``, ``\"document\"``, ``\"ambiguous\"``.
    """
    emit_event(trace, "intent.classified", {
        "question_preview": _truncate(question, 80),
        "question_length": len(question),
        "intent": intent,
    })


def trace_fts5(
    trace: TraceContext,
    hits: int,
    query_ms: float,
    limit: int,
) -> None:
    """Emit a ``retrieval.fts5`` event."""
    emit_event(trace, "retrieval.fts5", {
        "hits": hits,
        "query_ms": round(query_ms, 3),
        "limit": limit,
    })


def trace_vector(
    trace: TraceContext,
    hits: int,
    query_ms: float,
    index_size: int,
    limit: int,
    embedding_dim: int,
) -> None:
    """Emit a ``retrieval.vector`` event."""
    emit_event(trace, "retrieval.vector", {
        "hits": hits,
        "query_ms": round(query_ms, 3),
        "index_size": index_size,
        "limit": limit,
        "embedding_dim": embedding_dim,
    })


def trace_rrf_merge(
    trace: TraceContext,
    fts5_input: int,
    vector_input: int,
    merged_output: int,
    top_k: int,
) -> None:
    """Emit a ``retrieval.rrf_merge`` event."""
    emit_event(trace, "retrieval.rrf_merge", {
        "fts5_input": fts5_input,
        "vector_input": vector_input,
        "merged_output": merged_output,
        "top_k": top_k,
        "dedup_count": fts5_input + vector_input - merged_output,
    })


def trace_generation(
    trace: TraceContext,
    model: str,
    input_chars: int,
    output_chars: int,
    llm_ms: float,
    finish_reason: str,
) -> None:
    """Emit a ``generation.llm_call`` event."""
    emit_event(trace, "generation.llm_call", {
        "model": model,
        "input_chars": input_chars,
        "output_chars": output_chars,
        "llm_ms": round(llm_ms, 3),
        "finish_reason": finish_reason,
    })


def trace_citations(
    trace: TraceContext,
    total_refs_detected: int,
    valid_refs: int,
    orphan_refs: int,
) -> None:
    """Emit a ``generation.citation_resolution`` event.

    Args:
        total_refs_detected: Number of [N] markers found in the raw answer.
        valid_refs: How many of those matched a chunk in the citation map.
        orphan_refs: How many referred to non-existent chunk numbers.
    """
    emit_event(trace, "generation.citation_resolution", {
        "total_refs_detected": total_refs_detected,
        "valid_refs": valid_refs,
        "orphan_refs": orphan_refs,
    })


def trace_ingestion(
    trace: TraceContext,
    fts5_inserted: int,
    fts5_deleted: int,
    vectors_indexed: int,
    force: bool,
    index_ms: float,
) -> None:
    """Emit an ``ingestion.build_indexes`` event."""
    emit_event(trace, "ingestion.build_indexes", {
        "fts5_inserted": fts5_inserted,
        "fts5_deleted": fts5_deleted,
        "vectors_indexed": vectors_indexed,
        "force": force,
        "index_ms": round(index_ms, 3),
    })


def trace_error(
    trace: TraceContext,
    stage: str,
    error_type: str,
    error_message: str,
) -> None:
    """Emit an ``error`` event for pipeline failures.

    Args:
        stage: Which pipeline stage failed (e.g. ``\"retrieval.fts5\"``).
        error_type: Exception class name.
        error_message: Exception message (truncated to 500 chars).
    """
    emit_event(trace, "error", {
        "stage": stage,
        "error_type": error_type,
        "error_message": _truncate(error_message, 500),
    })


# ── helpers ───────────────────────────────────────────────────────────────


def _truncate(text: str, max_len: int) -> str:
    """Truncate a string for safe logging, adding an ellipsis if cut."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."
