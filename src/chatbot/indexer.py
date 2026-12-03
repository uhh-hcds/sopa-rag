"""Build and maintain FTS5 + vector indexes over RAG-approved annotations."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any, Sequence

import numpy as np

from .tracing import TraceContext, trace_ingestion

logger = logging.getLogger(__name__)

# ── embedding helpers (lazy, so the module imports without the dep) ──────────
_EMBED_MODEL = None
_EMBED_MODEL_NAME = ""
_EMBED_DIM = 384  # default for all-MiniLM-L6-v2
_EMBED_BATCH = 64
_EMBED_UNAVAILABLE = False

# Guards the module-level embedder / FAISS state, which the background indexing
# thread mutates while request threads read it.
_INDEX_LOCK = threading.RLock()


def _get_embedder():
    """Lazy-load sentence-transformers.  Returns None if unavailable.

    A failed load is remembered, because the model is fetched over the network
    and retrying it on every query would add tens of seconds per request.
    """
    global _EMBED_MODEL, _EMBED_MODEL_NAME, _EMBED_DIM, _EMBED_UNAVAILABLE
    with _INDEX_LOCK:
        if _EMBED_MODEL is not None:
            return _EMBED_MODEL
        if _EMBED_UNAVAILABLE:
            return None

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            logger.warning(
                "sentence-transformers not available — vector search disabled. "
                "Install with: pip install sentence-transformers"
            )
            _EMBED_UNAVAILABLE = True
            return None

        # Try a multilingual model first (better for German clinical text),
        # fall back to the smaller English one if unavailable.
        for model_name in [
            os.environ.get("UKE_EMBED_MODEL", ""),
            "paraphrase-multilingual-MiniLM-L12-v2",
            "all-MiniLM-L6-v2",
        ]:
            if not model_name:
                continue
            try:
                _EMBED_MODEL = SentenceTransformer(model_name)
                _EMBED_MODEL_NAME = model_name
                _EMBED_DIM = _EMBED_MODEL.get_sentence_embedding_dimension()
                logger.info("Loaded embedding model: %s (dim=%d)", model_name, _EMBED_DIM)
                return _EMBED_MODEL
            except Exception as exc:
                logger.warning("Could not load embedding model %s: %s", model_name, exc)

        logger.warning(
            "No embedding model available — falling back to keyword-only search. "
            "Pre-download a model or set UKE_EMBED_MODEL to a local path."
        )
        _EMBED_UNAVAILABLE = True
        return None


def _embed(texts: Sequence[str]) -> np.ndarray | None:
    model = _get_embedder()
    if model is None:
        return None
    return model.encode(
        list(texts),
        batch_size=_EMBED_BATCH,
        show_progress_bar=False,
        normalize_embeddings=True,
    )


# ── FAISS helpers (lazy) ─────────────────────────────────────────────────────
_FAISS_INDEX = None
_FAISS_MAP: list[dict[str, Any]] = []  # idx → metadata
_FAISS_LOADED_FROM: str | None = None  # db_file the in-memory index was hydrated from


def _get_faiss(dim: int | None = None):
    global _FAISS_INDEX
    try:
        import faiss
    except ImportError:
        return None
    with _INDEX_LOCK:
        if _FAISS_INDEX is None:
            # inner product == cosine on normalized vectors
            _FAISS_INDEX = faiss.IndexFlatIP(dim or _EMBED_DIM)
        return _FAISS_INDEX


def _reset_faiss(dim: int | None = None) -> None:
    """Drop the in-memory vector index so it can be rebuilt from scratch."""
    global _FAISS_INDEX, _FAISS_MAP, _FAISS_LOADED_FROM
    with _INDEX_LOCK:
        try:
            import faiss
            _FAISS_INDEX = faiss.IndexFlatIP(dim or _EMBED_DIM)
        except ImportError:
            _FAISS_INDEX = None
        _FAISS_MAP = []
        _FAISS_LOADED_FROM = None


def load_faiss_from_db(db_file: str = "uke_database.db", force: bool = False) -> int:
    """Rebuild the in-memory FAISS index from embeddings stored in SQLite.

    The index itself is not persisted; the vectors are. This makes the vector
    half of hybrid search survive a process restart, which it otherwise would
    not, since incremental indexing only ever visits *new* documents.

    Returns the number of vectors loaded.
    """
    global _FAISS_MAP, _FAISS_LOADED_FROM

    with _INDEX_LOCK:
        if not force and _FAISS_LOADED_FROM == db_file:
            index = _get_faiss()
            return index.ntotal if index is not None else 0

        if _get_embedder() is None:
            return 0  # no embedder means we could not query the index anyway

        conn = sqlite3.connect(db_file, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """SELECT id, document_id, annotation_id, chunk_type, page, section,
                          source_excerpt, filename, doc_type, acceptance_level,
                          confirmed_count, final_source, rag_updated_at,
                          recommendation_type, embedding
                   FROM chatbot_chunks
                   WHERE embedding IS NOT NULL AND embedding_model = ?
                   ORDER BY rowid""",
                (_EMBED_MODEL_NAME,),
            ).fetchall()
        except sqlite3.OperationalError:
            return 0  # tables not created yet
        finally:
            conn.close()

        if not rows:
            _FAISS_LOADED_FROM = db_file
            return 0

        dim = len(rows[0]["embedding"]) // 4
        _reset_faiss(dim)
        index = _get_faiss(dim)
        if index is None:
            return 0

        vectors = np.frombuffer(
            b"".join(r["embedding"] for r in rows), dtype=np.float32
        ).reshape(len(rows), dim)
        index.add(np.ascontiguousarray(vectors))

        # chunk_text is deliberately omitted — the retriever hydrates it from
        # SQLite on demand, so we don't hold the whole corpus in memory twice.
        _FAISS_MAP = [
            {
                "chunk_id": r["id"],
                "document_id": r["document_id"],
                "annotation_id": r["annotation_id"],
                "chunk_type": r["chunk_type"],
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
            }
            for r in rows
        ]
        _FAISS_LOADED_FROM = db_file
        logger.info("Loaded %d vectors into FAISS from %s", index.ntotal, db_file)
        return index.ntotal


def _faiss_search(query_vec: np.ndarray, k: int) -> list[tuple[float, dict[str, Any]]]:
    """Return list of (score, metadata_dict) from FAISS."""
    with _INDEX_LOCK:
        index = _get_faiss()
        if index is None or index.ntotal == 0:
            return []
        query_vec = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        if query_vec.shape[1] != index.d:
            logger.warning(
                "Query embedding dim %d != index dim %d — skipping vector search",
                query_vec.shape[1], index.d,
            )
            return []
        distances, indices = index.search(query_vec, min(k, index.ntotal))
        faiss_map = _FAISS_MAP
    results: list[tuple[float, dict[str, Any]]] = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1 or idx >= len(faiss_map):
            continue
        results.append((float(dist), faiss_map[idx]))
    return results


# ── chunking ──────────────────────────────────────────────────────────────────


def _chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[str]:
    """Split *text* into overlapping chunks on sentence boundaries."""
    if not text or len(text) <= chunk_size:
        return [text] if text else []

    # Simple sentence-split for German + English
    import re

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)
        if current_len + sent_len > chunk_size and current:
            chunks.append(" ".join(current))
            # keep overlap sentences
            while current and current_len > overlap:
                dropped = current.pop(0)
                current_len -= len(dropped) + 1
            current_len = sum(len(s) + 1 for s in current)
        current.append(sent)
        current_len += sent_len + 1

    if current:
        chunks.append(" ".join(current))

    return chunks


def _join(values: Any) -> str:
    """Join a list of scalar values into a readable, searchable string."""
    if not values:
        return ""
    if isinstance(values, str):
        return values.strip()
    return "; ".join(str(v).strip() for v in values if str(v).strip())


def _annotation_to_text(ann_data: dict[str, Any]) -> str:
    """Flatten a structured annotation into a searchable text block."""
    parts: list[str] = []

    display = ann_data.get("display", {}) or {}
    if display.get("summary"):
        parts.append(f"Summary: {display['summary']}")
    medical_tags = _join(display.get("medical_tags"))
    if medical_tags:
        parts.append(f"Medical tags: {medical_tags}")

    src = ann_data.get("source", {}) or {}
    if src.get("section"):
        parts.append(f"Section: {src['section']}")
    if src.get("caption_or_label"):
        parts.append(f"Caption: {src['caption_or_label']}")
    if src.get("visual_type"):
        parts.append(f"Visual type: {src['visual_type']}")
    if src.get("text_span"):
        parts.append(f"Source text: {src['text_span']}")
    if src.get("context_text"):
        parts.append(f"Context text: {src['context_text']}")

    ctx = ann_data.get("context", {}) or {}
    for field in ["procedure", "patient_population", "conditions",
                  "diagnostic_criteria", "thresholds", "exclusions"]:
        joined = _join(ctx.get(field))
        if joined:
            parts.append(f"{field}: {joined}")

    rec = ann_data.get("recommendation", {}) or {}
    for field in ["type", "strength", "certainty"]:
        val = rec.get(field)
        if val and val != "unspecified":
            parts.append(f"{field}: {val}")

    act = ann_data.get("actions", {}) or {}
    for field in ["drugs", "doses", "routes", "durations", "frequencies",
                  "procedures", "monitoring", "instruments",
                  "preparation_steps", "other_actions"]:
        joined = _join(act.get(field))
        if joined:
            parts.append(f"{field}: {joined}")

    # The extractor emits "if"; older payloads used "if_".
    logic = ann_data.get("logic", {}) or {}
    if_clauses = _join(logic.get("if") or logic.get("if_"))
    if if_clauses:
        parts.append(f"If: {if_clauses}")
    unless_clauses = _join(logic.get("unless"))
    if unless_clauses:
        parts.append(f"Unless: {unless_clauses}")

    timing = _join(ann_data.get("timing"))
    if timing:
        parts.append(f"Timing: {timing}")

    evidence_parts: list[str] = []
    for evidence in ann_data.get("evidence", []) or []:
        if not isinstance(evidence, dict):
            continue
        ev_text = evidence.get("canonical_text") or evidence.get("text")
        if isinstance(ev_text, str) and ev_text.strip():
            evidence_parts.append(ev_text.strip())
    evidence_text = _join(evidence_parts[:4])
    if evidence_text:
        parts.append(f"Evidence: {evidence_text}")

    return "\n".join(parts)


def _annotation_page(ann_data: dict[str, Any], evidence_data: dict[str, Any]) -> int | None:
    """Resolve the page number for an annotation, preferring explicit evidence."""
    for source in (evidence_data.get("evidence"), ann_data.get("evidence")):
        if source:
            page = source[0].get("page")
            if page is not None:
                return page
    return (ann_data.get("source", {}) or {}).get("page")


def _norm(text: str) -> str:
    """Normalize whitespace for search."""
    import re

    return re.sub(r"\s+", " ", text).strip()


# ── main indexing ─────────────────────────────────────────────────────────────


def build_indexes(
    db_file: str = "uke_database.db",
    force: bool = False,
    trace: TraceContext | None = None,
) -> dict[str, int]:
    """Create or update indexes from the ``rag_export_ready`` database view.

    This is the RAG contract: the chatbot indexes only annotations that the
    database marks as eligible, with conflicts, rejected rules, unfinished
    edits, deleted documents, and unprocessed documents already filtered out.
    """
    t0 = time.time()
    conn = sqlite3.connect(db_file, timeout=30.0)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    _ensure_chatbot_tables(cursor, conn)

    stats: dict[str, int] = {"fts5_inserted": 0, "fts5_deleted": 0, "vectors_indexed": 0}

    with _INDEX_LOCK:
        if force:
            stats["fts5_deleted"] = cursor.execute(
                "SELECT COUNT(*) FROM chatbot_chunks"
            ).fetchone()[0]
            # Never touch the fts5 shadow tables directly — deleting from the
            # virtual table lets FTS5 keep its own bookkeeping consistent.
            cursor.execute("DELETE FROM chatbot_chunks")
            cursor.execute("DELETE FROM chatbot_fts")
            conn.commit()
            _reset_faiss()
        else:
            # Rehydrate vectors indexed by a previous process, otherwise the
            # in-memory index would only ever hold this run's additions.
            load_faiss_from_db(db_file)

        records = _collect_rag_export_chunks(cursor)

        if records:
            _persist_chunks(cursor, records)
            conn.commit()
            stats["fts5_inserted"] = len(records)
            stats["vectors_indexed"] = _embed_and_store(cursor, records)
            conn.commit()

        # Chunks indexed while no embedding model was reachable would otherwise
        # never get vectors, since incremental runs only visit new documents.
        stats["vectors_backfilled"] = _backfill_embeddings(cursor)
        conn.commit()

        # The in-memory index now matches what is on disk, so queries in this
        # process can skip rehydrating it.
        global _FAISS_LOADED_FROM
        _FAISS_LOADED_FROM = db_file

    conn.close()

    index_ms = (time.time() - t0) * 1000
    if trace:
        trace_ingestion(
            trace,
            fts5_inserted=stats.get("fts5_inserted", 0),
            fts5_deleted=stats.get("fts5_deleted", 0),
            vectors_indexed=stats.get("vectors_indexed", 0),
            force=force,
            index_ms=index_ms,
        )

    return stats


def _collect_rag_export_chunks(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
    """Build chunk records for every eligible row in ``rag_export_ready``."""
    rows = cursor.execute(
        """
        SELECT id, document_id, recommendation_type, final_data, final_source,
               acceptance_level, confirmed_count, rag_updated_at, filename, doc_type
        FROM rag_export_ready
        WHERE id NOT IN (
            SELECT annotation_id FROM chatbot_chunks WHERE annotation_id IS NOT NULL
        )
        """
    ).fetchall()

    records: list[dict[str, Any]] = []
    skipped = 0
    for ann in rows:
        try:
            ann_data = json.loads(ann["final_data"]) if ann["final_data"] else {}
        except json.JSONDecodeError:
            skipped += 1
            continue

        text_block = _norm(_annotation_to_text(ann_data))
        if not text_block:
            skipped += 1
            continue

        src = ann_data.get("source", {}) or {}
        section = src.get("section", "") or ""
        text_span = src.get("text_span", "") or ""
        page = _annotation_page(ann_data, {})
        filename = ann["filename"] or src.get("document_id") or ann["document_id"]
        doc_type = ann["doc_type"] or src.get("document_type") or ""
        recommendation_type = ann["recommendation_type"] or (
            ann_data.get("recommendation", {}) or {}
        ).get("type", "")
        acceptance_level = ann["acceptance_level"] or "default"
        confirmed_count = int(ann["confirmed_count"] or 0)
        chunk_header = (
            f"Document: {filename}\n"
            f"Document type: {doc_type}\n"
            f"Recommendation type: {recommendation_type}\n"
            f"Acceptance level: {acceptance_level}\n"
            f"Confirmed count: {confirmed_count}\n"
            f"Section: {section}"
        )
        if text_span:
            chunk_header = f"{chunk_header}\nSource focus: {text_span}"

        for i, chunk in enumerate(_chunk_text(text_block)):
            chunk_text = _norm(f"{chunk_header}\n{chunk}")
            records.append({
                "chunk_id": f"{ann['id']}_rag_{i}",
                "document_id": ann["document_id"],
                "annotation_id": ann["id"],
                "chunk_type": "rag_annotation",
                "chunk_text": chunk_text,
                "page": page,
                "section": section,
                "source_excerpt": text_span or chunk_text[:200],
                "filename": filename,
                "doc_type": doc_type,
                "acceptance_level": acceptance_level,
                "confirmed_count": confirmed_count,
                "final_source": ann["final_source"],
                "rag_updated_at": ann["rag_updated_at"],
                "recommendation_type": recommendation_type,
            })

    if skipped:
        logger.warning("Skipped %d RAG export rows with no indexable text", skipped)
    logger.info("Collected %d chunks from %d RAG export rows", len(records), len(rows))
    return records


def _persist_chunks(cursor: sqlite3.Cursor, records: list[dict[str, Any]]) -> None:
    """Write chunk records to the chunk table and the FTS5 index."""
    for rec in records:
        cursor.execute("DELETE FROM chatbot_fts WHERE chunk_id = ?", (rec["chunk_id"],))

    cursor.executemany(
        """INSERT OR REPLACE INTO chatbot_chunks
           (id, document_id, annotation_id, chunk_type, chunk_text, page,
            section, source_excerpt, filename, doc_type, acceptance_level,
            confirmed_count, final_source, rag_updated_at, recommendation_type)
           VALUES (:chunk_id, :document_id, :annotation_id, :chunk_type, :chunk_text,
                   :page, :section, :source_excerpt, :filename, :doc_type,
                   :acceptance_level, :confirmed_count, :final_source,
                   :rag_updated_at, :recommendation_type)""",
        records,
    )
    cursor.executemany(
        """INSERT INTO chatbot_fts
           (chunk_id, document_id, chunk_type, chunk_text, section, page,
            source_excerpt, annotation_id)
           VALUES (:chunk_id, :document_id, :chunk_type, :chunk_text, :section,
                   :page, :source_excerpt, :annotation_id)""",
        records,
    )


def _embed_and_store(cursor: sqlite3.Cursor, records: list[dict[str, Any]]) -> int:
    """Embed chunk records in batches, persist the vectors, and extend FAISS.

    Vectors are stored as float32 blobs on ``chatbot_chunks`` so the FAISS
    index can be rebuilt on the next process start.
    """
    if _get_embedder() is None:
        return 0

    texts = [r["chunk_text"] for r in records]
    vectors: list[np.ndarray] = []
    for start in range(0, len(texts), _EMBED_BATCH):
        batch = _embed(texts[start:start + _EMBED_BATCH])
        if batch is None:
            return 0
        vectors.extend(np.asarray(batch, dtype=np.float32))
        logger.info("Embedded %d/%d chunks", min(start + _EMBED_BATCH, len(texts)), len(texts))

    cursor.executemany(
        "UPDATE chatbot_chunks SET embedding = ?, embedding_model = ? WHERE id = ?",
        [
            (vec.tobytes(), _EMBED_MODEL_NAME, rec["chunk_id"])
            for vec, rec in zip(vectors, records)
        ],
    )

    dim = len(vectors[0])
    index = _get_faiss(dim)
    if index is None:
        return 0
    if index.d != dim:
        # Embedding model changed under an index built for a different width.
        logger.warning("Rebuilding FAISS index: dim %d -> %d", index.d, dim)
        _reset_faiss(dim)
        index = _get_faiss(dim)
    index.add(np.ascontiguousarray(np.stack(vectors)))
    _FAISS_MAP.extend(
        {k: v for k, v in rec.items() if k != "chunk_text"} for rec in records
    )
    logger.info("Added %d vectors to FAISS (total=%d)", len(vectors), index.ntotal)
    return len(vectors)


# Identifier columns are UNINDEXED so a query term cannot match a chunk merely
# because it appears in that chunk's document id, filename or type.
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chatbot_fts USING fts5(
    chunk_id UNINDEXED,
    document_id UNINDEXED,
    chunk_type UNINDEXED,
    chunk_text,
    section,
    page UNINDEXED,
    source_excerpt,
    annotation_id UNINDEXED,
    tokenize='porter unicode61'
)
"""


def _migrate_fts_schema(cursor: sqlite3.Cursor, conn: sqlite3.Connection) -> None:
    """Recreate the FTS5 table if it predates the current schema.

    The table is derived data, so it can be rebuilt from ``chatbot_chunks``
    without re-running any extraction or embedding.
    """
    row = cursor.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='chatbot_fts'"
    ).fetchone()
    if row and "UNINDEXED" in (row[0] or ""):
        return

    logger.info("Migrating chatbot_fts to the current schema")
    cursor.execute("DROP TABLE IF EXISTS chatbot_fts")
    cursor.execute(FTS_SCHEMA)
    cursor.execute(
        """INSERT INTO chatbot_fts
           (chunk_id, document_id, chunk_type, chunk_text, section, page,
            source_excerpt, annotation_id)
           SELECT id, document_id, chunk_type, chunk_text, section, page,
                  source_excerpt, annotation_id
           FROM chatbot_chunks"""
    )
    conn.commit()
    logger.info("Rebuilt chatbot_fts with %d rows", cursor.rowcount)


def _backfill_embeddings(cursor: sqlite3.Cursor) -> int:
    """Embed any indexed chunk that has no vector for the current model."""
    if _get_embedder() is None:
        return 0

    rows = cursor.execute(
        """SELECT id, document_id, annotation_id, chunk_type, chunk_text,
                  page, section, source_excerpt, filename, doc_type,
                  acceptance_level, confirmed_count, final_source,
                  rag_updated_at, recommendation_type
           FROM chatbot_chunks
           WHERE embedding IS NULL OR embedding_model IS NOT ?""",
        (_EMBED_MODEL_NAME,),
    ).fetchall()
    if not rows:
        return 0

    logger.info("Backfilling embeddings for %d existing chunks", len(rows))
    records = []
    for row in rows:
        rec = dict(row)
        rec["chunk_id"] = rec.pop("id")
        records.append(rec)
    return _embed_and_store(cursor, records)


def _ensure_chatbot_tables(cursor: sqlite3.Cursor, conn: sqlite3.Connection) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS chatbot_chunks (
            id TEXT PRIMARY KEY,
            document_id TEXT,
            annotation_id TEXT,
            chunk_type TEXT NOT NULL,
            chunk_text TEXT NOT NULL,
            page INTEGER,
            section TEXT,
            source_excerpt TEXT,
            filename TEXT,
            doc_type TEXT,
            acceptance_level TEXT DEFAULT 'default',
            confirmed_count INTEGER DEFAULT 0,
            final_source TEXT,
            rag_updated_at DATETIME,
            recommendation_type TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cursor.execute(FTS_SCHEMA)
    _migrate_fts_schema(cursor, conn)

    # Schema evolution
    cols = {r[1] for r in cursor.execute("PRAGMA table_info(chatbot_chunks)").fetchall()}
    if "source_excerpt" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN source_excerpt TEXT")
    if "embedding" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN embedding BLOB")
    if "embedding_model" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN embedding_model TEXT")
    if "filename" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN filename TEXT")
    if "doc_type" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN doc_type TEXT")
    if "acceptance_level" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN acceptance_level TEXT DEFAULT 'default'")
    if "confirmed_count" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN confirmed_count INTEGER DEFAULT 0")
    if "final_source" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN final_source TEXT")
    if "rag_updated_at" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN rag_updated_at DATETIME")
    if "recommendation_type" not in cols:
        cursor.execute("ALTER TABLE chatbot_chunks ADD COLUMN recommendation_type TEXT")

    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_chatbot_chunks_annotation "
        "ON chatbot_chunks(annotation_id)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_chatbot_chunks_doc_type "
        "ON chatbot_chunks(document_id, chunk_type)"
    )
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_chatbot_chunks_rag_trust "
        "ON chatbot_chunks(acceptance_level, confirmed_count)"
    )
    conn.commit()
