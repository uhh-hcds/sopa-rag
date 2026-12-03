"""Automatic, lightweight metrics for chatbot Q&A evaluation."""

from __future__ import annotations

import math
from typing import Any

from .ground_truth import GroundTruthCase


_NO_ANSWER_MARKERS = (
    "could not find relevant information",
    "doesn't contain the answer",
    "does not contain the answer",
    "keine relevanten informationen",
    "nicht in den annotationen",
    "nicht genug information",
)


def score_case(
    case: GroundTruthCase,
    answer: str,
    citations: list[dict[str, Any]],
    retrieved_chunks: list[dict[str, Any]],
    *,
    error: str = "",
) -> dict[str, Any]:
    """Return automatic evaluation metrics for one Q&A result.

    These metrics are deliberately transparent heuristics. The output keeps
    blank manual columns so a reviewer can later assign final 0-1 scores.
    """
    citation_accuracy = _citation_accuracy(case, citations)
    grounding_score = _grounding_score(answer, citations, error)
    retrieval_hit = _retrieval_hit(case, retrieved_chunks)

    retrieval_score = 1.0 if retrieval_hit else 0.0

    # The automatic score focuses on the core RAG requirements: did retrieval
    # find the expected source, did the answer cite it correctly, and did the
    # answer stay grounded?
    rag_reliability = _mean([retrieval_score, citation_accuracy, grounding_score])

    return {
        "auto_citation_accuracy": round(citation_accuracy, 3),
        "auto_grounding_score": round(grounding_score, 3),
        "auto_retrieval_hit": retrieval_hit,
        "auto_retrieval_score": round(retrieval_score, 3),
        "auto_rag_reliability_score": round(rag_reliability, 3),
        "auto_overall_score": round(rag_reliability, 3),
        "retrieved_count": len(retrieved_chunks),
        "citation_count": len(citations),
        "manual_correctness": "",
        "manual_completeness": "",
        "manual_citation_accuracy": "",
        "manual_hallucination_check": "",
        "manual_notes": "",
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate automatic metrics across all evaluated questions."""
    total = len(results)
    if total == 0:
        return {
            "total_cases": 0,
            "answered_cases": 0,
            "error_cases": 0,
            "mean_auto_overall_score": 0.0,
            "mean_auto_rag_reliability_score": 0.0,
            "mean_auto_citation_accuracy": 0.0,
            "mean_auto_grounding_score": 0.0,
            "retrieval_hit_rate": 0.0,
        }

    answered = sum(1 for row in results if row.get("answer") and not row.get("error"))
    errors = sum(1 for row in results if row.get("error"))
    retrieval_hits = sum(1 for row in results if row.get("auto_retrieval_hit"))

    return {
        "total_cases": total,
        "answered_cases": answered,
        "error_cases": errors,
        "mean_auto_overall_score": _avg(results, "auto_overall_score"),
        "mean_auto_rag_reliability_score": _avg(results, "auto_rag_reliability_score"),
        "mean_auto_citation_accuracy": _avg(results, "auto_citation_accuracy"),
        "mean_auto_grounding_score": _avg(results, "auto_grounding_score"),
        "retrieval_hit_rate": round(retrieval_hits / total, 3),
    }


def _citation_accuracy(
    case: GroundTruthCase,
    citations: list[dict[str, Any]],
) -> float:
    if not citations:
        return 0.0

    expected_doc = _normalize_doc_name(case.document_name)
    expected_page = case.page_number
    best = 0.0

    for citation in citations:
        doc = _normalize_doc_name(
            citation.get("document_name") or citation.get("document_id") or ""
        )
        page = _parse_int(citation.get("page"))
        doc_match = bool(expected_doc and doc == expected_doc)
        page_match = expected_page is not None and page == expected_page

        if doc_match and page_match:
            best = max(best, 1.0)
        elif doc_match:
            best = max(best, 0.7)
        elif page_match:
            best = max(best, 0.4)

    return best


def _grounding_score(answer: str, citations: list[dict[str, Any]], error: str) -> float:
    if error:
        return 0.0
    text = (answer or "").lower()
    if any(marker in text for marker in _NO_ANSWER_MARKERS):
        return 0.5
    if citations:
        return 1.0
    return 0.0


def _retrieval_hit(
    case: GroundTruthCase,
    retrieved_chunks: list[dict[str, Any]],
) -> bool:
    expected_doc = _normalize_doc_name(case.document_name)
    expected_page = case.page_number
    if not expected_doc:
        return False

    for chunk in retrieved_chunks:
        doc = _normalize_doc_name(chunk.get("filename") or chunk.get("document_id") or "")
        page = _parse_int(chunk.get("page"))
        if doc == expected_doc and (expected_page is None or page == expected_page):
            return True
    return False


def _normalize_doc_name(value: str) -> str:
    text = (value or "").replace("\\", "/").split("/")[-1].strip().lower()
    return text.removesuffix(".pdf")


def _parse_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(str(value).strip()))
    except ValueError:
        return None


def _avg(results: list[dict[str, Any]], key: str) -> float:
    values = [float(row.get(key) or 0.0) for row in results]
    return round(sum(values) / max(len(values), 1), 3)


def _mean(values: list[float]) -> float:
    filtered = [v for v in values if not math.isnan(v)]
    return sum(filtered) / max(len(filtered), 1)
