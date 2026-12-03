"""Audit retrieval misses against the RAG-ready annotation view."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EligibleSource:
    annotation_id: str
    document_name: str
    normalized_document: str
    page: int | None
    section: str
    text: str


def add_retrieval_audit_fields(
    results: list[dict[str, Any]],
    *,
    db_file: str,
) -> dict[str, Any]:
    """Annotate results with likely retrieval-miss causes.

    This helps distinguish weak retrieval from ground-truth rows that point to
    pages or sections that are not represented in ``rag_export_ready``.
    """
    sources = _load_eligible_sources(db_file)
    by_doc: dict[str, list[EligibleSource]] = defaultdict(list)
    by_doc_page: dict[tuple[str, int | None], list[EligibleSource]] = defaultdict(list)
    for source in sources:
        by_doc[source.normalized_document].append(source)
        by_doc_page[(source.normalized_document, source.page)].append(source)

    issue_counts: Counter[str] = Counter()

    for row in results:
        if row.get("auto_retrieval_hit"):
            row.update(
                {
                    "auto_retrieval_issue": "",
                    "expected_doc_in_rag": True,
                    "expected_page_in_rag": True,
                    "expected_section_in_rag": True,
                    "best_expected_text_overlap": 1.0,
                    "best_matching_annotation_id": "",
                    "best_matching_annotation_page": row.get("page_number"),
                }
            )
            continue

        audit = _audit_miss(row, by_doc=by_doc, by_doc_page=by_doc_page)
        row.update(audit)
        issue_counts[audit["auto_retrieval_issue"]] += 1

    return {
        "eligible_sources": len(sources),
        "retrieval_issue_counts": dict(issue_counts),
    }


def _audit_miss(
    row: dict[str, Any],
    *,
    by_doc: dict[str, list[EligibleSource]],
    by_doc_page: dict[tuple[str, int | None], list[EligibleSource]],
) -> dict[str, Any]:
    expected_doc = _normalize_doc_name(row.get("document_name", ""))
    expected_page = _parse_int(row.get("page_number"))
    expected_section = _normalize_text(row.get("section", ""))
    expected_tokens = _content_tokens(
        row.get("ground_truth_answer") or row.get("source_text") or ""
    )

    doc_sources = by_doc.get(expected_doc, [])
    page_sources = by_doc_page.get((expected_doc, expected_page), [])
    section_sources = [
        source
        for source in doc_sources
        if expected_section and expected_section in _normalize_text(source.section)
    ]
    best_source, best_overlap = _best_text_overlap(expected_tokens, doc_sources)

    expected_doc_in_rag = bool(doc_sources)
    expected_page_in_rag = bool(page_sources)
    expected_section_in_rag = bool(section_sources)

    if not expected_doc_in_rag:
        issue = "expected_document_not_in_rag_export"
    elif not expected_page_in_rag:
        issue = "expected_page_has_no_eligible_annotation"
    elif best_overlap < 0.2:
        issue = "expected_answer_text_weak_or_missing"
    elif expected_section and not expected_section_in_rag:
        issue = "section_label_mismatch"
    elif _is_generic_question(row.get("question", "")):
        issue = "generic_question_ranking_problem"
    else:
        issue = "retrieval_ranking_problem"

    return {
        "auto_retrieval_issue": issue,
        "expected_doc_in_rag": expected_doc_in_rag,
        "expected_page_in_rag": expected_page_in_rag,
        "expected_section_in_rag": expected_section_in_rag,
        "best_expected_text_overlap": round(best_overlap, 3),
        "best_matching_annotation_id": best_source.annotation_id if best_source else "",
        "best_matching_annotation_page": best_source.page if best_source else "",
    }


def _load_eligible_sources(db_file: str) -> list[EligibleSource]:
    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT id, filename, final_data FROM rag_export_ready").fetchall()
    finally:
        conn.close()

    sources: list[EligibleSource] = []
    for row in rows:
        data = _load_json(row["final_data"])
        source = data.get("source") or {}
        display = data.get("display") or {}
        evidence = data.get("evidence") or []
        evidence_text = " ".join(
            str(item.get("text") or item.get("canonical_text") or "")
            for item in evidence
            if isinstance(item, dict)
        )

        document_name = row["filename"] or source.get("document_id") or ""
        text = " ".join(
            [
                str(source.get("text_span") or ""),
                str(source.get("context_text") or ""),
                str(display.get("summary") or ""),
                evidence_text,
            ]
        )
        sources.append(
            EligibleSource(
                annotation_id=row["id"],
                document_name=document_name,
                normalized_document=_normalize_doc_name(document_name),
                page=_parse_int(source.get("page")),
                section=str(source.get("section") or ""),
                text=text,
            )
        )
    return sources


def _best_text_overlap(
    expected_tokens: set[str],
    sources: list[EligibleSource],
) -> tuple[EligibleSource | None, float]:
    best_source: EligibleSource | None = None
    best_overlap = 0.0
    for source in sources:
        source_tokens = _content_tokens(source.text)
        overlap = len(expected_tokens & source_tokens) / max(len(expected_tokens), 1)
        if overlap > best_overlap:
            best_source = source
            best_overlap = overlap
    return best_source, best_overlap


def _is_generic_question(question: str) -> bool:
    normalized = _normalize_text(question)
    generic_markers = (
        "welche information enthalt die quelle im abschnitt",
        "welche empfehlung oder regel wird im abschnitt",
        "welche referenz bzw zitierte quelle behandelt diesen punkt",
        "wofur steht die abkurzung",
    )
    return any(marker in normalized for marker in generic_markers)


def _content_tokens(text: str) -> set[str]:
    normalized = _normalize_text(text)
    return {
        token
        for token in re.findall(r"[a-z0-9]+", normalized)
        if len(token) >= 3 and token not in _STOPWORDS
    }


def _normalize_doc_name(value: Any) -> str:
    text = str(value or "").replace("\\", "/").split("/")[-1].strip().lower()
    return text.removesuffix(".pdf")


def _normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(str(value).strip()))
    except ValueError:
        return None


def _load_json(value: Any) -> dict[str, Any]:
    try:
        data = json.loads(value or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


_STOPWORDS = frozenset(
    """
    aber alle als am an auch auf aus bei beim bis da das dass dem den der des die
    diese diesem diesen dieser dieses ein eine einem einen einer eines fuer fur
    im in ist keine keinen mit nach nicht noch nur oder ohne sich sie sind soll
    sollen sollte sollten und vom von vor wann war was welche welchem welchen
    welcher welches wenn wie wird wofuer zum zur
    a about after all also an and are as at be before by can could do does for
    from has have how in is it its may must of on or should the to under was
    what when where which who why with would
    """.split()
)
