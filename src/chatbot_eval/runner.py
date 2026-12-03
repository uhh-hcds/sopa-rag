"""Run ground-truth Q&A tests against the clinical annotation chatbot."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from src.chatbot.answerer import generate_answer
from src.chatbot.indexer import build_indexes
from src.chatbot.intent import classify_intent, get_casual_response
from src.chatbot.retriever import _fts5_search, hybrid_search
from src.chatbot_eval.ground_truth import GroundTruthCase, load_ground_truth
from src.chatbot_eval.metrics import score_case, summarize_results
from src.chatbot_eval.pdf_report import write_pdf_report
from src.chatbot_eval.retrieval_audit import add_retrieval_audit_fields


def run_evaluation(
    ground_truth_path: str | Path,
    *,
    db_file: str | Path = "uke_database.db",
    output_dir: str | Path = "outputs/chatbot_eval",
    limit: int | None = None,
    top_k: int = 8,
    force_reindex: bool = False,
    retrieval_only: bool = False,
    api_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Evaluate the chatbot on the ground-truth Q&A workbook."""
    if api_url:
        os.environ["CHATBOT_API_URL"] = api_url
    if model:
        os.environ["CHATBOT_MODEL"] = model
    os.environ["CHATBOT_TOP_K"] = str(top_k)

    db_path = Path(db_file)
    if not db_path.exists():
        raise FileNotFoundError(db_path)

    cases = load_ground_truth(ground_truth_path, limit=limit)
    if not cases:
        raise ValueError("No usable ground-truth Q&A rows were found.")

    _validate_database(db_path)
    index_stats = build_indexes(str(db_path), force=force_reindex)

    run_dir = _make_run_dir(output_dir)
    results: list[dict[str, Any]] = []

    print(f"Loaded ground-truth cases: {len(cases)}")
    print(f"Database: {db_path}")
    print(f"Output: {run_dir}")
    print(f"Index stats: {index_stats}")

    for pos, case in enumerate(cases, start=1):
        print(f"[{pos}/{len(cases)}] {case.qa_id}: {case.question[:90]}")
        result = _evaluate_one_case(
            case,
            db_file=str(db_path),
            top_k=top_k,
            retrieval_only=retrieval_only,
        )
        results.append(result)

    audit_summary = add_retrieval_audit_fields(results, db_file=str(db_path))
    summary = summarize_results(results)
    summary.update(
        {
            "ground_truth_file": str(ground_truth_path),
            "db_file": str(db_path),
            "output_dir": str(run_dir),
            "retrieval_only": retrieval_only,
            "top_k": top_k,
            "index_stats": index_stats,
            **audit_summary,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    )

    _write_json(run_dir / "results.json", results)
    _write_csv(run_dir / "results.csv", results)
    _write_json(run_dir / "summary.json", summary)
    _write_report(run_dir / "report.md", summary, results)
    write_pdf_report(run_dir / "report.pdf", summary, results)

    print("")
    print("Evaluation complete.")
    print(f"Total cases: {summary['total_cases']}")
    print(f"Answered cases: {summary['answered_cases']}")
    print(f"Error cases: {summary['error_cases']}")
    print(f"Mean RAG reliability score: {summary['mean_auto_rag_reliability_score']}")
    print(f"Report: {run_dir / 'report.md'}")
    print(f"PDF report: {run_dir / 'report.pdf'}")
    return summary


def _evaluate_one_case(
    case: GroundTruthCase,
    *,
    db_file: str,
    top_k: int,
    retrieval_only: bool,
) -> dict[str, Any]:
    retrieved_chunks: list[dict[str, Any]] = []
    answer = ""
    citations: list[dict[str, Any]] = []
    error = ""
    intent = classify_intent(case.question)

    try:
        if intent == "casual":
            answer = get_casual_response(case.question)
        else:
            retrieved_chunks = _retrieve(case.question, db_file=db_file, top_k=top_k)
            if retrieval_only:
                answer = ""
                citations = _source_refs(retrieved_chunks)
            elif not retrieved_chunks:
                answer = (
                    "I could not find relevant information in the approved "
                    "annotations to answer your question."
                )
            else:
                generated = generate_answer(
                    question=case.question,
                    chunks=retrieved_chunks,
                    chat_history=[],
                )
                answer = generated.get("answer", "")
                citations = generated.get("citations", []) or []
    except Exception as exc:
        error = str(exc)

    metrics = score_case(
        case,
        answer,
        citations,
        retrieved_chunks,
        error=error,
    )

    return {
        **case.to_dict(),
        "intent": intent,
        "answer": answer,
        "error": error,
        "retrieved_sources": _source_refs(retrieved_chunks),
        "citations": citations,
        **metrics,
    }


def _retrieve(question: str, *, db_file: str, top_k: int) -> list[dict[str, Any]]:
    try:
        return hybrid_search(question, db_file=db_file, top_k=top_k)
    except (ImportError, ModuleNotFoundError):
        return _fts5_search(question, db_file, limit=max(top_k * 2, 15))


def _source_refs(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for chunk in chunks:
        refs.append(
            {
                "document_name": chunk.get("filename") or chunk.get("document_id"),
                "page": chunk.get("page"),
                "annotation_id": chunk.get("annotation_id"),
                "recommendation_type": chunk.get("recommendation_type"),
                "acceptance_level": chunk.get("acceptance_level"),
                "confirmed_count": chunk.get("confirmed_count"),
                "score": chunk.get("score"),
            }
        )
    return refs


def _validate_database(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        required = {
            "rag_export_ready": "view",
            "ai_annotations": "table",
        }
        rows = conn.execute(
            "SELECT name, type FROM sqlite_master WHERE name IN (?, ?)",
            tuple(required.keys()),
        ).fetchall()
        found = {name: kind for name, kind in rows}
        missing = [name for name in required if name not in found]
        if missing:
            raise RuntimeError(
                "Database is missing required RAG object(s): "
                + ", ".join(missing)
                + ". Start the app once or update the database schema first."
            )

        eligible_count = conn.execute("SELECT COUNT(*) FROM rag_export_ready").fetchone()[0]
        if eligible_count == 0:
            raise RuntimeError("rag_export_ready is empty, so the chatbot has no approved context.")
    finally:
        conn.close()


def _make_run_dir(output_dir: str | Path) -> Path:
    root = Path(output_dir)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = root / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames = [
        "qa_id",
        "document_name",
        "document_type",
        "page_number",
        "section",
        "question",
        "ground_truth_answer",
        "answer",
        "intent",
        "error",
        "auto_citation_accuracy",
        "auto_grounding_score",
        "auto_retrieval_hit",
        "auto_retrieval_score",
        "auto_rag_reliability_score",
        "auto_overall_score",
        "retrieved_count",
        "citation_count",
        "auto_retrieval_issue",
        "expected_doc_in_rag",
        "expected_page_in_rag",
        "expected_section_in_rag",
        "best_expected_text_overlap",
        "best_matching_annotation_id",
        "best_matching_annotation_page",
        "manual_correctness",
        "manual_completeness",
        "manual_citation_accuracy",
        "manual_hallucination_check",
        "manual_notes",
        "retrieved_sources",
        "citations",
    ]

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            serializable = dict(row)
            serializable["retrieved_sources"] = json.dumps(
                row.get("retrieved_sources", []),
                ensure_ascii=False,
                default=str,
            )
            serializable["citations"] = json.dumps(
                row.get("citations", []),
                ensure_ascii=False,
                default=str,
            )
            writer.writerow(serializable)


def _write_report(
    path: Path,
    summary: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    weakest = sorted(results, key=lambda r: float(r.get("auto_overall_score") or 0.0))[:10]
    errors = [row for row in results if row.get("error")]

    lines = [
        "# Chatbot Ground Truth Evaluation",
        "",
        "This report evaluates the clinical chatbot against the semester Q&A ground truth.",
        "Automatic scores are triage metrics; final medical correctness should still be reviewed manually.",
        "",
        "## Summary",
        "",
        f"- Total cases: {summary['total_cases']}",
        f"- Answered cases: {summary['answered_cases']}",
        f"- Error cases: {summary['error_cases']}",
        f"- Mean RAG reliability score: {summary['mean_auto_rag_reliability_score']}",
        f"- Mean citation accuracy: {summary['mean_auto_citation_accuracy']}",
        f"- Mean grounding score: {summary['mean_auto_grounding_score']}",
        f"- Retrieval hit rate: {summary['retrieval_hit_rate']}",
        f"- Retrieval only: {summary['retrieval_only']}",
        f"- Eligible annotation sources: {summary.get('eligible_sources', 0)}",
        "",
        "## Metrics",
        "",
        "- `auto_citation_accuracy`: whether citations point to the expected document and page.",
        "- `auto_grounding_score`: whether the answer is backed by citations or safely says it has no information.",
        "- `auto_retrieval_hit`: whether retrieval found the expected document and page before generation.",
        "- `auto_retrieval_issue`: likely cause when the expected document/page was not retrieved.",
        "- `auto_rag_reliability_score`: average of retrieval score, citation accuracy, and grounding score.",
        "- `auto_overall_score`: same as `auto_rag_reliability_score`.",
        "- Manual columns in `results.csv` are intentionally blank for human review.",
        "",
        "## Retrieval Miss Audit",
        "",
        "| Issue | Count |",
        "|---|---:|",
    ]

    for issue, count in sorted(
        (summary.get("retrieval_issue_counts") or {}).items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        lines.append(f"| {_md_cell(issue)} | {count} |")

    lines.extend(
        [
            "",
        "## Lowest Automatic Scores",
        "",
        "| QA ID | RAG Reliability | Citation | Retrieval hit | Question |",
        "|---|---:|---:|---|---|",
        ]
    )

    for row in weakest:
        question = _md_cell(str(row.get("question", ""))[:120])
        lines.append(
            "| {qa_id} | {overall} | {citation} | {hit} | {question} |".format(
                qa_id=_md_cell(row.get("qa_id", "")),
                overall=row.get("auto_overall_score", ""),
                citation=row.get("auto_citation_accuracy", ""),
                hit=row.get("auto_retrieval_hit", ""),
                question=question,
            )
        )

    if errors:
        lines.extend(
            [
                "",
                "## Error Cases",
                "",
                "| QA ID | Error |",
                "|---|---|",
            ]
        )
        for row in errors[:20]:
            lines.append(
                f"| {_md_cell(row.get('qa_id', ''))} | {_md_cell(row.get('error', ''))} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the clinical chatbot with the ground-truth Q&A workbook."
    )
    parser.add_argument(
        "--ground-truth",
        default="data/ground_truth/rag_ground_truth_qa.xlsx",
        help="Path to the ground-truth Q&A .xlsx or .csv file.",
    )
    parser.add_argument(
        "--db",
        default="uke_database.db",
        help="Path to the SQLite database containing rag_export_ready.",
    )
    parser.add_argument(
        "--output",
        default="outputs/chatbot_eval",
        help="Folder where evaluation run outputs will be created.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional number of rows to evaluate.")
    parser.add_argument("--top-k", type=int, default=8, help="Number of retrieved chunks per question.")
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Rebuild chatbot search indexes before evaluation.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only test retrieval and citations; do not call the model endpoint.",
    )
    parser.add_argument("--api-url", default=None, help="Override CHATBOT_API_URL for this run.")
    parser.add_argument("--model", default=None, help="Override CHATBOT_MODEL for this run.")
    args = parser.parse_args()

    run_evaluation(
        ground_truth_path=args.ground_truth,
        db_file=args.db,
        output_dir=args.output,
        limit=args.limit,
        top_k=args.top_k,
        force_reindex=args.force_reindex,
        retrieval_only=args.retrieval_only,
        api_url=args.api_url,
        model=args.model,
    )


if __name__ == "__main__":
    main()
