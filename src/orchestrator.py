"""
Upload pipeline: PDF -> conversion JSON (+ images). Rule extraction later.

Disk layout (key = document_id = pdf stem):
  uploads/{document_id}.pdf
  data/conversion_output/{document_id}.json
  data/conversion_output/images/{document_id}/
  annotated/annotation/{document_id}.json   (future rule_extracter)
  annotated/evidence/{document_id}.json
  annotated/rejected/{document_id}.json

UI reads SQLite `documents` + `ai_annotations`, not annotated/ at runtime.
After rule_extracter: run database_seeder or add sync here.

Only persist output paths after the corresponding file/directory exists.
"""

from __future__ import annotations

import json
import sqlite3
import traceback
from pathlib import Path
from typing import Any

from app.pdf_highlighter import highlight_annotation
from src.converter.pdf_to_json_md import convert_pdf
from src.rule_extracter.annotator.main import run_backend_annotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_FILE = PROJECT_ROOT / "uke_database.db"
CONVERSION_OUTPUT_DIR = PROJECT_ROOT / "data" / "conversion_output"
ANNOTATED_DIR = PROJECT_ROOT / "annotated"
ANNOTATION_LOG_DIR = ANNOTATED_DIR / "log"
HIGHLIGHT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "annotations_highlights"


def ensure_pdf_documents_table(cursor: sqlite3.Cursor) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS pdf_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id TEXT UNIQUE NOT NULL,
            pdf_name TEXT,
            pdf_path TEXT,
            pdf_type TEXT,
            converted_json_path TEXT,
            annotated_json_path TEXT,
            evidence_json_path TEXT,
            rejected_json_path TEXT,
            annotation_log_path TEXT,
            highlight_summary_path TEXT,
            is_deleted INTEGER DEFAULT 0
        )
        """
    )
    columns = {row[1] for row in cursor.execute("PRAGMA table_info(pdf_documents)").fetchall()}
    if "pdf_key" in columns and "document_id" not in columns:
        cursor.execute("ALTER TABLE pdf_documents RENAME COLUMN pdf_key TO document_id")
        columns.remove("pdf_key")
        columns.add("document_id")
    if "is_deleted" not in columns:
        cursor.execute("ALTER TABLE pdf_documents ADD COLUMN is_deleted INTEGER DEFAULT 0")
    if "highlight_summary_path" not in columns:
        cursor.execute("ALTER TABLE pdf_documents ADD COLUMN highlight_summary_path TEXT")


def pipeline_output_paths(document_id: str) -> dict[str, Path]:
    return {
        "annotated_json_path": ANNOTATED_DIR / "annotation" / f"{document_id}.json",
        "evidence_json_path": ANNOTATED_DIR / "evidence" / f"{document_id}.json",
        "rejected_json_path": ANNOTATED_DIR / "rejected" / f"{document_id}.json",
        "annotation_log_path": ANNOTATION_LOG_DIR / f"{document_id}.log",
    }


def existing_output_paths(document_id: str) -> dict[str, Path]:
    return {key: path for key, path in pipeline_output_paths(document_id).items() if path.is_file()}


def upsert_pdf_document(conn: sqlite3.Connection, **fields: str | Path | None) -> None:
    document_id = str(fields["document_id"])

    def norm(v: str | Path | None) -> str | None:
        if v is None:
            return None
        return str(Path(v).resolve().as_posix())

    conn.execute(
        """
        INSERT INTO pdf_documents (
            document_id, pdf_name, pdf_path, pdf_type,
            converted_json_path, annotated_json_path, evidence_json_path,
            rejected_json_path, annotation_log_path, highlight_summary_path, is_deleted
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
        ON CONFLICT(document_id) DO UPDATE SET
            pdf_name = excluded.pdf_name,
            pdf_path = excluded.pdf_path,
            pdf_type = excluded.pdf_type,
            converted_json_path = COALESCE(excluded.converted_json_path, pdf_documents.converted_json_path),
            annotated_json_path = COALESCE(excluded.annotated_json_path, pdf_documents.annotated_json_path),
            evidence_json_path = COALESCE(excluded.evidence_json_path, pdf_documents.evidence_json_path),
            rejected_json_path = COALESCE(excluded.rejected_json_path, pdf_documents.rejected_json_path),
            annotation_log_path = COALESCE(excluded.annotation_log_path, pdf_documents.annotation_log_path),
            highlight_summary_path = COALESCE(excluded.highlight_summary_path, pdf_documents.highlight_summary_path),
            is_deleted = 0
        """,
        (
            document_id,
            fields.get("pdf_name"),
            norm(fields.get("pdf_path")),
            fields.get("pdf_type"),
            norm(fields.get("converted_json_path")),
            norm(fields.get("annotated_json_path")),
            norm(fields.get("evidence_json_path")),
            norm(fields.get("rejected_json_path")),
            norm(fields.get("annotation_log_path")),
            norm(fields.get("highlight_summary_path")),
        ),
    )


def normalize_annotations_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for value in payload.values():
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def load_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sync_annotations_to_db(conn: sqlite3.Connection, document_id: str, annotation_path: Path, evidence_path: Path) -> int:
    annotations = normalize_annotations_payload(load_json_file(annotation_path))
    evidence_payload = load_json_file(evidence_path) if evidence_path.is_file() else {}
    evidence_by_id = (
        evidence_payload.get("annotations", evidence_payload.get("evidence", {}))
        if isinstance(evidence_payload, dict)
        else {}
    )

    conn.execute("DELETE FROM ai_annotations WHERE document_id = ?", (document_id,))
    inserted = 0
    for rec in annotations:
        rec_id = rec.get("id")
        if not rec_id:
            continue
        unique_rec_id = f"{document_id}_{rec_id}"
        recommendation = rec.get("recommendation", {})
        rec_type = recommendation.get("type", "unspecified") if isinstance(recommendation, dict) else "unspecified"
        evidence_data = evidence_by_id.get(rec_id, {}) if isinstance(evidence_by_id, dict) else {}

        conn.execute(
            """
            INSERT INTO ai_annotations (id, document_id, recommendation_type, annotation_data, evidence_data)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                unique_rec_id,
                document_id,
                rec_type,
                json.dumps(rec, ensure_ascii=False),
                json.dumps(evidence_data, ensure_ascii=False),
            ),
        )
        inserted += 1
    return inserted


def recover_checkpoint_to_outputs(document_id: str) -> dict[str, Path]:
    """Promote a completed late-stage checkpoint without rerunning the PDF/LLM."""
    paths = pipeline_output_paths(document_id)
    checkpoint_path = ANNOTATED_DIR / "recovery" / f"{document_id}.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = load_json_file(checkpoint_path)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema_version") != "annotation-pipeline-recovery-v1"
    ):
        raise ValueError(f"Unsupported recovery checkpoint: {checkpoint_path}")

    payloads = {
        paths["annotated_json_path"]: checkpoint.get("annotations", []),
        paths["evidence_json_path"]: checkpoint.get("evidence", {}),
        paths["rejected_json_path"]: checkpoint.get("rejected", {"rejected": []}),
    }
    for output_path, payload in payloads.items():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(f".{output_path.name}.tmp")
        try:
            temporary_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            temporary_path.replace(output_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
    return {key: path for key, path in paths.items() if path.is_file()}


def recover_document_from_checkpoint(
    document_id: str,
    db_file: str | Path = DB_FILE,
) -> dict[str, Any]:
    """Restore saved annotations to JSON and SQLite without PDF/LLM work."""
    output_paths = recover_checkpoint_to_outputs(document_id)
    annotation_path = output_paths["annotated_json_path"]
    evidence_path = output_paths.get("evidence_json_path", Path())
    checkpoint_path = ANNOTATED_DIR / "recovery" / f"{document_id}.json"

    conn = sqlite3.connect(Path(db_file))
    try:
        inserted_annotations = sync_annotations_to_db(
            conn,
            document_id,
            annotation_path,
            evidence_path,
        )
        if inserted_annotations <= 0:
            raise ValueError(
                f"Recovery checkpoint contains no accepted annotations: {checkpoint_path}"
            )
        conn.execute(
            "UPDATE documents SET status = ?, is_deleted = 0 WHERE id = ?",
            ("processed", document_id),
        )
        conn.execute(
            """
            UPDATE pdf_documents
            SET annotated_json_path = ?, evidence_json_path = ?,
                rejected_json_path = ?, is_deleted = 0
            WHERE document_id = ?
            """,
            (
                str(output_paths["annotated_json_path"].resolve()),
                str(output_paths["evidence_json_path"].resolve()),
                str(output_paths["rejected_json_path"].resolve()),
                document_id,
            ),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    checkpoint_path.unlink(missing_ok=True)
    return {
        "status": "processed",
        "document_id": document_id,
        "inserted_annotations": inserted_annotations,
        "annotated_json_path": str(annotation_path),
        "evidence_json_path": str(evidence_path),
        "rejected_json_path": str(output_paths["rejected_json_path"]),
    }


def run_rule_extraction(document_id: str, pdf_path: Path, converted_json_path: Path, pdf_type: str) -> dict[str, Path]:
    if not converted_json_path.is_file():
        raise FileNotFoundError(converted_json_path)

    paths = pipeline_output_paths(document_id)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    run_backend_annotation(
        pdf_path=str(pdf_path),
        docling_output_dir=str(CONVERSION_OUTPUT_DIR),
        input_json_path=str(converted_json_path),
        annotated_json_path=str(paths["annotated_json_path"]),
        evidence_json_path=str(paths["evidence_json_path"]),
        rejected_json_path=str(paths["rejected_json_path"]),
        annotation_log_path=str(paths["annotation_log_path"]),
        preprocessing_dir=str(PROJECT_ROOT / "outputs" / "temp_vlm_workspace" / document_id),
        document_type=pdf_type,
    )
    return {key: path for key, path in paths.items() if path.is_file()}


def project_relative_path(path: str | Path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def generate_document_highlights(document_id: str, pdf_path: Path) -> dict[str, Any]:
    # Read the public JSON directly. The legacy annotation-store model exposes
    # only one page/bbox and would otherwise discard source.locations.
    annotation_path = pipeline_output_paths(document_id)["annotated_json_path"]
    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)
    records = normalize_annotations_payload(load_json_file(annotation_path))
    document_output_dir = HIGHLIGHT_OUTPUT_DIR / document_id
    recommendations_output_dir = document_output_dir / "rec"
    created = []
    skipped = []

    for record in records:
        record_id = str(record.get("id") or "")
        if not record_id:
            skipped.append({"id": None, "reason": "missing annotation id"})
            continue

        annotation_output_dir = recommendations_output_dir / record_id
        try:
            result = highlight_annotation(pdf_path, record, annotation_output_dir)
        except ValueError as error:
            skipped.append({"id": record_id, "reason": str(error)})
            continue

        source = record.get("source", {}) if isinstance(record.get("source"), dict) else {}
        recommendation = (
            record.get("recommendation", {})
            if isinstance(record.get("recommendation"), dict)
            else {}
        )
        pages = list(result.get("pages", []))
        created.append(
            {
                "id": record_id,
                "type": recommendation.get("type", "unspecified"),
                "section": source.get("section", ""),
                "text_span": source.get("text_span", ""),
                # Keep page for old dashboards and add pages/locations for the
                # multi-page UI and audit trail.
                "page": pages[0] if pages else source.get("page"),
                "pages": pages,
                "locations": result.get("locations", []),
                "location_count": result.get("location_count", 0),
                "page_images": [project_relative_path(path) for path in result["highlighted_page_images"]],
                "highlighted_pdf_path": project_relative_path(result["highlighted_pdf_path"]),
                "debug_json_path": project_relative_path(result["debug_json_path"]),
            }
        )

    summary = {
        "document_key": document_id,
        "pdf_path": str(pdf_path.as_posix()),
        "created_count": len(created),
        "skipped_count": len(skipped),
        "output_dir": project_relative_path(document_output_dir),
        "recommendations_dir": project_relative_path(recommendations_output_dir),
        "highlighted_recommendations": created,
        "skipped": skipped,
    }
    summary_path = document_output_dir / "highlighted_recommendations.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_upload_pipeline(
    document_id: str,
    pdf_path: str | Path,
    pdf_name: str,
    pdf_type: str,
    db_file: str | Path = DB_FILE,
) -> dict:
    pdf_path = Path(pdf_path).resolve()
    db_file = Path(db_file)
    CONVERSION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATION_LOG_DIR.mkdir(parents=True, exist_ok=True)
    HIGHLIGHT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    ensure_pdf_documents_table(cur)
    upsert_pdf_document(
        conn,
        document_id=document_id,
        pdf_name=pdf_name,
        pdf_path=pdf_path,
        pdf_type=pdf_type,
    )
    conn.commit()

    try:
        print(f"[orchestrator] convert {document_id}: {pdf_path}")
        result = convert_pdf(pdf_path, CONVERSION_OUTPUT_DIR)
        output_paths: dict[str, Path] = existing_output_paths(document_id)
        if result.json_path and result.json_path.is_file():
            output_paths["converted_json_path"] = result.json_path

        upsert_pdf_document(
            conn,
            document_id=document_id,
            pdf_name=pdf_name,
            pdf_path=pdf_path,
            pdf_type=pdf_type,
            **output_paths,
        )
        conn.commit()

        if not result.json_path or not result.json_path.is_file():
            raise FileNotFoundError(f"Conversion did not create JSON for {document_id}")

        print(f"[orchestrator] annotate {document_id}: {result.json_path}")
        generated_paths = run_rule_extraction(document_id, pdf_path, result.json_path, pdf_type)
        output_paths.update(generated_paths)

        upsert_pdf_document(
            conn,
            document_id=document_id,
            pdf_name=pdf_name,
            pdf_path=pdf_path,
            pdf_type=pdf_type,
            **output_paths,
        )
        inserted_annotations = 0
        annotation_path = output_paths.get("annotated_json_path")
        evidence_path = output_paths.get("evidence_json_path")
        if annotation_path and annotation_path.is_file():
            inserted_annotations = sync_annotations_to_db(
                conn,
                document_id,
                annotation_path,
                evidence_path if evidence_path else Path(),
            )

        print(f"[orchestrator] highlight {document_id}: {pdf_path}")
        highlight_summary = generate_document_highlights(document_id, pdf_path)
        highlight_summary_path = HIGHLIGHT_OUTPUT_DIR / document_id / "highlighted_recommendations.json"
        upsert_pdf_document(
            conn,
            document_id=document_id,
            pdf_name=pdf_name,
            pdf_path=pdf_path,
            pdf_type=pdf_type,
            **output_paths,
            highlight_summary_path=highlight_summary_path,
        )

        conn.execute("UPDATE documents SET status = ? WHERE id = ?", ("processed", document_id))
        conn.execute(
            "INSERT INTO audit_logs (username, action, target_id, details, can_undo) VALUES (?, ?, ?, ?, ?)",
            (
                "System API",
                "ai_process",
                document_id,
                (
                    f"Conversion, annotation, and highlights done: {result.json_path}; "
                    f"annotations={inserted_annotations}; highlights={highlight_summary['created_count']}"
                ),
                0,
            ),
        )
        conn.commit()
        return {
            "status": "processed",
            "document_id": document_id,
            "converted_json_path": str(result.json_path) if result.json_path else None,
            "images_dir": str(result.images_dir) if result.images_dir else None,
            "annotated_json_path": str(output_paths.get("annotated_json_path")) if output_paths.get("annotated_json_path") else None,
            "evidence_json_path": str(output_paths.get("evidence_json_path")) if output_paths.get("evidence_json_path") else None,
            "rejected_json_path": str(output_paths.get("rejected_json_path")) if output_paths.get("rejected_json_path") else None,
            "annotation_log_path": str(output_paths.get("annotation_log_path")) if output_paths.get("annotation_log_path") else None,
            "inserted_annotations": inserted_annotations,
            "highlighted_count": highlight_summary["created_count"],
            "highlight_summary_path": str(highlight_summary_path.as_posix()),
        }
    except Exception as exc:
        conn.execute("UPDATE documents SET status = ? WHERE id = ?", ("failed", document_id))
        conn.execute(
            "INSERT INTO audit_logs (username, action, target_id, details, can_undo) VALUES (?, ?, ?, ?, ?)",
            ("System API", "ai_process_failed", document_id, f"{exc}\n{traceback.format_exc()}", 0),
        )
        conn.commit()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--document-id", required=True)
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument("--pdf-name", required=True)
    p.add_argument("--pdf-type", default="guideline")
    a = p.parse_args()
    print(run_upload_pipeline(a.document_id, a.pdf, a.pdf_name, a.pdf_type))
