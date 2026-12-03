"""Load ground-truth Q&A cases from the semester evaluation workbook."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GroundTruthCase:
    """One expected question-answer pair used to evaluate the chatbot."""

    qa_id: str
    document_name: str
    document_type: str
    page_number: int | None
    section: str
    location: str
    question: str
    ground_truth_answer: str
    source_text: str
    source_type: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ALIASES = {
    "qa_id": {"qa_id", "id", "question_id"},
    "document_name": {"document_name", "document", "filename", "file_name", "pdf"},
    "document_type": {"document_type", "doc_type", "type"},
    "page_number": {"page_number", "page", "page_no", "page_nr"},
    "section": {"section", "chapter", "heading"},
    "location": {"location", "span_location", "place"},
    "question": {"question", "frage"},
    "ground_truth_answer": {
        "ground_truth_answer",
        "expected_answer",
        "answer",
        "antwort",
    },
    "source_text": {"source_text", "evidence", "context", "source"},
    "source_type": {"source_type", "evidence_type"},
    "notes": {"notes", "comment", "comments"},
}


def load_ground_truth(path: str | Path, *, limit: int | None = None) -> list[GroundTruthCase]:
    """Read Q&A cases from ``.xlsx`` or ``.csv``.

    The current project workbook is ``data/ground_truth/rag_ground_truth_qa.xlsx`` with a
    sheet named ``Ground_Truth_QA``. The loader keeps aliases so small future
    column renames do not break the evaluation script.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)

    if source.suffix.lower() == ".xlsx":
        rows = _read_xlsx(source)
    elif source.suffix.lower() == ".csv":
        rows = _read_csv(source)
    else:
        raise ValueError(f"Unsupported ground-truth file type: {source.suffix}")

    cases: list[GroundTruthCase] = []
    for idx, row in enumerate(rows, start=1):
        question = _clean(row.get("question"))
        expected = _clean(row.get("ground_truth_answer"))
        if not question or not expected:
            continue

        qa_id = _clean(row.get("qa_id")) or f"QA_{idx:04d}"
        cases.append(
            GroundTruthCase(
                qa_id=qa_id,
                document_name=_clean(row.get("document_name")),
                document_type=_clean(row.get("document_type")),
                page_number=_parse_int(row.get("page_number")),
                section=_clean(row.get("section")),
                location=_clean(row.get("location")),
                question=question,
                ground_truth_answer=expected,
                source_text=_clean(row.get("source_text")),
                source_type=_clean(row.get("source_type")),
                notes=_clean(row.get("notes")),
            )
        )
        if limit and len(cases) >= limit:
            break

    return cases


def _read_xlsx(path: Path) -> list[dict[str, Any]]:
    try:
        import openpyxl
    except ImportError as exc:
        raise RuntimeError(
            "openpyxl is required to read .xlsx ground-truth files. "
            "Install it with: pip install -r requirements-core.txt"
        ) from exc

    workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        worksheet = workbook["Ground_Truth_QA"] if "Ground_Truth_QA" in workbook.sheetnames else workbook.active
        raw_rows = worksheet.iter_rows(values_only=True)
        try:
            headers = next(raw_rows)
        except StopIteration:
            return []

        column_map = _map_headers(headers)
        rows: list[dict[str, Any]] = []
        for values in raw_rows:
            normalized: dict[str, Any] = {}
            for canonical, index in column_map.items():
                normalized[canonical] = values[index] if index < len(values) else None
            rows.append(normalized)
        return rows
    finally:
        workbook.close()


def _read_csv(path: Path) -> list[dict[str, Any]]:
    import csv

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        column_map = _map_headers(reader.fieldnames or [])
        rows: list[dict[str, Any]] = []
        for row in reader:
            normalized = {
                canonical: row.get((reader.fieldnames or [])[index])
                for canonical, index in column_map.items()
            }
            rows.append(normalized)
    return rows


def _map_headers(headers: tuple[Any, ...] | list[Any]) -> dict[str, int]:
    normalized_headers = [_normalize_header(h) for h in headers]
    mapping: dict[str, int] = {}

    for canonical, aliases in _ALIASES.items():
        for idx, header in enumerate(normalized_headers):
            if header in aliases:
                mapping[canonical] = idx
                break

    missing = [name for name in ("question", "ground_truth_answer") if name not in mapping]
    if missing:
        raise ValueError(
            "Ground-truth file is missing required column(s): "
            + ", ".join(missing)
        )
    return mapping


def _normalize_header(value: Any) -> str:
    text = _clean(value).lower()
    return (
        text.replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("__", "_")
    )


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _parse_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(str(value).strip()))
    except ValueError:
        return None

