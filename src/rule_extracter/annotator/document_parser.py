import json
import logging
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .schemas import CanonicalSection, RawSection, TextItem


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def normalize_document_id(path: str, data: Optional[Dict[str, Any]] = None) -> str:
    if data:
        return str(data.get("doc_id") or data.get("document_id") or Path(path).name)
    return Path(path).name


def bbox_to_list(bbox: Any) -> Optional[List[float]]:
    if not isinstance(bbox, dict):
        return None
    keys = ["x1", "y1", "x2", "y2"]
    if not all(k in bbox for k in keys):
        return None
    try:
        return [float(bbox[k]) for k in keys]
    except (TypeError, ValueError):
        return None


def page_number(page: Dict[str, Any], fallback_index: int) -> int:
    raw = page.get("pageNumber")
    if isinstance(raw, int):
        return raw + 1 if raw == fallback_index - 1 else raw
    return fallback_index


def optional_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None and str(value).strip() else None
    except (TypeError, ValueError):
        return None


def first_nonempty(blob: Dict[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        value = blob.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def blob_identifier(blob: Dict[str, Any], page_no: int, blob_index: int) -> str:
    return first_nonempty(blob, ("id", "self_ref", "selfRef", "ref", "blob_id")) or f"p{page_no}_b{blob_index}"


def blob_parent_id(blob: Dict[str, Any]) -> Optional[str]:
    value = blob.get("parent")
    if isinstance(value, dict):
        value = value.get("$ref") or value.get("id") or value.get("ref")
    return str(value).strip() if value is not None and str(value).strip() else first_nonempty(
        blob,
        ("parent_id", "parentId", "parent_ref", "parentRef"),
    )


def blob_table_id(blob: Dict[str, Any], page_no: int, blob_index: int) -> Optional[str]:
    explicit = first_nonempty(
        blob,
        ("table_id", "tableId", "parent_table_id", "parentTableId"),
    )
    if explicit:
        return explicit
    blob_type = str(blob.get("type") or "").lower()
    if blob_type == "table":
        return blob_identifier(blob, page_no, blob_index)
    parent = blob_parent_id(blob)
    if blob_type in {"table_row", "table_cell"} and parent:
        return parent
    return None


def normalized_fingerprint(value: str) -> str:
    return re.sub(r"[^\w%µ<>≥≤]+", " ", clean_text(value).casefold()).strip()


def alignment_fingerprint(value: str) -> str:
    value = unicodedata.normalize("NFKC", clean_text(value)).casefold()
    return re.sub(r"[^\w%µ<>≥≤]+", " ", value).strip()


@dataclass(frozen=True)
class TextSanitizationResult:
    text: str
    raw_text: Optional[str] = None
    normalization_source: Optional[str] = None
    similarity: Optional[float] = None
    skip_reason: Optional[str] = None


class PdfTextSanitizer:
    """Conservatively reconcile converter text with the native PDF text layer.

    The converter remains authoritative for structure and bboxes.  Native PDF
    text is accepted only when it strongly agrees with the converter text at
    that bbox.  Repeated running headers/footers are removed separately.  Every
    accepted correction retains the raw converter text for auditability.
    """

    SANITIZABLE_KINDS = {
        "text", "list_item", "section_header", "footnote", "caption",
        "table_cell", "table_row",
    }
    LEADING_BULLET_RE = re.compile(r"^[\u2022\u2023\u2043\u25aa\u25ab\u25e6\uf0b7]+\s*")

    def __init__(self, parser_cfg: Dict[str, Any]):
        self.enabled = False
        self.document: Any = None
        self.page_words: Dict[int, List[Tuple[Any, ...]]] = {}
        self.repeated_margin_lines: set[str] = set()
        self.min_similarity = float(parser_cfg.get("pdf_text_min_similarity", 0.62))
        self.min_token_overlap = float(parser_cfg.get("pdf_text_min_token_overlap", 0.55))
        self.padding = float(parser_cfg.get("pdf_text_bbox_padding", 0.003))
        self.top_margin = float(parser_cfg.get("boilerplate_top_margin", 0.11))
        self.bottom_margin = float(parser_cfg.get("boilerplate_bottom_margin", 0.90))
        self.min_page_occurrences = int(
            parser_cfg.get("boilerplate_min_page_occurrences", 2)
        )

        pdf_path = parser_cfg.get("source_pdf_path")
        if not parser_cfg.get("sanitize_with_pdf_text", False) or not pdf_path:
            return
        path = Path(str(pdf_path))
        if not path.exists():
            logging.warning("PDF text sanitation disabled; source PDF not found: %s", path)
            return
        try:
            import fitz  # type: ignore

            self.document = fitz.open(str(path))
            self._build_page_cache()
            self.enabled = True
            logging.info(
                "PDF text sanitation enabled for %d pages; %d repeated margin lines",
                len(self.document),
                len(self.repeated_margin_lines),
            )
        except Exception as error:
            logging.warning("PDF text sanitation disabled: %s", error)
            self.close()

    def close(self) -> None:
        if self.document is not None:
            try:
                self.document.close()
            except Exception:
                pass
        self.document = None
        self.enabled = False

    @staticmethod
    def _line_text(words: Sequence[Tuple[Any, ...]]) -> str:
        ordered = sorted(words, key=lambda word: (word[5], word[6], word[7], word[0]))
        return clean_text(" ".join(str(word[4]) for word in ordered))

    def _build_page_cache(self) -> None:
        occurrences: Dict[str, set[int]] = defaultdict(set)
        for page_index, page in enumerate(self.document, start=1):
            words = list(page.get_text("words"))
            self.page_words[page_index] = words
            width = float(page.rect.width) or 1.0
            height = float(page.rect.height) or 1.0
            grouped: Dict[Tuple[int, int], List[Tuple[Any, ...]]] = defaultdict(list)
            for word in words:
                grouped[(int(word[5]), int(word[6]))].append(word)
            for line_words in grouped.values():
                text = self._line_text(line_words)
                if not text:
                    continue
                top = min(float(word[1]) for word in line_words) / height
                bottom = max(float(word[3]) for word in line_words) / height
                if bottom <= self.top_margin or top >= self.bottom_margin:
                    fingerprint = alignment_fingerprint(text)
                    if len(fingerprint) >= 4:
                        occurrences[fingerprint].add(page_index)
        self.repeated_margin_lines = {
            fingerprint
            for fingerprint, pages in occurrences.items()
            if len(pages) >= self.min_page_occurrences
        }

    def _native_text(self, page_no: int, bbox: Sequence[float]) -> str:
        if not self.enabled or page_no not in self.page_words:
            return ""
        page = self.document[page_no - 1]
        width = float(page.rect.width) or 1.0
        height = float(page.rect.height) or 1.0
        left = max(0.0, float(bbox[0]) - self.padding)
        top = max(0.0, float(bbox[1]) - self.padding)
        right = min(1.0, float(bbox[2]) + self.padding)
        bottom = min(1.0, float(bbox[3]) + self.padding)
        grouped: Dict[Tuple[int, int], List[Tuple[Any, ...]]] = defaultdict(list)
        for word in self.page_words[page_no]:
            center_x = (float(word[0]) + float(word[2])) / (2.0 * width)
            center_y = (float(word[1]) + float(word[3])) / (2.0 * height)
            if left <= center_x <= right and top <= center_y <= bottom:
                grouped[(int(word[5]), int(word[6]))].append(word)
        if not grouped:
            return ""
        ordered_lines = sorted(
            grouped.values(),
            key=lambda words: (
                min(float(word[1]) for word in words),
                min(float(word[0]) for word in words),
            ),
        )
        lines = [self.LEADING_BULLET_RE.sub("", self._line_text(words)) for words in ordered_lines]
        result = ""
        for line in lines:
            if not line:
                continue
            if result.endswith("-") and line[:1].islower():
                result = result[:-1] + line
            else:
                result = f"{result} {line}".strip()
        return clean_text(result)

    @staticmethod
    def _agreement(raw_text: str, native_text: str) -> Tuple[float, float]:
        raw = alignment_fingerprint(raw_text)
        native = alignment_fingerprint(native_text)
        if not raw or not native:
            return 0.0, 0.0
        sequence = SequenceMatcher(None, raw, native).ratio()
        raw_tokens = set(raw.split())
        native_tokens = set(native.split())
        token_overlap = (
            len(raw_tokens & native_tokens) / max(1, min(len(raw_tokens), len(native_tokens)))
        )
        return sequence, token_overlap

    def sanitize(
        self,
        raw_text: str,
        *,
        page_no: int,
        bbox: Optional[Sequence[float]],
        kind: str,
    ) -> TextSanitizationResult:
        raw_text = clean_text(raw_text)
        if (
            not self.enabled
            or kind not in self.SANITIZABLE_KINDS
            or not bbox
            or len(bbox) != 4
            or not raw_text
        ):
            return TextSanitizationResult(text=raw_text)

        native_text = self._native_text(page_no, bbox)
        sequence, token_overlap = self._agreement(raw_text, native_text)
        raw_fingerprint = alignment_fingerprint(raw_text)
        margin_candidate = float(bbox[1]) <= self.top_margin or float(bbox[3]) >= self.bottom_margin
        repeated_match = any(
            repeated == raw_fingerprint
            or (len(repeated) >= 6 and (repeated in raw_fingerprint or raw_fingerprint in repeated))
            for repeated in self.repeated_margin_lines
        )

        if margin_candidate and repeated_match:
            return TextSanitizationResult(
                text="",
                raw_text=raw_text,
                normalization_source="pdf_repeated_margin_boilerplate",
                similarity=sequence,
                skip_reason="repeated_page_header_or_footer",
            )

        if not native_text:
            return TextSanitizationResult(text=raw_text)

        length_ratio = len(native_text) / max(1, len(raw_text))
        agrees = (
            sequence >= self.min_similarity
            and token_overlap >= self.min_token_overlap
            and 0.50 <= length_ratio <= 2.0
        )
        if not agrees:
            # A low-agreement margin item containing a known running-header
            # fragment is safer to remove than to attach to clinical content.
            if margin_candidate and any(
                repeated and repeated in raw_fingerprint
                for repeated in self.repeated_margin_lines
            ):
                return TextSanitizationResult(
                    text="",
                    raw_text=raw_text,
                    normalization_source="pdf_margin_source_mismatch",
                    similarity=sequence,
                    skip_reason="margin_text_mismatched_pdf_source",
                )
            return TextSanitizationResult(text=raw_text)

        if alignment_fingerprint(native_text) == raw_fingerprint:
            return TextSanitizationResult(text=raw_text)
        return TextSanitizationResult(
            text=native_text,
            raw_text=raw_text,
            normalization_source="native_pdf_text_layer",
            similarity=sequence,
        )


def bbox_overlap_ratio(first: Optional[List[float]], second: Optional[List[float]]) -> float:
    if not first or not second or len(first) != 4 or len(second) != 4:
        return 0.0
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    smaller = min(first_area, second_area)
    return overlap / smaller if smaller > 0 else 0.0


def is_orphaned_list_row(blobs: Sequence[Any], blob_index: int) -> bool:
    """Recognize a list row that Docling mislabeled as ordinary text.

    Promotion is intentionally conservative: the text must be bracketed by
    list items in the same section, share their indentation, and occupy the
    contiguous vertical slot between them. This recovers dropped bullets
    without turning list introductions or following prose into list items.
    """
    if blob_index <= 0 or blob_index >= len(blobs) - 1:
        return False

    current = blobs[blob_index]
    previous = blobs[blob_index - 1]
    following = blobs[blob_index + 1]
    if not all(isinstance(value, dict) for value in (current, previous, following)):
        return False
    if str(current.get("type") or "").casefold() != "text":
        return False
    if any(
        str(neighbor.get("type") or "").casefold() != "list_item"
        for neighbor in (previous, following)
    ):
        return False

    sections = [clean_text(value.get("sectionTitle")) for value in (previous, current, following)]
    if not sections[1] or sections[0] != sections[1] or sections[1] != sections[2]:
        return False

    boxes = [bbox_to_list(value.get("bbox")) for value in (previous, current, following)]
    if any(box is None for box in boxes):
        return False
    previous_box, current_box, following_box = boxes
    assert previous_box is not None and current_box is not None and following_box is not None

    horizontal_tolerance = 0.015
    vertical_tolerance = 0.02
    aligned = (
        abs(current_box[0] - previous_box[0]) <= horizontal_tolerance
        and abs(current_box[0] - following_box[0]) <= horizontal_tolerance
    )
    contiguous = (
        current_box[1] >= previous_box[1]
        and following_box[1] >= current_box[1]
        and abs(current_box[1] - previous_box[3]) <= vertical_tolerance
        and abs(following_box[1] - current_box[3]) <= vertical_tolerance
    )
    return aligned and contiguous


def _cell_coordinates(cell: Dict[str, Any], fallback_row: int, fallback_col: int) -> Tuple[int, int]:
    row = optional_int(
        cell.get("rowIndex", cell.get("row_index", cell.get("start_row_offset_idx", fallback_row)))
    )
    col = optional_int(
        cell.get("colIndex", cell.get("columnIndex", cell.get("col_index", cell.get("start_col_offset_idx", fallback_col))))
    )
    return row if row is not None else fallback_row, col if col is not None else fallback_col


def _cell_text(cell: Any) -> str:
    if isinstance(cell, dict):
        return clean_text(cell.get("value") or cell.get("text") or cell.get("content"))
    return clean_text(cell)


def table_rows_from_blob(blob: Dict[str, Any]) -> List[Tuple[int, List[Tuple[int, str, Dict[str, Any]]]]]:
    grouped: Dict[int, Dict[int, Tuple[str, Dict[str, Any]]]] = {}
    cells = blob.get("cells")
    if isinstance(cells, list):
        for cell_index, cell in enumerate(cells):
            if not isinstance(cell, dict):
                continue
            row_idx, col_idx = _cell_coordinates(cell, 0, cell_index)
            text = _cell_text(cell)
            if text:
                grouped.setdefault(row_idx, {})[col_idx] = (text, cell)

    rows = blob.get("rows")
    if isinstance(rows, list):
        for fallback_row, row in enumerate(rows):
            raw_cells = row.get("cells", []) if isinstance(row, dict) else row
            if not isinstance(raw_cells, list):
                continue
            row_idx = optional_int(row.get("rowIndex")) if isinstance(row, dict) else None
            row_idx = fallback_row if row_idx is None else row_idx
            for fallback_col, cell in enumerate(raw_cells):
                cell_dict = cell if isinstance(cell, dict) else {"value": cell}
                resolved_row, col_idx = _cell_coordinates(cell_dict, row_idx, fallback_col)
                text = _cell_text(cell_dict)
                if text:
                    grouped.setdefault(resolved_row, {}).setdefault(col_idx, (text, cell_dict))

    return [
        (row_idx, [(col_idx, value, meta) for col_idx, (value, meta) in sorted(columns.items())])
        for row_idx, columns in sorted(grouped.items())
    ]


def table_items_from_blob(
    blob: Dict[str, Any],
    *,
    page_no: int,
    blob_index: int,
    section_path: List[str],
) -> List[TextItem]:
    table_id = blob_table_id(blob, page_no, blob_index) or f"p{page_no}_table_{blob_index}"
    rows = table_rows_from_blob(blob)
    bbox = bbox_to_list(blob.get("bbox"))
    if not rows:
        value = blob_text(blob)
        return [
            TextItem(
                text=value,
                page=page_no,
                bbox=bbox,
                item_id=blob_identifier(blob, page_no, blob_index),
                kind="table",
                blob_index=blob_index,
                table_id=table_id,
                parent_id=blob_parent_id(blob),
                scope_id=table_id,
                section_path=list(section_path),
            )
        ] if value else []

    explicit_headers: Dict[int, str] = {}
    for _, cells in rows:
        for col_idx, value, meta in cells:
            cell_kind = str(meta.get("kind") or meta.get("type") or "").casefold()
            if bool(meta.get("columnHeader") or meta.get("isColumnHeader") or meta.get("is_header")) or "column_header" in cell_kind:
                explicit_headers[col_idx] = value

    header_row_index: Optional[int] = None
    if explicit_headers:
        header_row_index = min(row_idx for row_idx, _ in rows)
    elif len(rows) > 1 and bool(blob.get("hasHeader") or blob.get("has_header") or blob.get("headerRows")):
        header_row_index = rows[0][0]
        explicit_headers = {col_idx: value for col_idx, value, _ in rows[0][1]}

    result: List[TextItem] = []
    for row_idx, cells in rows:
        values = [value for _, value, _ in cells]
        text = " | ".join(value for value in values if value).strip()
        if not text:
            continue
        row_is_header = header_row_index is not None and row_idx == header_row_index
        row_header = ""
        for _, value, meta in cells:
            cell_kind = str(meta.get("kind") or meta.get("type") or "").casefold()
            if bool(meta.get("rowHeader") or meta.get("isRowHeader")) or "row_header" in cell_kind:
                row_header = value
                break
        if not row_header and not row_is_header and len(values) > 1:
            row_header = values[0]

        result.append(
            TextItem(
                text=text,
                page=page_no,
                bbox=bbox,
                item_id=f"{table_id}:row:{row_idx}",
                kind="table_header" if row_is_header else "table_row",
                blob_index=blob_index,
                table_id=table_id,
                row_index=row_idx,
                row_header=row_header or None,
                column_headers=[explicit_headers[col] for col, _, _ in cells if col in explicit_headers],
                parent_id=table_id,
                scope_id=table_id,
                section_path=list(section_path),
                related_item_ids=[f"{table_id}:row:{header_row_index}"] if header_row_index is not None and not row_is_header else [],
            )
        )
    if header_row_index is not None:
        header_id = f"{table_id}:row:{header_row_index}"
        child_ids = [item.item_id for item in result if item.item_id and item.item_id != header_id]
        for item in result:
            if item.item_id == header_id:
                item.related_item_ids = list(dict.fromkeys([*item.related_item_ids, *child_ids]))
    return result


def table_text_from_cells(blob: Dict[str, Any]) -> str:
    cells = blob.get("cells")
    if not isinstance(cells, list):
        return ""

    rows: Dict[int, Dict[int, str]] = {}
    max_col = 0
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        row_idx = optional_int(cell.get("rowIndex")) or 0
        col_idx = optional_int(cell.get("colIndex")) or 0
        max_col = max(max_col, col_idx)
        rows.setdefault(row_idx, {})[col_idx] = clean_text(cell.get("value"))

    lines = []
    for row_idx in sorted(rows):
        row = [rows[row_idx].get(col_idx, "") for col_idx in range(max_col + 1)]
        line = " | ".join(row).strip()
        if line:
            lines.append(line)
    return "\n".join(lines).strip()


def table_text_from_rows(blob: Dict[str, Any]) -> str:
    rows = blob.get("rows")
    if not isinstance(rows, list):
        return ""

    lines = []
    for row in rows:
        cells = row.get("cells", []) if isinstance(row, dict) else []
        line = " | ".join(clean_text(cell.get("value")) for cell in cells if isinstance(cell, dict))
        if line.strip():
            lines.append(line)
    return "\n".join(lines).strip()


def blob_text(blob: Dict[str, Any]) -> str:
    blob_type = blob.get("type")
    value = clean_text(blob.get("value"))
    if blob_type == "table":
        return value or table_text_from_cells(blob) or table_text_from_rows(blob)
    return value


def close_section(sections: List[RawSection], current: RawSection) -> None:
    if any(item.text.strip() for item in current.items):
        sections.append(current)
        logging.debug("Closed section %r with %d items", current.section, len(current.items))


def is_stop_section_title(title: Any, parser_cfg: Dict[str, Any]) -> bool:
    """Return whether ``title`` marks the point where annotation input ends."""
    normalized = clean_text(title).casefold().rstrip(":").strip()
    # Section headings are commonly prefixed with chapter numbers, e.g.
    # ``12. Literaturverzeichnis`` or ``12.3 Literaturverzeichnis``.
    normalized = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", normalized)
    stop_titles = parser_cfg.get("stop_at_section_titles", [])
    if isinstance(stop_titles, str):
        stop_titles = [stop_titles]
    return normalized in {
        clean_text(value).casefold().rstrip(":").strip()
        for value in stop_titles
        if clean_text(value)
    }


def load_docling_json_sections(
    data: Dict[str, Any],
    document_id: str,
    document_type: str,
    parser_cfg: Dict[str, Any],
) -> List[RawSection]:
    sections: List[RawSection] = []
    sanitizer = PdfTextSanitizer(parser_cfg)
    current = RawSection(document_id=document_id, document_type=document_type, section="General")
    ignored = {str(value).lower() for value in parser_cfg.get("ignored_blob_types", ["picture", "image"])}
    content_types = {
        str(value).lower()
        for value in parser_cfg.get(
            "content_blob_types",
            ["text", "list_item", "table", "footnote", "caption", "table_cell", "table_row"],
        )
    }
    start_on_headers = bool(parser_cfg.get("start_section_on_headers", True))
    respect_section_title = bool(parser_cfg.get("respect_blob_section_title", True))
    decompose_tables = bool(parser_cfg.get("decompose_tables", True))
    suppress_duplicate_table_children = bool(
        parser_cfg.get("suppress_duplicate_table_children", True)
    )

    pages = data.get("pages", [])
    logging.info("Docling JSON pages found: %d", len(pages))

    # List state intentionally lives outside the page loop. Docling may split a
    # single list at a page boundary, while its introduction remains on the
    # previous page. The state is reset only by a section change or a real
    # non-list item.
    active_list_id: Optional[str] = None
    active_list_parent_id: Optional[str] = None
    list_parent_stack: Dict[int, str] = {}
    list_counter = 0
    last_item: Optional[TextItem] = current.items[-1] if current.items else None
    items_by_id: Dict[str, TextItem] = {
        item.item_id: item for item in current.items if item.item_id
    }

    def reset_list_state() -> None:
        nonlocal active_list_id, active_list_parent_id
        active_list_id = None
        active_list_parent_id = None
        list_parent_stack.clear()

    def register_item(item: TextItem) -> None:
        if item.item_id:
            items_by_id[item.item_id] = item
        if item.parent_id and item.item_id:
            parent = items_by_id.get(item.parent_id)
            if parent is not None:
                parent.related_item_ids = list(
                    dict.fromkeys([*parent.related_item_ids, item.item_id])
                )

    for page_i, page in enumerate(pages, start=1):
        if not isinstance(page, dict):
            continue
        page_no = page_number(page, page_i)
        blobs = page.get("blobs", [])
        logging.debug("Page %d blobs: %d", page_no, len(blobs) if isinstance(blobs, list) else 0)
        if not isinstance(blobs, list):
            continue

        parent_tables: List[Tuple[str, Optional[List[float]], str]] = []
        table_rows: List[Tuple[Optional[str], Optional[List[float]], str]] = []
        for pre_index, pre_blob in enumerate(blobs):
            if not isinstance(pre_blob, dict):
                continue
            pre_type = str(pre_blob.get("type") or "").lower()
            pre_text = blob_text(pre_blob)
            if pre_type == "table" and pre_text:
                parent_tables.append(
                    (
                        blob_table_id(pre_blob, page_no, pre_index) or f"p{page_no}_table_{pre_index}",
                        bbox_to_list(pre_blob.get("bbox")),
                        normalized_fingerprint(pre_text),
                    )
                )
            elif pre_type == "table_row" and pre_text:
                table_rows.append(
                    (
                        blob_table_id(pre_blob, page_no, pre_index),
                        bbox_to_list(pre_blob.get("bbox")),
                        normalized_fingerprint(pre_text),
                    )
                )

        def represented_by_parent(blob: Dict[str, Any], index: int, value: str) -> bool:
            child_type = str(blob.get("type") or "").lower()
            child_table_id = blob_table_id(blob, page_no, index)
            child_bbox = bbox_to_list(blob.get("bbox"))
            child_text = normalized_fingerprint(value)
            if not child_text:
                return False

            parents = parent_tables if child_type == "table_row" else parent_tables + table_rows
            for parent_id, parent_bbox, parent_text in parents:
                id_match = bool(child_table_id and parent_id and child_table_id == parent_id)
                box_match = bbox_overlap_ratio(child_bbox, parent_bbox) >= 0.8
                text_match = child_text == parent_text or child_text in parent_text
                if text_match and (id_match or box_match):
                    return True
                if text_match and not child_table_id and child_bbox is None and len(parents) == 1:
                    return True
            return False

        for blob_index, blob in enumerate(blobs):
            if not isinstance(blob, dict):
                continue
            blob_type = str(blob.get("type") or "").lower()
            raw_value = blob_text(blob)
            section_title = clean_text(blob.get("sectionTitle"))
            heading = raw_value if blob_type == "section_header" else section_title
            if is_stop_section_title(heading, parser_cfg):
                close_section(sections, current)
                sanitizer.close()
                logging.info(
                    "Stopped parsing at excluded section %r on page %d",
                    heading,
                    page_no,
                )
                return sections
            if is_orphaned_list_row(blobs, blob_index):
                logging.info(
                    "Promoted orphaned text blob to list_item on page %d blob %d: %r",
                    page_no,
                    blob_index,
                    clean_text(blob.get("value")),
                )
                blob_type = "list_item"
            if blob_type in ignored:
                continue

            bbox = bbox_to_list(blob.get("bbox"))
            sanitation = sanitizer.sanitize(
                raw_value,
                page_no=page_no,
                bbox=bbox,
                kind=blob_type,
            )
            if sanitation.skip_reason:
                logging.info(
                    "Skipped %s on page %d blob %d during PDF sanitation: %s (%r)",
                    blob_type,
                    page_no,
                    blob_index,
                    sanitation.skip_reason,
                    raw_value[:160],
                )
                continue
            value = sanitation.text
            header_text = value if blob_type == "section_header" else ""
            if header_text and start_on_headers:
                close_section(sections, current)
                current = RawSection(
                    document_id=document_id,
                    document_type=document_type,
                    section=header_text,
                )
                reset_list_state()
                last_item = None
                continue

            if blob_type not in content_types or not value:
                continue

            if respect_section_title and section_title and section_title != current.section:
                close_section(sections, current)
                current = RawSection(
                    document_id=document_id,
                    document_type=document_type,
                    section=section_title,
                )
                reset_list_state()
                last_item = None

            section_path = [current.section] if current.section else []

            # Docling exports sometimes include a complete table together with
            # table_row and table_cell children. Keep one canonical representation.
            if (
                suppress_duplicate_table_children
                and blob_type in {"table_row", "table_cell"}
                and represented_by_parent(blob, blob_index, value)
            ):
                logging.debug(
                    "Suppressed duplicate %s representation on page %d blob %d",
                    blob_type,
                    page_no,
                    blob_index,
                )
                continue

            if blob_type == "table" and decompose_tables:
                table_items = table_items_from_blob(
                    blob,
                    page_no=page_no,
                    blob_index=blob_index,
                    section_path=section_path,
                )
                current.items.extend(table_items)
                for table_item in table_items:
                    register_item(table_item)
                last_item = table_items[-1] if table_items else last_item
                reset_list_state()
                continue

            item_id = blob_identifier(blob, page_no, blob_index)
            parent_id = blob_parent_id(blob)
            table_id = blob_table_id(blob, page_no, blob_index)
            row_index = optional_int(blob.get("rowIndex", blob.get("row_index")))
            column_index = optional_int(
                blob.get("colIndex", blob.get("columnIndex", blob.get("col_index")))
            )
            list_id = first_nonempty(blob, ("list_id", "listId", "parent_list_id", "parentListId"))
            list_level = optional_int(blob.get("level", blob.get("listLevel", blob.get("list_level"))))

            if blob_type == "list_item":
                if list_level is None:
                    list_level = 0
                starting_new_list = False
                if not list_id:
                    if active_list_id is None:
                        list_counter += 1
                        active_list_id = f"p{page_no}_list_{list_counter}"
                        starting_new_list = True
                    list_id = active_list_id
                else:
                    starting_new_list = active_list_id != list_id
                    active_list_id = list_id

                if starting_new_list:
                    list_parent_stack.clear()
                    active_list_parent_id = (
                        last_item.item_id
                        if last_item
                        and last_item.kind != "list_item"
                        and last_item.text.rstrip().endswith(":")
                        else None
                    )
                    if active_list_parent_id:
                        parent_item = items_by_id.get(active_list_parent_id)
                        if parent_item is not None:
                            parent_item.scope_id = list_id

                # Explicit Docling parents win only when they identify a known
                # text item. Otherwise inherit the stable structural list scope.
                if parent_id not in items_by_id:
                    parent_id = None
                if parent_id is None:
                    if list_level > 0 and (list_level - 1) in list_parent_stack:
                        parent_id = list_parent_stack[list_level - 1]
                    else:
                        parent_id = active_list_parent_id
            else:
                reset_list_state()
                # A structural introduction can itself be the final item of a
                # preceding list.  Docling commonly emits the next explanatory
                # introduction as ordinary text, which previously severed the
                # chain before its dependent bullets were parsed.  Preserve the
                # immediate colon-introduction relationship; when the current
                # item later introduces a list, this yields a generic ancestry
                # chain such as:
                #
                #   outer introduction -> inner introduction -> child bullets
                #
                # Explicit, resolvable Docling parent references still win.
                if parent_id not in items_by_id:
                    parent_id = None
                if (
                    parent_id is None
                    and last_item is not None
                    and last_item.item_id
                    and last_item.text.rstrip().endswith(":")
                ):
                    parent_id = last_item.item_id

            item = TextItem(
                text=value,
                raw_text=sanitation.raw_text,
                normalization_source=sanitation.normalization_source,
                normalization_similarity=sanitation.similarity,
                page=page_no,
                bbox=bbox,
                item_id=item_id,
                kind=blob_type or "text",
                blob_index=blob_index,
                table_id=table_id,
                row_index=row_index,
                column_index=column_index,
                list_id=list_id,
                list_level=list_level,
                parent_id=parent_id,
                scope_id=(list_id if blob_type == "list_item" else table_id or parent_id),
                section_path=section_path,
            )
            current.items.append(item)
            register_item(item)
            if blob_type == "list_item" and item.item_id is not None:
                assert list_level is not None
                list_parent_stack[list_level] = item.item_id
                for level in [value for value in list_parent_stack if value > list_level]:
                    del list_parent_stack[level]
            last_item = item

    close_section(sections, current)
    sanitizer.close()
    logging.info("Parsed raw sections: %d", len(sections))
    return sections


def load_markdown_or_txt_sections(
    text: str,
    document_id: str,
    document_type: str,
    parser_cfg: Optional[Dict[str, Any]] = None,
) -> List[RawSection]:
    parser_cfg = parser_cfg or {}
    sections: List[RawSection] = []
    current = RawSection(document_id=document_id, document_type=document_type, section="General")
    image_re = re.compile(r"!\[[^\]]*]\([^)]+\)")
    list_counter = 0
    active_list_id: Optional[str] = None
    active_list_parent_id: Optional[str] = None
    list_parent_stack: Dict[int, str] = {}
    last_item: Optional[TextItem] = None
    item_counter = 0

    for raw_line in text.splitlines():
        line = clean_text(raw_line)
        if not line or line.startswith("<!--") or image_re.search(line):
            continue

        header = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        prospective_title = header.group(1) if header else line
        if is_stop_section_title(prospective_title, parser_cfg):
            close_section(sections, current)
            logging.info("Stopped parsing at excluded section %r", prospective_title)
            return sections
        if header:
            close_section(sections, current)
            current = RawSection(document_id=document_id, document_type=document_type, section=header.group(1))
            active_list_id = None
            active_list_parent_id = None
            list_parent_stack.clear()
            last_item = None
            continue

        item_counter += 1
        list_match = re.match(r"^(\s*)(?:[-*+]\s+|\d+[.)]\s+)(.+)$", raw_line)
        kind = "list_item" if list_match else "text"
        list_id: Optional[str] = None
        list_level: Optional[int] = None
        parent_id: Optional[str] = None
        if list_match:
            if active_list_id is None:
                list_counter += 1
                active_list_id = f"markdown_list_{list_counter}"
                active_list_parent_id = (
                    last_item.item_id
                    if last_item
                    and last_item.kind != "list_item"
                    and last_item.text.rstrip().endswith(":")
                    else None
                )
                list_parent_stack.clear()
                if active_list_parent_id:
                    for existing in current.items:
                        if existing.item_id == active_list_parent_id:
                            existing.scope_id = active_list_id
                            break
            list_id = active_list_id
            list_level = max(0, len(list_match.group(1).replace("\t", "    ")) // 2)
            if list_level > 0 and (list_level - 1) in list_parent_stack:
                parent_id = list_parent_stack[list_level - 1]
            else:
                parent_id = active_list_parent_id
        else:
            # Mirror the Docling behavior for Markdown/plain text.  A
            # colon-terminated item may introduce another introduction, which
            # then introduces the actual list.  Keeping the immediate parent
            # link makes every child inherit the complete ancestry rather than
            # only the nearest paragraph.
            if (
                last_item is not None
                and last_item.item_id
                and last_item.text.rstrip().endswith(":")
            ):
                parent_id = last_item.item_id
            active_list_id = None
            active_list_parent_id = None
            list_parent_stack.clear()

        item = TextItem(
            text=line,
            item_id=f"markdown_item_{item_counter}",
            kind=kind,
            list_id=list_id,
            list_level=list_level,
            parent_id=parent_id,
            scope_id=list_id or parent_id,
            section_path=[current.section] if current.section else [],
        )
        current.items.append(item)
        if parent_id and item.item_id:
            for existing in current.items:
                if existing.item_id == parent_id:
                    existing.related_item_ids = list(
                        dict.fromkeys([*existing.related_item_ids, item.item_id])
                    )
                    break
        if list_match and item.item_id is not None and list_level is not None:
            list_parent_stack[list_level] = item.item_id
            for level in [value for value in list_parent_stack if value > list_level]:
                del list_parent_stack[level]
        last_item = item

    close_section(sections, current)
    logging.info("Parsed raw sections: %d", len(sections))
    return sections


def load_raw_sections(input_path: str, document_type: str, parser_cfg: Dict[str, Any]) -> List[RawSection]:
    path = Path(input_path)
    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        document_id = normalize_document_id(input_path, data)
        logging.debug("Top-level JSON keys: %s", sorted(data.keys()) if isinstance(data, dict) else [])
        return load_docling_json_sections(data, document_id, document_type, parser_cfg)

    document_id = normalize_document_id(input_path)
    if path.suffix.lower() in {".md", ".markdown", ".txt"}:
        return load_markdown_or_txt_sections(
            path.read_text(encoding="utf-8"),
            document_id,
            document_type,
            parser_cfg,
        )

    raise ValueError(f"Unsupported input extension: {path.suffix}")



def build_canonical_section(raw_section: RawSection) -> CanonicalSection:
    buf: List[str] = []
    cursor = 0
    items: List[TextItem] = []

    for item in raw_section.items:
        text = clean_text(item.text)
        if not text:
            continue
        if buf:
            buf.append("\n")
            cursor += 1

        copied = replace(item, text=text, start=cursor, end=None)
        buf.append(text)
        cursor += len(text)
        copied.end = cursor
        items.append(copied)

    return CanonicalSection(
        document_id=raw_section.document_id,
        document_type=raw_section.document_type,
        section=raw_section.section,
        text="".join(buf),
        items=items,
    )
