# src/rule_extracter/annotator/visual_annotation.py
import json
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import batch_retry_settings, llm_settings, vision_settings
from .document_parser import (
    bbox_to_list,
    blob_identifier,
    blob_parent_id,
    blob_table_id,
    blob_text,
    clean_text,
    normalize_document_id,
    is_stop_section_title,
    page_number,
)
from .llm import (
    IncompleteBatchError,
    TruncatedLLMResponseError,
    call_llm_structured,
    call_llm_vision_raw,
    parse_llm_json,
    recover_partial_batch,
)
from .prompts import (
    build_visual_conversion_messages,
    build_visual_evidence_conversion_messages,
    build_visual_evidence_continuation_messages,
    build_visual_evidence_messages,
    build_visual_messages,
    build_visual_repair_messages,
    visual_context_text,
)
from .schemas import (
    AnnotationDisplay,
    AnnotationDraft,
    CandidateActions,
    CandidateContext,
    CandidateLogic,
    CandidateRecommendation,
    EvidenceSegment,
    FinalAnnotation,
    FlowPathPredicate,
    LogicExpression,
    SemanticCoverage,
    SourceRecord,
    VisualAnnotationBatch,
    VisualAnnotationDraft,
    VisualContextBundle,
    VisualEvidenceBatch,
    VisualEvidenceCoverage,
    VisualEvidenceUnit,
    VisualPlaceholder,
    combine_logic_expressions,
    condition_expression,
    logic_expression_is_empty,
    logic_expression_key,
    logic_expression_values,
    model_dump_jsonable,
    model_validate,
    normalize_logic_expression,
)
from .text_annotation import (
    SemanticIssue,
    apply_certainty_policy,
    document_alias_segments,
    field_support_evidence,
    normalize_annotation_drafts,
    semantic_issue_evidence,
    select_better_batch,
    validate_annotation_draft,
)


@dataclass
class VisualBatchResult:
    annotations: VisualAnnotationBatch
    evidence: VisualEvidenceBatch
    diagnostics: List[Dict[str, Any]]


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def document_stems(document_id: str, input_path: Optional[str] = None) -> List[str]:
    stems = []
    for value in [document_id, Path(document_id).stem if document_id else "", Path(input_path).stem if input_path else ""]:
        if value and value not in stems:
            stems.append(value)
    return stems


def markdown_image_path(value: str) -> str:
    match = re.search(r"!\[[^\]]*\]\(([^)]+)\)", value or "")
    return match.group(1).strip() if match else ""


def infer_visual_type(blob: Dict[str, Any], placeholder_text: str, caption_or_label: str) -> str:
    blob_type = str(blob.get("type") or "").lower()
    haystack = " ".join([blob_type, placeholder_text or "", caption_or_label or ""]).lower()
    if "table" in haystack or "tabelle" in haystack:
        return "table"
    if "algorithm" in haystack or "algorithmus" in haystack:
        return "algorithm"
    if "flowchart" in haystack or "flussdiagram" in haystack or "ablauf" in haystack:
        return "flowchart"
    if "diagram" in haystack or "schema" in haystack:
        return "diagram"
    if "figure" in haystack or "abbildung" in haystack or re.search(r"!\[fig", haystack):
        return "figure"
    if blob_type in {"picture", "image"}:
        return "image"
    return "unknown"


def visual_path_from_blob(blob: Dict[str, Any]) -> str:
    for key in ["imagePath", "image_path", "path", "uri", "src"]:
        value = blob.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    value = blob.get("value")
    if isinstance(value, str):
        return markdown_image_path(value)
    return ""


def visual_caption_from_neighbors(blobs: List[Dict[str, Any]], index: int, blob: Dict[str, Any]) -> str:
    candidates = [blob.get("caption"), blob.get("label"), blob.get("sectionTitle")]
    for offset in [-2, -1, 1, 2]:
        neighbor_index = index + offset
        if neighbor_index < 0 or neighbor_index >= len(blobs):
            continue
        neighbor = blobs[neighbor_index]
        if not isinstance(neighbor, dict):
            continue
        value = clean_text(neighbor.get("value"))
        if re.search(r"(?i)\b(tab(?:elle)?|abbildung|figure|fig\.?|algorithmus)\b", value):
            candidates.append(value)
    for candidate in candidates:
        cleaned = clean_text(candidate)
        if cleaned and not markdown_image_path(cleaned):
            return cleaned
    return ""


def join_context_text(values: Iterable[str], limit: int) -> str:
    text = clean_text("\n".join(v for v in values if v))
    if len(text) <= limit:
        return text
    return text[:limit].rsplit("\n", 1)[0].strip() or text[:limit].strip()


def nearby_text(blobs: List[Dict[str, Any]], index: int, direction: int, limit: int) -> str:
    values: List[str] = []
    cursor = index + direction
    while 0 <= cursor < len(blobs):
        blob = blobs[cursor]
        cursor += direction
        if not isinstance(blob, dict):
            continue
        if visual_path_from_blob(blob):
            continue
        value = blob_text(blob)
        if value:
            if direction < 0:
                values.insert(0, value)
            else:
                values.append(value)
        if len(clean_text("\n".join(values))) >= limit:
            break
    return join_context_text(values, limit)


def same_section_text(blobs: List[Dict[str, Any]], section: str, index: int, limit: int) -> str:
    values = []
    for blob_index, blob in enumerate(blobs):
        if blob_index == index or not isinstance(blob, dict):
            continue
        if visual_path_from_blob(blob):
            continue
        blob_section = clean_text(blob.get("sectionTitle")) or section
        if blob_section == section:
            value = blob_text(blob)
            if value:
                values.append(value)
    return join_context_text(values, limit)


def related_visual_text_segments(
    blobs: List[Dict[str, Any]],
    index: int,
    page_no: int,
    limit: int = 1400,
) -> List[Dict[str, Any]]:
    visual_blob = blobs[index]
    visual_id = blob_identifier(visual_blob, page_no, index)
    visual_parent = blob_parent_id(visual_blob)
    visual_table = blob_table_id(visual_blob, page_no, index)
    candidates: List[Tuple[int, int, Dict[str, Any]]] = []
    for candidate_index, candidate in enumerate(blobs):
        if candidate_index == index or not isinstance(candidate, dict) or visual_path_from_blob(candidate):
            continue
        value = blob_text(candidate)
        if not value:
            continue
        candidate_id = blob_identifier(candidate, page_no, candidate_index)
        candidate_parent = blob_parent_id(candidate)
        candidate_table = blob_table_id(candidate, page_no, candidate_index)
        distance = abs(candidate_index - index)
        relationship = ""
        priority = 9
        role = "retrieval_context"
        if candidate_id == visual_parent or candidate_parent == visual_id:
            relationship = "parent_or_child"
            priority = 0
            role = "inherited"
        elif visual_table and candidate_table == visual_table:
            relationship = "same_table_structure"
            priority = 0
            role = "inherited"
        elif distance <= 1:
            relationship = "adjacent_caption_or_text"
            priority = 2
            role = "inherited" if candidate.get("type") in {"caption", "section_header"} else "retrieval_context"
        elif distance <= 2 and re.search(r"(?i)\b(tab(?:elle)?|abbildung|figure|fig\.?|algorithmus)\b", value):
            relationship = "nearby_caption_or_label"
            priority = 1
            role = "inherited"
        if relationship:
            candidates.append(
                (
                    priority,
                    distance,
                    {
                        "segment_id": f"visual-context:p{page_no}:b{candidate_index}",
                        "text": value,
                        "role": role,
                        "relationship": relationship,
                        "group_id": f"visual:{visual_id}",
                        "source_modality": "text",
                        "kind": str(candidate.get("type") or "text"),
                        "page": page_no,
                        "bbox": bbox_to_list(candidate.get("bbox")),
                        "item_id": candidate_id,
                    },
                )
            )
    candidates.sort(key=lambda item: (item[0], item[1]))
    selected: List[Dict[str, Any]] = []
    used = 0
    for _, _, segment in candidates:
        text = segment["text"]
        if used + len(text) > limit:
            continue
        selected.append(segment)
        used += len(text) + 1
    return selected


def discover_visual_placeholders(
    docling_json: Dict[str, Any],
    document_type: str = "sop",
    input_path: Optional[str] = None,
    parser_cfg: Optional[Dict[str, Any]] = None,
) -> List[VisualPlaceholder]:
    parser_cfg = parser_cfg or {}
    document_id = normalize_document_id(input_path or "document.json", docling_json)
    document_name = Path(document_id).stem or Path(input_path or "document").stem
    placeholders: List[VisualPlaceholder] = []

    pages = docling_json.get("pages", [])
    if not isinstance(pages, list):
        pages = []

    for page_i, page in enumerate(pages, start=1):
        if not isinstance(page, dict):
            continue
        page_no = page_number(page, page_i)
        blobs = page.get("blobs", [])
        if not isinstance(blobs, list):
            continue
        current_section = "General"
        for index, blob in enumerate(blobs):
            if not isinstance(blob, dict):
                continue
            blob_type = str(blob.get("type") or "").lower()
            section_title = clean_text(blob.get("sectionTitle"))
            heading = clean_text(blob.get("value")) if blob_type == "section_header" else section_title
            if is_stop_section_title(heading, parser_cfg):
                logging.info(
                    "Stopped visual discovery at excluded section %r on page %d",
                    heading,
                    page_no,
                )
                return placeholders
            if blob.get("type") == "section_header":
                current_section = clean_text(blob.get("value")) or current_section

            placeholder_path = visual_path_from_blob(blob)
            if not placeholder_path:
                continue

            section = clean_text(blob.get("sectionTitle")) or current_section
            placeholder_text = clean_text(blob.get("value"))
            caption_or_label = visual_caption_from_neighbors(blobs, index, blob)
            placeholder_id = f"visual:p{page_no}:b{index}"
            placeholders.append(
                VisualPlaceholder(
                    document_id=document_id,
                    document_type=document_type,
                    document_name=document_name,
                    page=page_no,
                    bbox=bbox_to_list(blob.get("bbox")),
                    section=section,
                    caption_or_label=caption_or_label,
                    placeholder_text=placeholder_text,
                    placeholder_path=placeholder_path,
                    visual_type=infer_visual_type(blob, placeholder_text, caption_or_label),
                    local_text_before=nearby_text(blobs, index, -1, 1400),
                    local_text_after=nearby_text(blobs, index, 1, 1400),
                    same_section_text=same_section_text(blobs, section, index, 2000),
                    blob_index=index,
                    placeholder_id=placeholder_id,
                    table_id=blob_table_id(blob, page_no, index),
                    parent_id=blob_parent_id(blob),
                    section_path=[section] if section else [],
                    related_text_segments=related_visual_text_segments(
                        blobs,
                        index,
                        page_no,
                    ),
                )
            )

    return placeholders


def candidate_visual_dirs(images_root: Path, placeholder: VisualPlaceholder) -> List[Path]:
    names = document_stems(placeholder.document_id)
    names.append(placeholder.document_name)
    normalized_names = {normalize_name(name) for name in names if name}
    dirs = [images_root]
    if placeholder.document_name:
        dirs.append(images_root / placeholder.document_name)
    for child in images_root.iterdir() if images_root.exists() else []:
        if not child.is_dir():
            continue
        child_norm = normalize_name(child.name)
        if child_norm in normalized_names or any(name and (name in child_norm or child_norm in name) for name in normalized_names):
            dirs.append(child)
    deduped: List[Path] = []
    for item in dirs:
        if item not in deduped:
            deduped.append(item)
    return deduped


def resolve_visual_path(placeholder: VisualPlaceholder, images_root: Path, input_path: Optional[str] = None) -> Optional[Path]:
    raw = placeholder.placeholder_path.strip()
    if not raw:
        return None

    path = Path(raw)
    candidates: List[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend([Path.cwd() / path, Path(input_path).parent / path if input_path else path])
        parts = path.parts
        if parts and parts[0] == "images":
            candidates.append(images_root.parent / path)
            candidates.append(images_root / Path(*parts[1:]))
        candidates.append(images_root / path)
        for directory in candidate_visual_dirs(images_root, placeholder):
            candidates.append(directory / path.name)

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    basename = path.name
    if images_root.exists() and basename:
        for candidate in images_root.rglob(basename):
            if candidate.is_file():
                return candidate.resolve()

    return None


def resolve_page_snapshot(placeholder: VisualPlaceholder, page_snapshots_root: Path) -> Optional[Path]:
    if not placeholder.page or not page_snapshots_root.exists():
        return None

    page_names = [f"page_{placeholder.page:03d}.png", f"page_{placeholder.page:02d}.png", f"page_{placeholder.page}.png"]
    names = document_stems(placeholder.document_id)
    names.append(placeholder.document_name)
    normalized_names = {normalize_name(name) for name in names if name}
    candidate_dirs = [page_snapshots_root / placeholder.document_type / name for name in names]
    candidate_dirs.append(page_snapshots_root / placeholder.document_type / normalize_name(placeholder.document_name))

    for child in (page_snapshots_root / placeholder.document_type).iterdir() if (page_snapshots_root / placeholder.document_type).exists() else []:
        if not child.is_dir():
            continue
        child_norm = normalize_name(child.name)
        if child_norm in normalized_names or any(name and (name in child_norm or child_norm in name) for name in normalized_names):
            candidate_dirs.append(child)

    for directory in candidate_dirs:
        for page_name in page_names:
            candidate = directory / page_name
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()
    return None


def visual_unit_text(unit: Any) -> str:
    values: List[str] = []
    for value in (
        unit.caption_or_label,
        unit.row_header,
        *unit.row_path,
        *unit.column_headers,
        *(
            " ".join(
                value
                for value in (
                    cell.column_header,
                    cell.value,
                    cell.unit,
                    *cell.footnote_markers,
                )
                if clean_text(value)
            )
            for cell in unit.row_cells
        ),
        unit.evidence_text,
        *unit.path_nodes,
        *unit.units,
        *unit.footnotes,
        *(node.text for node in unit.flow_nodes),
        *(edge.label for edge in unit.flow_edges),
    ):
        cleaned = clean_text(value)
        if cleaned and cleaned not in values:
            values.append(cleaned)
    return " | ".join(values)


TABLE_ROW_EVIDENCE_TYPES = {"table_row", "row_column_relationship"}


def table_row_identity(unit: VisualEvidenceUnit) -> Tuple[str, Optional[int], str]:
    """Return a stable, document-agnostic identity for one semantic row."""
    header_values = [*unit.row_path, unit.row_header]
    normalized_parts: List[str] = []
    for raw in header_values:
        value = re.sub(
            r"[^\w%µ<>≥≤]+", " ", clean_text(raw).casefold()
        ).strip()
        if value and value not in normalized_parts:
            normalized_parts.append(value)
    normalized_header = " > ".join(normalized_parts)
    structure_id = clean_text(unit.structure_id)
    if not structure_id and unit.row_index is None and not normalized_header:
        structure_id = unit.evidence_unit_id
    return structure_id, unit.row_index, normalized_header


def self_contained_table_row_text(units: Sequence[VisualEvidenceUnit]) -> str:
    """Compose one retrievable row statement from explicit visual components."""
    captions: List[str] = []
    row_path: List[str] = []
    cell_values: List[str] = []
    fallback_values: List[str] = []
    footnotes: List[str] = []

    def append_unique(target: List[str], value: str) -> None:
        cleaned = clean_text(value)
        if cleaned and cleaned not in target:
            target.append(cleaned)

    for unit in units:
        append_unique(captions, unit.caption_or_label)
        for value in [*unit.row_path, unit.row_header]:
            append_unique(row_path, value)
        for cell in unit.row_cells:
            header = clean_text(cell.column_header)
            value = clean_text(cell.value)
            visible_unit = clean_text(cell.unit)
            markers = "".join(clean_text(marker) for marker in cell.footnote_markers)
            if not value:
                continue
            rendered_value = " ".join(part for part in (value, visible_unit) if part)
            if markers:
                rendered_value = f"{rendered_value}{markers}"
            append_unique(
                cell_values,
                f"{header}: {rendered_value}" if header else rendered_value,
            )
        append_unique(fallback_values, unit.evidence_text)
        for value in unit.footnotes:
            append_unique(footnotes, value)

    parts: List[str] = []
    if captions:
        parts.append(" | ".join(captions))
    if row_path:
        parts.append(" > ".join(row_path))
    if cell_values:
        parts.append("; ".join(cell_values))
    else:
        column_headers: List[str] = []
        for unit in units:
            for value in unit.column_headers:
                append_unique(column_headers, value)
        if column_headers:
            parts.append(" | ".join(column_headers))
        for value in fallback_values:
            if value not in parts:
                parts.append(value)
    if footnotes:
        parts.append("; ".join(footnotes))
    return "\n".join(part for part in parts if part)


def apply_table_row_semantics(
    draft: VisualAnnotationDraft,
    evidence_batch: VisualEvidenceBatch,
) -> Optional[Dict[str, Any]]:
    """Make one referenced visual row self-contained without domain guesses."""
    units_by_id = {
        unit.evidence_unit_id: unit for unit in evidence_batch.evidence_units
    }
    row_units = [
        units_by_id[unit_id]
        for unit_id in draft.evidence_unit_ids
        if unit_id in units_by_id
        and units_by_id[unit_id].evidence_type in TABLE_ROW_EVIDENCE_TYPES
    ]
    grouped: Dict[Tuple[str, Optional[int], str], List[VisualEvidenceUnit]] = {}
    for unit in row_units:
        grouped.setdefault(table_row_identity(unit), []).append(unit)
    if len(grouped) != 1:
        return None

    selected_units = next(iter(grouped.values()))
    subjects: List[str] = []
    for unit in selected_units:
        for value in [*unit.row_path, unit.row_header]:
            cleaned = clean_text(value)
            if cleaned and cleaned not in subjects:
                subjects.append(cleaned)
    existing_subjects = list(draft.context.subjects)
    draft.context.subjects = list(
        dict.fromkeys([*existing_subjects, *subjects])
    )
    row_text = self_contained_table_row_text(selected_units)
    if row_text:
        draft.evidence_text = row_text
    return {
        "kind": "deterministic_normalization",
        "annotation_focus": draft.evidence_text,
        "operations": [{
            "code": "make_table_row_self_contained",
            "evidence_unit_ids": [unit.evidence_unit_id for unit in selected_units],
            "subjects": subjects,
        }],
    }


def referenced_table_row_count(
    draft: VisualAnnotationDraft,
    evidence_batch: VisualEvidenceBatch,
) -> int:
    units_by_id = {
        unit.evidence_unit_id: unit for unit in evidence_batch.evidence_units
    }
    return len({
        table_row_identity(units_by_id[unit_id])
        for unit_id in draft.evidence_unit_ids
        if unit_id in units_by_id
        and units_by_id[unit_id].evidence_type in TABLE_ROW_EVIDENCE_TYPES
    })


def _path_predicate_text(predicate: FlowPathPredicate) -> str:
    node_text = clean_text(predicate.node_text)
    edge_label = clean_text(predicate.edge_label)
    return " -> ".join(value for value in (node_text, edge_label) if value)


NEGATIVE_FLOW_LABEL_RE = re.compile(
    r"^(?:nein|no|false|falsch|0)$",
    re.IGNORECASE,
)
POSITIVE_FLOW_LABEL_RE = re.compile(
    r"^(?:ja|yes|true|wahr|1)$",
    re.IGNORECASE,
)


def _flow_predicate_expression(predicate: FlowPathPredicate) -> LogicExpression:
    """Encode one graph edge without guessing document-specific clinical meaning."""
    node_text = clean_text(predicate.node_text)
    edge_label = clean_text(predicate.edge_label)
    if edge_label and NEGATIVE_FLOW_LABEL_RE.fullmatch(edge_label):
        return LogicExpression(
            operator="not",
            operands=[condition_expression(node_text)],
        )
    if not edge_label or POSITIVE_FLOW_LABEL_RE.fullmatch(edge_label):
        return condition_expression(node_text)
    return condition_expression(_path_predicate_text(predicate))


def _logic_covers_flow_node(
    expression: LogicExpression,
    node_text: str,
    *,
    require_not: bool = False,
    required_edge_label: str = "",
    under_not: bool = False,
) -> bool:
    if expression.operator == "condition":
        return (
            (not require_not or under_not)
            and _value_covers_flow_node(expression.value, node_text)
            and (
                not required_edge_label
                or _value_covers_flow_node(
                    expression.value, required_edge_label
                )
            )
        )
    return any(
        _logic_covers_flow_node(
            operand,
            node_text,
            require_not=require_not,
            required_edge_label=required_edge_label,
            under_not=under_not or expression.operator == "not",
        )
        for operand in expression.operands
    )


def _remove_flow_node_from_logic(
    expression: LogicExpression,
    node_text: str,
) -> LogicExpression:
    """Remove a mis-signed model leaf before graph-derived ancestry is inserted."""
    if expression.operator == "condition":
        if _value_covers_flow_node(expression.value, node_text):
            return LogicExpression(operator="all_of")
        return expression
    retained = [
        _remove_flow_node_from_logic(operand, node_text)
        for operand in expression.operands
    ]
    retained = [
        operand for operand in retained if not logic_expression_is_empty(operand)
    ]
    return normalize_logic_expression(
        LogicExpression(operator=expression.operator, operands=retained)
    )


def _dedupe_path_predicates(
    predicates: Iterable[FlowPathPredicate],
) -> List[FlowPathPredicate]:
    result: List[FlowPathPredicate] = []
    seen: set[Tuple[str, str]] = set()
    for predicate in predicates:
        key = (
            re.sub(r"[^\w%µ<>≥≤]+", " ", clean_text(predicate.node_text).casefold()).strip(),
            re.sub(r"[^\w%µ<>≥≤]+", " ", clean_text(predicate.edge_label).casefold()).strip(),
        )
        if not key[0] or key in seen:
            continue
        seen.add(key)
        result.append(predicate)
    return result


def _normalized_flow_anchor(value: str) -> str:
    normalized = re.sub(r"[^\w%µ<>≥≤]+", " ", clean_text(value).casefold()).strip()
    return re.sub(r"^\d+\s+", "", normalized).strip()


def _flow_anchors_match(first: str, second: str) -> bool:
    first_normalized = _normalized_flow_anchor(first)
    second_normalized = _normalized_flow_anchor(second)
    if not first_normalized or not second_normalized:
        return False
    if first_normalized == second_normalized:
        return True
    shorter, longer = sorted((first_normalized, second_normalized), key=len)
    if len(shorter) >= 20 and shorter in longer:
        return True
    return SequenceMatcher(None, first_normalized, second_normalized).ratio() >= 0.9


def _unit_continuation_anchors(unit: VisualEvidenceUnit) -> List[str]:
    return [
        value
        for value in (
            *unit.column_headers,
            unit.caption_or_label,
        )
        if clean_text(value)
    ]


def _derive_flowchart_paths(
    graph: VisualEvidenceUnit,
    max_paths: int,
) -> List[VisualEvidenceUnit]:
    """Enumerate every graph component without inventing ambiguous connections.

    A visual model can encode a hybrid flowchart/table as one graph while omitting
    the connector edges between a decision prompt and its visible branch rows.
    Explicit roots therefore identify the primary component, but they must not
    make other components disappear. A detached branch component is attached to
    the primary ancestry only when there is exactly one unresolved decision
    frontier and the detached root is explicitly typed as a branch. Otherwise it
    remains unresolved and is surfaced by semantic coverage.
    """
    nodes = {
        clean_text(node.node_id): node
        for node in graph.flow_nodes
        if clean_text(node.node_id) and clean_text(node.text)
    }
    adjacency: Dict[str, List[Any]] = {node_id: [] for node_id in nodes}
    indegree: Dict[str, int] = {node_id: 0 for node_id in nodes}
    invalid_edges = 0
    for edge in graph.flow_edges:
        source_id = clean_text(edge.source_id)
        target_id = clean_text(edge.target_id)
        if source_id not in nodes or target_id not in nodes:
            invalid_edges += 1
            continue
        adjacency[source_id].append(edge)
        indegree[target_id] += 1

    declared_roots = [
        clean_text(node_id)
        for node_id in graph.root_node_ids
        if clean_text(node_id) in nodes
    ]
    inferred_roots = [node_id for node_id, count in indegree.items() if count == 0]
    roots = declared_roots or inferred_roots
    terminal_roles = {"action", "no_action", "endpoint"}
    frontier_roles = {"question", "branch", "context"}
    derived: List[VisualEvidenceUnit] = []
    path_records: List[Tuple[VisualEvidenceUnit, List[str], bool, bool]] = []
    visited_nodes: set[str] = set()
    limit_hit = False

    def terminal_variants(value: str) -> List[str]:
        parts = [
            clean_text(part)
            for part in re.split(r"\n+|\s*[;•]\s*", value)
            if clean_text(part)
        ]
        action_like = [
            part
            for part in parts
            if re.search(
                r"(?i)\b(?:geben|Gabe|verabreich\w*|applizier\w*|"
                r"erhöh\w*|reduzier\w*|fortführ\w*|beibehalt\w*|"
                r"bestimm\w*|kontrollier\w*|überwach\w*|aushändig\w*|"
                r"nicht\s+(?:erforderlich|notwendig))\b",
                part,
            )
        ]
        return parts if len(action_like) >= 2 and len(action_like) == len(parts) else [clean_text(value)]

    def emit(
        node_ids: List[str],
        edges: List[Any],
        *,
        complete: bool,
        reason: str = "",
        terminal_text: str = "",
        disconnected: bool = False,
    ) -> None:
        nonlocal limit_hit
        if len(derived) >= max_paths:
            limit_hit = True
            return
        path_parts: List[str] = [
            terminal_text
            if terminal_text and len(node_ids) == 1
            else clean_text(nodes[node_ids[0]].text)
        ]
        for edge, target_id in zip(edges, node_ids[1:]):
            label = clean_text(edge.label)
            if label:
                path_parts.append(label)
            path_parts.append(
                terminal_text
                if terminal_text and target_id == node_ids[-1]
                else clean_text(nodes[target_id].text)
            )
        path_parts = [value for value in path_parts if value]
        path_predicates: List[FlowPathPredicate] = []
        for edge, source_id in zip(edges, node_ids[:-1]):
            source_node = nodes[source_id]
            edge_label = clean_text(edge.label)
            if (
                source_node.role in {"question", "branch"}
                or edge_label
                or len(adjacency.get(source_id, [])) > 1
            ):
                path_predicates.append(
                    FlowPathPredicate(
                        node_id=source_id,
                        node_text=clean_text(source_node.text),
                        edge_label=edge_label,
                    )
                )
        path_predicates = _dedupe_path_predicates(path_predicates)
        resolved_terminal_text = (
            terminal_text
            if terminal_text
            else clean_text(nodes[node_ids[-1]].text)
        )
        path_index = len(derived) + 1
        context_parts = [reason]
        if disconnected:
            context_parts.insert(0, "disconnected_graph_component")
        unit = VisualEvidenceUnit(
            evidence_unit_id=f"{graph.evidence_unit_id}:path:{path_index:03d}",
            evidence_text=" -> ".join(path_parts),
            evidence_type=(
                "flowchart_path"
                if complete and not disconnected
                else "flowchart_incomplete_path"
            ),
            source_modality=graph.source_modality,
            path_nodes=path_parts,
            path_predicates=path_predicates,
            path_root_text=clean_text(nodes[node_ids[0]].text),
            path_terminal_text=resolved_terminal_text,
            caption_or_label=graph.caption_or_label,
            footnotes=list(graph.footnotes),
            context_note="; ".join(value for value in context_parts if value),
            related_unit_ids=[graph.evidence_unit_id],
            coverage_role=("rule" if complete and not disconnected else "uncertain"),
            structure_id=graph.structure_id or graph.evidence_unit_id,
            category_id=graph.category_id,
            derived_from_unit_id=graph.evidence_unit_id,
        )
        derived.append(unit)
        path_records.append((unit, list(node_ids), disconnected, complete))

    def walk(
        node_id: str,
        node_ids: List[str],
        edges: List[Any],
        *,
        disconnected: bool = False,
    ) -> None:
        nonlocal limit_hit
        if len(derived) >= max_paths:
            limit_hit = True
            return
        if node_id in node_ids:
            emit(
                node_ids,
                edges,
                complete=False,
                reason="cycle_detected",
                disconnected=disconnected,
            )
            return
        visited_nodes.add(node_id)
        next_node_ids = [*node_ids, node_id]
        outgoing = adjacency.get(node_id, [])
        if not outgoing:
            complete = nodes[node_id].role in terminal_roles
            variants = terminal_variants(nodes[node_id].text) if complete else [""]
            for variant in variants:
                emit(
                    next_node_ids,
                    edges,
                    complete=complete,
                    reason="" if complete else "path_does_not_end_in_clinical_endpoint",
                    terminal_text=variant,
                    disconnected=disconnected,
                )
            return
        for edge in outgoing:
            walk(
                clean_text(edge.target_id),
                next_node_ids,
                [*edges, edge],
                disconnected=disconnected,
            )

    for root_id in roots:
        walk(root_id, [], [])
        if len(derived) >= max_paths:
            break

    # Explicit roots are useful but not authoritative coverage declarations.
    # Walk every weakly disconnected component that they did not reach. With no
    # declared roots, all zero-indegree components were already ordinary roots.
    if declared_roots and len(derived) < max_paths:
        uncovered = set(nodes) - visited_nodes
        undirected: Dict[str, set[str]] = {node_id: set() for node_id in uncovered}
        for source_id, outgoing in adjacency.items():
            if source_id not in uncovered:
                continue
            for edge in outgoing:
                target_id = clean_text(edge.target_id)
                if target_id in uncovered:
                    undirected[source_id].add(target_id)
                    undirected[target_id].add(source_id)

        remaining = set(uncovered)
        components: List[set[str]] = []
        while remaining:
            start = min(remaining)
            component: set[str] = set()
            stack = [start]
            while stack:
                current = stack.pop()
                if current in component:
                    continue
                component.add(current)
                stack.extend(undirected.get(current, set()) - component)
            remaining -= component
            components.append(component)

        for component in components:
            component_indegree = {node_id: 0 for node_id in component}
            for source_id in component:
                for edge in adjacency.get(source_id, []):
                    target_id = clean_text(edge.target_id)
                    if target_id in component:
                        component_indegree[target_id] += 1
            component_roots = [
                node_id
                for node_id in sorted(component)
                if component_indegree[node_id] == 0
            ]
            # A rootless component is cyclic or malformed. Starting from one
            # deterministic node preserves it as unresolved evidence.
            if not component_roots:
                component_roots = [min(component)]
            for root_id in component_roots:
                walk(root_id, [], [], disconnected=True)
                if len(derived) >= max_paths:
                    break
            if len(derived) >= max_paths:
                break

        primary_connectors = [
            (unit, node_ids)
            for unit, node_ids, disconnected, complete in path_records
            if not disconnected
            and not complete
            and node_ids
            and nodes[node_ids[-1]].role in frontier_roles
            and unit.context_note.startswith("path_does_not_end_in_clinical_endpoint")
        ]
        detached_paths = [
            (unit, node_ids)
            for unit, node_ids, disconnected, complete in path_records
            if disconnected and complete and node_ids
        ]
        ambiguous_detached = [
            record
            for record in path_records
            if record[2] and not record[3]
        ]
        unique_frontier_role = (
            nodes[primary_connectors[0][1][-1]].role
            if len(primary_connectors) == 1
            else ""
        )
        detached_root_ids = {
            node_ids[0] for _, node_ids in detached_paths if node_ids
        }

        # Missing connector edges can be recovered without guessing only when
        # one primary frontier exists and every detached clinical path starts at
        # an explicit branch node. The branch node text is the selected branch
        # value; arbitrary action/context roots are never promoted this way.
        if (
            len(primary_connectors) == 1
            and detached_paths
            and not ambiguous_detached
            and all(nodes[node_ids[0]].role == "branch" for _, node_ids in detached_paths)
            and (
                unique_frontier_role in {"question", "branch"}
                or (
                    unique_frontier_role == "context"
                    and len(detached_root_ids) >= 2
                )
            )
        ):
            connector, connector_node_ids = primary_connectors[0]
            frontier_id = connector_node_ids[-1]
            frontier_text = clean_text(nodes[frontier_id].text)
            for unit, node_ids in detached_paths:
                detached_root_id = node_ids[0]
                branch_text = clean_text(nodes[node_ids[0]].text)
                unit.path_nodes = [*connector.path_nodes, *unit.path_nodes]
                unit.evidence_text = " -> ".join(
                    value for value in unit.path_nodes if clean_text(value)
                )
                # The new frontier -> branch predicate already carries the
                # selected category. Drop the branch-root placeholder that was
                # created only because the detached component had no parent.
                local_predicates = [
                    predicate
                    for predicate in unit.path_predicates
                    if not (
                        predicate.node_id == detached_root_id
                        and not clean_text(predicate.edge_label)
                    )
                ]
                unit.path_predicates = _dedupe_path_predicates([
                    *connector.path_predicates,
                    FlowPathPredicate(
                        node_id=frontier_id,
                        node_text=frontier_text,
                        edge_label=branch_text,
                    ),
                    *local_predicates,
                ])
                unit.path_root_text = connector.path_root_text
                unit.evidence_type = "flowchart_path"
                unit.coverage_role = "rule"
                unit.context_note = (
                    "ancestry_recovered_from_unique_disconnected_branch_component"
                )

            connector.coverage_role = "context_only"
            connector.context_note = "; ".join(
                value
                for value in [
                    connector.context_note,
                    "connector_consumed_by_disconnected_branch_recovery",
                ]
                if value
            )

    represented_node_ids = {
        node_id
        for _, node_ids, _, _ in path_records
        for node_id in node_ids
    }
    uncovered_clinical_ids = [
        node_id
        for node_id, node in nodes.items()
        if node.role in terminal_roles and node_id not in represented_node_ids
    ]
    if uncovered_clinical_ids:
        derived.append(
            VisualEvidenceUnit(
                evidence_unit_id=f"{graph.evidence_unit_id}:path:uncovered",
                evidence_text=" | ".join(
                    clean_text(nodes[node_id].text)
                    for node_id in uncovered_clinical_ids
                ),
                evidence_type="flowchart_unresolved_nodes",
                source_modality=graph.source_modality,
                caption_or_label=graph.caption_or_label,
                footnotes=list(graph.footnotes),
                context_note=(
                    "uncovered_clinical_node_ids=" + ",".join(uncovered_clinical_ids)
                ),
                related_unit_ids=[graph.evidence_unit_id],
                coverage_role="uncertain",
                structure_id=graph.structure_id or graph.evidence_unit_id,
                category_id=graph.category_id,
                derived_from_unit_id=graph.evidence_unit_id,
            )
        )

    if not roots or not derived:
        derived.append(
            VisualEvidenceUnit(
                evidence_unit_id=f"{graph.evidence_unit_id}:path:001",
                evidence_text=visual_unit_text(graph),
                evidence_type="flowchart_incomplete_path",
                source_modality=graph.source_modality,
                caption_or_label=graph.caption_or_label,
                context_note="graph_has_no_resolvable_root_or_terminal_path",
                related_unit_ids=[graph.evidence_unit_id],
                coverage_role="uncertain",
                structure_id=graph.structure_id or graph.evidence_unit_id,
                derived_from_unit_id=graph.evidence_unit_id,
            )
        )
    if invalid_edges:
        for unit in derived:
            unit.context_note = "; ".join(
                value for value in [unit.context_note, f"invalid_edges={invalid_edges}"] if value
            )
    if limit_hit:
        derived.append(
            VisualEvidenceUnit(
                evidence_unit_id=f"{graph.evidence_unit_id}:path:limit",
                evidence_text=graph.caption_or_label or "Flowchart",
                evidence_type="flowchart_incomplete_path",
                source_modality=graph.source_modality,
                context_note=f"path_limit_reached:{max_paths}",
                related_unit_ids=[graph.evidence_unit_id],
                coverage_role="uncertain",
                structure_id=graph.structure_id or graph.evidence_unit_id,
                derived_from_unit_id=graph.evidence_unit_id,
            )
        )
    return derived


def compose_flowchart_continuations(
    batch: VisualEvidenceBatch,
    max_composed_paths: int,
) -> VisualEvidenceBatch:
    """Join graph fragments and rule rows through a shared continuation anchor.

    Visual extraction may represent one visible algorithm as multiple graph units
    and a table. An incomplete path ending at a question is therefore a connector,
    not a discarded branch. This function composes that connector with another
    derived path whose root repeats the question, or with a rule unit whose column
    header repeats it. Alternative upstream paths produce separate composed units.
    """
    original_units = list(batch.evidence_units)
    path_targets = [
        unit
        for unit in original_units
        if unit.evidence_type in {"flowchart_path", "flowchart_incomplete_path"}
        and clean_text(unit.path_root_text)
    ]
    rule_targets = [
        unit
        for unit in original_units
        if unit.coverage_role == "rule"
        and unit.evidence_type not in {
            "flowchart_graph", "flowchart_path", "flowchart_incomplete_path"
        }
    ]
    queue: List[VisualEvidenceUnit] = [
        unit
        for unit in original_units
        if unit.evidence_type == "flowchart_incomplete_path"
        and unit.context_note.startswith("path_does_not_end_in_clinical_endpoint")
        and clean_text(unit.path_terminal_text)
    ]
    generated: List[VisualEvidenceUnit] = []
    generated_origin: Dict[str, str] = {}
    shadowed_target_ids: set[str] = set()
    seen_compositions: set[Tuple[str, Tuple[Tuple[str, str], ...]]] = set()

    def predicate_signature(
        predicates: Sequence[FlowPathPredicate],
    ) -> Tuple[Tuple[str, str], ...]:
        return tuple(
            (
                _normalized_flow_anchor(predicate.node_text),
                _normalized_flow_anchor(predicate.edge_label),
            )
            for predicate in _dedupe_path_predicates(predicates)
        )

    def reserve_id(base_id: str) -> str:
        existing_ids = {
            unit.evidence_unit_id for unit in [*original_units, *generated]
        }
        index = 1
        candidate = f"{base_id}:ancestry:{index:03d}"
        while candidate in existing_ids:
            index += 1
            candidate = f"{base_id}:ancestry:{index:03d}"
        return candidate

    while queue and len(generated) < max(1, max_composed_paths):
        connector = queue.pop(0)
        anchor = clean_text(connector.path_terminal_text)
        connector_lineage = {
            connector.evidence_unit_id,
            *connector.related_unit_ids,
        }

        for target in path_targets:
            if len(generated) >= max(1, max_composed_paths):
                break
            if target.evidence_unit_id in connector_lineage:
                continue
            if not _flow_anchors_match(anchor, target.path_root_text):
                continue
            predicates = _dedupe_path_predicates(
                [*connector.path_predicates, *target.path_predicates]
            )
            signature = (target.evidence_unit_id, predicate_signature(predicates))
            if signature in seen_compositions:
                continue
            seen_compositions.add(signature)

            composed = model_validate(
                VisualEvidenceUnit,
                model_dump_jsonable(target),
            )
            tail_nodes = list(target.path_nodes)
            if tail_nodes and _flow_anchors_match(anchor, tail_nodes[0]):
                tail_nodes = tail_nodes[1:]
            composed.path_nodes = [*connector.path_nodes, *tail_nodes]
            composed.evidence_text = " -> ".join(
                value for value in composed.path_nodes if clean_text(value)
            )
            composed.path_predicates = predicates
            composed.path_root_text = connector.path_root_text or target.path_root_text
            composed.path_terminal_text = target.path_terminal_text
            composed.related_unit_ids = list(dict.fromkeys([
                *connector.related_unit_ids,
                connector.evidence_unit_id,
                *target.related_unit_ids,
                target.evidence_unit_id,
            ]))
            composed.evidence_unit_id = reserve_id(target.evidence_unit_id)
            generated.append(composed)
            generated_origin[composed.evidence_unit_id] = target.evidence_unit_id
            shadowed_target_ids.add(target.evidence_unit_id)
            if composed.evidence_type == "flowchart_incomplete_path":
                # Prefer the most deeply composed connector before emitting
                # shorter partial continuations against table/list rules.
                queue.insert(0, composed)

    all_connectors = [
        unit
        for unit in [*original_units, *generated]
        if unit.evidence_type == "flowchart_incomplete_path"
        and unit.context_note.startswith("path_does_not_end_in_clinical_endpoint")
        and clean_text(unit.path_terminal_text)
    ]
    connector_predicate_sets = {
        unit.evidence_unit_id: set(predicate_signature(unit.path_predicates))
        for unit in all_connectors
    }
    maximal_connectors = [
        unit
        for unit in all_connectors
        if not any(
            _flow_anchors_match(unit.path_terminal_text, other.path_terminal_text)
            and connector_predicate_sets[unit.evidence_unit_id]
            < connector_predicate_sets[other.evidence_unit_id]
            for other in all_connectors
            if other.evidence_unit_id != unit.evidence_unit_id
        )
    ]

    for connector in maximal_connectors:
        if len(generated) >= max(1, max_composed_paths):
            break
        anchor = clean_text(connector.path_terminal_text)
        connector_lineage = {
            connector.evidence_unit_id,
            *connector.related_unit_ids,
        }
        for target in rule_targets:
            if len(generated) >= max(1, max_composed_paths):
                break
            if target.evidence_unit_id in connector_lineage:
                continue
            if not any(
                _flow_anchors_match(anchor, candidate)
                for candidate in _unit_continuation_anchors(target)
            ):
                continue
            predicates = _dedupe_path_predicates(connector.path_predicates)
            signature = (target.evidence_unit_id, predicate_signature(predicates))
            if signature in seen_compositions:
                continue
            seen_compositions.add(signature)

            composed = model_validate(
                VisualEvidenceUnit,
                model_dump_jsonable(target),
            )
            composed.evidence_unit_id = reserve_id(target.evidence_unit_id)
            composed.evidence_type = "flowchart_path"
            composed.coverage_role = "rule"
            composed.path_nodes = [*connector.path_nodes, clean_text(target.evidence_text)]
            composed.evidence_text = " -> ".join(
                value for value in composed.path_nodes if clean_text(value)
            )
            composed.path_predicates = predicates
            composed.path_root_text = connector.path_root_text
            composed.path_terminal_text = clean_text(target.evidence_text)
            composed.context_note = "ancestry_composed_from_flowchart_continuation"
            composed.derived_from_unit_id = (
                connector.derived_from_unit_id or connector.evidence_unit_id
            )
            composed.related_unit_ids = list(dict.fromkeys([
                *connector.related_unit_ids,
                connector.evidence_unit_id,
                target.evidence_unit_id,
                *target.related_unit_ids,
            ]))
            generated.append(composed)
            generated_origin[composed.evidence_unit_id] = target.evidence_unit_id
            shadowed_target_ids.add(target.evidence_unit_id)

    generated_by_origin: Dict[str, List[VisualEvidenceUnit]] = {}
    for unit in generated:
        if unit.evidence_type != "flowchart_path":
            continue
        generated_by_origin.setdefault(
            generated_origin[unit.evidence_unit_id], []
        ).append(unit)
    for candidates in generated_by_origin.values():
        predicate_sets = {
            unit.evidence_unit_id: set(predicate_signature(unit.path_predicates))
            for unit in candidates
        }
        for unit in candidates:
            current = predicate_sets[unit.evidence_unit_id]
            if any(
                current < other
                for other_id, other in predicate_sets.items()
                if other_id != unit.evidence_unit_id
            ):
                unit.coverage_role = "context_only"
                unit.context_note = "; ".join(
                    value
                    for value in [
                        unit.context_note,
                        "partial_ancestry_shadowed_by_complete_composition",
                    ]
                    if value
                )

    for unit in original_units:
        if unit.evidence_unit_id in shadowed_target_ids and unit.evidence_type != "flowchart_incomplete_path":
            unit.coverage_role = "context_only"
    batch.evidence_units.extend(generated)
    return batch


def ensure_visual_unit_ids(
    batch: VisualEvidenceBatch,
    bundle: VisualContextBundle,
    start_index: int = 1,
    reserved_ids: Optional[Sequence[str]] = None,
    max_flowchart_paths: int = 64,
) -> VisualEvidenceBatch:
    placeholder_id = bundle.placeholder.placeholder_id or f"visual:p{bundle.placeholder.page}:b{bundle.placeholder.blob_index}"
    administrative_re = re.compile(
        r"(?i)\b(?:version|revision|freigabe|erstellt|geprüft|autor|seite\s+\d|copyright)\b"
    )
    context_types = {"caption", "legend", "table_header", "row_header", "footnote"}
    rule_types = {
        "table_row", "row_column_relationship",
        "graph_threshold", "chart_zone", "checklist_item", "form_item",
    }
    reserved = {clean_text(value) for value in (reserved_ids or []) if clean_text(value)}
    used_ids = set(reserved)
    next_index = max(1, start_index)
    for unit in batch.evidence_units:
        proposed = clean_text(unit.evidence_unit_id)
        if not proposed or proposed in used_ids:
            candidate = f"{placeholder_id}:unit:{next_index:03d}"
            while candidate in used_ids:
                next_index += 1
                candidate = f"{placeholder_id}:unit:{next_index:03d}"
            unit.evidence_unit_id = candidate
            used_ids.add(candidate)
            next_index += 1
        else:
            unit.evidence_unit_id = proposed
            used_ids.add(proposed)
        if unit.evidence_type in TABLE_ROW_EVIDENCE_TYPES:
            if not unit.row_path and clean_text(unit.row_header):
                unit.row_path = [clean_text(unit.row_header)]
            if not unit.row_header and unit.row_path:
                unit.row_header = clean_text(unit.row_path[-1])
            if not unit.column_headers and unit.row_cells:
                unit.column_headers = list(
                    dict.fromkeys(
                        clean_text(cell.column_header)
                        for cell in unit.row_cells
                        if clean_text(cell.column_header)
                    )
                )
        if not unit.structure_id:
            unit.structure_id = (
                unit.evidence_unit_id
                if (unit.evidence_type or "").casefold() == "flowchart_graph"
                else placeholder_id
            )
        if unit.coverage_role == "uncertain":
            evidence_type = (unit.evidence_type or "").casefold()
            text = visual_unit_text(unit)
            if administrative_re.search(text):
                unit.coverage_role = "administrative"
            elif evidence_type in context_types:
                unit.coverage_role = "context_only"
            elif evidence_type in rule_types:
                unit.coverage_role = "rule"

    derived_paths: List[VisualEvidenceUnit] = []
    for unit in batch.evidence_units:
        evidence_type = (unit.evidence_type or "").casefold()
        if evidence_type == "flowchart_graph":
            paths = _derive_flowchart_paths(unit, max(1, max_flowchart_paths))
            if paths:
                unit.coverage_role = "context_only"
                derived_paths.extend(paths)
            else:
                unit.coverage_role = "uncertain"
        elif evidence_type in {"flowchart_path", "algorithm_branch"} and not unit.derived_from_unit_id:
            # Old/model-authored paths are retained for diagnostics but never
            # accepted as complete graph evidence.
            unit.coverage_role = "uncertain"
            unit.evidence_type = "flowchart_incomplete_path"
            unit.context_note = "; ".join(
                value
                for value in [unit.context_note, "model_generated_path_rejected"]
                if value
            )

    for unit in derived_paths:
        if unit.evidence_unit_id in used_ids:
            suffix = 1
            base_id = unit.evidence_unit_id
            while f"{base_id}:{suffix}" in used_ids:
                suffix += 1
            unit.evidence_unit_id = f"{base_id}:{suffix}"
        used_ids.add(unit.evidence_unit_id)
        batch.evidence_units.append(unit)
    valid_ids = {unit.evidence_unit_id for unit in batch.evidence_units} | reserved
    for unit in batch.evidence_units:
        unit.related_unit_ids = [
            unit_id for unit_id in dict.fromkeys(unit.related_unit_ids)
            if unit_id in valid_ids and unit_id != unit.evidence_unit_id
        ]
    return batch


def _visual_retry_settings(config: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    return batch_retry_settings(config, settings, "vision")


def call_visual_evidence_batch(
    bundle: VisualContextBundle,
    config: Dict[str, Any],
    max_evidence_units: int,
    existing_evidence: Optional[VisualEvidenceBatch] = None,
) -> Tuple[VisualEvidenceBatch, List[Dict[str, Any]]]:
    settings = vision_settings(config)
    messages = (
        build_visual_evidence_continuation_messages(
            bundle,
            existing_evidence,
            max_evidence_units,
        )
        if existing_evidence is not None
        else build_visual_evidence_messages(bundle, max_evidence_units=max_evidence_units)
    )
    id_start = len(existing_evidence.evidence_units) + 1 if existing_evidence is not None else 1
    reserved_ids = (
        [unit.evidence_unit_id for unit in existing_evidence.evidence_units]
        if existing_evidence is not None
        else []
    )

    def invoke(call_settings: Dict[str, Any]) -> str:
        return call_llm_vision_raw(
            api_url=call_settings["api_url"],
            model_name=call_settings["model_name"],
            messages=messages,
            temperature=call_settings["temperature"],
            max_tokens=call_settings["max_tokens"],
            timeout_seconds=call_settings["timeout_seconds"],
            enable_thinking=call_settings.get("enable_thinking"),
            reject_truncation=True,
        )

    diagnostics: List[Dict[str, Any]] = []
    first_raw = ""
    try:
        first_raw = invoke(settings)
        batch = parse_llm_json(
            first_raw,
            VisualEvidenceBatch,
            settings["allow_json_extraction"],
            require_top_level_wrapper=True,
        )
        return ensure_visual_unit_ids(
            batch,
            bundle,
            start_index=id_start,
            reserved_ids=reserved_ids,
            max_flowchart_paths=int(config.get("vision", {}).get("max_flowchart_paths", 64)),
        ), diagnostics
    except (TruncatedLLMResponseError, ValueError) as first_error:
        if isinstance(first_error, TruncatedLLMResponseError):
            first_raw = first_error.raw_text
        elif first_raw:
            logging.error("Rejected malformed visual evidence batch raw_response=%r", first_raw)
        retry_settings = _visual_retry_settings(config, settings)
        retry_raw = ""
        try:
            retry_raw = invoke(retry_settings)
            batch = parse_llm_json(
                retry_raw,
                VisualEvidenceBatch,
                retry_settings["allow_json_extraction"],
                require_top_level_wrapper=True,
            )
            diagnostics.append(
                {
                    "kind": "visual_batch_recovery",
                    "stage": "evidence",
                    "status": "complete_after_retry",
                    "retry_max_tokens": retry_settings["max_tokens"],
                }
            )
            return ensure_visual_unit_ids(
                batch,
                bundle,
                start_index=id_start,
                reserved_ids=reserved_ids,
                max_flowchart_paths=int(config.get("vision", {}).get("max_flowchart_paths", 64)),
            ), diagnostics
        except (TruncatedLLMResponseError, ValueError) as retry_error:
            if isinstance(retry_error, TruncatedLLMResponseError):
                retry_raw = retry_error.raw_text
            if retry_raw:
                logging.error("Rejected malformed visual evidence retry raw_response=%r", retry_raw)
            recovered = recover_partial_batch(retry_raw or first_raw, VisualEvidenceBatch)
            if isinstance(recovered, VisualEvidenceBatch) and recovered.evidence_units:
                diagnostics.append(
                    {
                        "kind": "visual_batch_recovery",
                        "stage": "evidence",
                        "status": "partial",
                        "recovered_items": len(recovered.evidence_units),
                    }
                )
                return ensure_visual_unit_ids(
                    recovered,
                    bundle,
                    start_index=id_start,
                    reserved_ids=reserved_ids,
                    max_flowchart_paths=int(config.get("vision", {}).get("max_flowchart_paths", 64)),
                ), diagnostics
            raise retry_error


def fallback_visual_annotations_from_evidence(
    evidence_batch: VisualEvidenceBatch,
    max_annotations: int = 12,
) -> VisualAnnotationBatch:
    """Preserve unresolved visual evidence without inventing action semantics."""
    drafts: List[VisualAnnotationDraft] = []
    seen: set[str] = set()
    for unit in evidence_batch.evidence_units:
        # Context/header units are preserved in coverage, not multiplied into
        # standalone annotations. Only explicit clinical rule units get a raw
        # speculative record when semantic conversion remains impossible.
        if unit.coverage_role != "rule":
            continue
        evidence_text = visual_unit_text(unit)
        normalized = re.sub(r"\s+", " ", evidence_text.casefold()).strip()
        if not evidence_text or normalized in seen:
            continue
        seen.add(normalized)
        draft = VisualAnnotationDraft(
            evidence_text=evidence_text,
            source_modality="image",
            evidence_unit_ids=[unit.evidence_unit_id],
            summary=(
                "Die visuelle Evidenz beschreibt folgenden klinisch relevanten "
                f"Sachverhalt: {evidence_text}"
            )[:800],
            context=CandidateContext(),
            recommendation=CandidateRecommendation(
                type="other",
                strength="unspecified",
                certainty="speculative",
            ),
            actions=CandidateActions(),
            timing=[],
            logic=CandidateLogic(),
        )
        apply_table_row_semantics(draft, evidence_batch)
        drafts.append(draft)
        if len(drafts) >= max_annotations:
            break
    return VisualAnnotationBatch(annotations=drafts)


def normalize_visual_draft_unit_ids(
    draft: VisualAnnotationDraft,
    evidence_batch: VisualEvidenceBatch,
) -> None:
    units_by_id = {unit.evidence_unit_id: unit for unit in evidence_batch.evidence_units}
    valid_ids = [unit_id for unit_id in dict.fromkeys(draft.evidence_unit_ids) if unit_id in units_by_id]
    if not valid_ids and clean_text(draft.evidence_text):
        focus = re.sub(r"[^\w%µ<>≥≤]+", " ", draft.evidence_text.casefold()).strip()
        scored: List[Tuple[float, str]] = []
        for unit in evidence_batch.evidence_units:
            unit_text = re.sub(r"[^\w%µ<>≥≤]+", " ", visual_unit_text(unit).casefold()).strip()
            if not focus or not unit_text:
                continue
            if focus == unit_text:
                score = 1.0
            elif min(len(focus), len(unit_text)) >= 12 and (focus in unit_text or unit_text in focus):
                score = 0.92
            else:
                focus_tokens = set(focus.split())
                unit_tokens = set(unit_text.split())
                token_score = len(focus_tokens & unit_tokens) / len(focus_tokens | unit_tokens) if focus_tokens or unit_tokens else 0.0
                score = max(token_score, SequenceMatcher(None, focus, unit_text).ratio())
            scored.append((score, unit.evidence_unit_id))
        if scored:
            best_score = max(score for score, _ in scored)
            if best_score >= 0.62:
                valid_ids = [unit_id for score, unit_id in scored if score >= max(0.62, best_score - 0.05)]
    draft.evidence_unit_ids = valid_ids


def reconcile_visual_semantic_coverage(
    reported: SemanticCoverage,
    drafts: Sequence[VisualAnnotationDraft],
    evidence_batch: VisualEvidenceBatch,
) -> SemanticCoverage:
    by_id = {
        unit.evidence_unit_id: unit
        for unit in evidence_batch.evidence_units
        if unit.evidence_unit_id
    }
    expected = {
        unit_id
        for unit_id, unit in by_id.items()
        if unit.coverage_role == "rule"
        or (
            unit.coverage_role == "uncertain"
            and unit.evidence_type != "flowchart_graph"
        )
    }
    context_only = {
        unit_id
        for unit_id, unit in by_id.items()
        if unit.coverage_role in {"context_only", "administrative"}
    }
    context_only.update(
        unit_id
        for unit_id in reported.context_only_segment_ids
        if unit_id in by_id
        and by_id[unit_id].coverage_role in {"context_only", "administrative"}
    )
    covered = {
        unit_id
        for draft in drafts
        for unit_id in draft.evidence_unit_ids
        if unit_id in expected
        and by_id[unit_id].evidence_type != "flowchart_incomplete_path"
    }
    unresolved = expected - covered
    return SemanticCoverage(
        reviewed_segment_ids=sorted(by_id),
        covered_segment_ids=sorted(covered),
        context_only_segment_ids=sorted(context_only),
        unresolved_segment_ids=sorted(unresolved),
        coverage_complete=not unresolved,
    )


def visual_conversion_groups(
    units: Sequence[VisualEvidenceUnit],
    target_size: int,
) -> List[List[VisualEvidenceUnit]]:
    """Keep one semantic table row isolated across conversion retries."""
    grouped: Dict[str, List[VisualEvidenceUnit]] = {}
    order: List[str] = []
    for unit in units:
        if unit.evidence_type in TABLE_ROW_EVIDENCE_TYPES:
            structure_id, row_index, row_header = table_row_identity(unit)
            key = f"row:{structure_id}:{row_index}:{row_header}"
        else:
            key = (
                f"category:{unit.structure_id}:{unit.category_id}"
                if unit.structure_id and unit.category_id
                else f"unit:{unit.evidence_unit_id}"
            )
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(unit)

    batches: List[List[VisualEvidenceUnit]] = []
    current: List[VisualEvidenceUnit] = []
    for key in order:
        group = grouped[key]
        if key.startswith("row:"):
            if current:
                batches.append(current)
                current = []
            batches.append(group)
            continue
        if current and len(current) + len(group) > target_size:
            batches.append(current)
            current = []
        current.extend(group)
        if len(current) >= target_size:
            batches.append(current)
            current = []
    if current:
        batches.append(current)
    return batches


def initial_visual_conversion_batches(
    evidence_batch: VisualEvidenceBatch,
    target_size: int,
) -> List[VisualEvidenceBatch]:
    """Bound table conversion batches while preserving row-level recovery.

    Several rows may share one efficient initial call, but each row remains a
    distinct evidence unit. Any draft that references more than one row is
    rejected later and only those uncovered rows are retried individually.
    """
    units_by_id = {
        unit.evidence_unit_id: unit for unit in evidence_batch.evidence_units
    }
    table_groups: Dict[
        Tuple[str, Optional[int], str], List[VisualEvidenceUnit]
    ] = {}
    table_rule_ids: set[str] = set()
    for unit in evidence_batch.evidence_units:
        if (
            unit.evidence_type in TABLE_ROW_EVIDENCE_TYPES
            and unit.coverage_role in {"rule", "uncertain"}
        ):
            table_groups.setdefault(table_row_identity(unit), []).append(unit)
            table_rule_ids.add(unit.evidence_unit_id)

    batches: List[VisualEvidenceBatch] = []
    packed_row_groups: List[List[VisualEvidenceUnit]] = []
    current_rows: List[VisualEvidenceUnit] = []
    for row_units in table_groups.values():
        if current_rows and len(current_rows) + len(row_units) > max(1, target_size):
            packed_row_groups.append(current_rows)
            current_rows = []
        current_rows.extend(row_units)
    if current_rows:
        packed_row_groups.append(current_rows)

    for row_units in packed_row_groups:
        related_ids = {
            related_id
            for unit in row_units
            for related_id in unit.related_unit_ids
        }
        supporting_units = [
            units_by_id[unit_id]
            for unit_id in related_ids
            if unit_id in units_by_id
            and units_by_id[unit_id].evidence_unit_id not in table_rule_ids
        ]
        batches.append(
            VisualEvidenceBatch(evidence_units=[*row_units, *supporting_units])
        )

    remaining_rule_units = [
        unit
        for unit in evidence_batch.evidence_units
        if unit.evidence_unit_id not in table_rule_ids
        and unit.coverage_role in {"rule", "uncertain"}
        and unit.evidence_type != "flowchart_incomplete_path"
    ]
    if remaining_rule_units:
        related_ids = {
            related_id
            for unit in remaining_rule_units
            for related_id in unit.related_unit_ids
        }
        included_ids = {
            unit.evidence_unit_id for unit in remaining_rule_units
        } | related_ids
        batches.append(
            VisualEvidenceBatch(
                evidence_units=[
                    unit
                    for unit in evidence_batch.evidence_units
                    if unit.evidence_unit_id in included_ids
                ]
            )
        )
    return batches


def visual_conversion_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    conversion_settings = llm_settings(config)
    vision_cfg = config.get("vision", {})
    conversion_settings["max_tokens"] = int(
        vision_cfg.get(
            "conversion_max_tokens",
            vision_cfg.get("max_tokens", conversion_settings["max_tokens"]),
        )
    )
    conversion_settings["enable_thinking"] = bool(
        vision_cfg.get("conversion_enable_thinking", False)
    )
    if vision_cfg.get("conversion_structured_output_mode"):
        conversion_settings["mode"] = vision_cfg["conversion_structured_output_mode"]
    return conversion_settings


def convert_visual_evidence_batch(
    bundle: VisualContextBundle,
    evidence_batch: VisualEvidenceBatch,
    config: Dict[str, Any],
) -> Tuple[VisualAnnotationBatch, List[Dict[str, Any]]]:
    settings = visual_conversion_settings(config)
    messages = build_visual_evidence_conversion_messages(bundle, evidence_batch)
    alias_segments = document_alias_segments(
        config,
        "\n".join(
            [
                visual_context_text(bundle.placeholder),
                *(visual_unit_text(unit) for unit in evidence_batch.evidence_units),
            ]
        ),
    )
    if alias_segments and messages and isinstance(messages[-1].get("content"), str):
        messages[-1]["content"] += (
            "\n\nDOKUMENTWEIT DEFINIERTE ALIAS-BEZIEHUNGEN "
            "(nur zur quellengestützten Normalisierung):\n"
            + json.dumps(
                [model_dump_jsonable(segment) for segment in alias_segments],
                ensure_ascii=False,
                indent=2,
            )
        )

    def invoke(call_settings: Dict[str, Any]) -> VisualAnnotationBatch:
        return call_llm_structured(
            messages=messages,
            response_model=VisualAnnotationBatch,
            schema_name="VisualAnnotationBatch",
            require_complete_batch=True,
            **call_settings,
        )

    try:
        return invoke(settings), []
    except IncompleteBatchError as first_error:
        retry_settings = _visual_retry_settings(config, settings)
        try:
            return (
                invoke(retry_settings),
                [{
                    "kind": "visual_batch_recovery",
                    "stage": "conversion",
                    "status": "complete_after_retry",
                    "initial_partial_items": len(
                        first_error.partial_result.annotations
                        if isinstance(first_error.partial_result, VisualAnnotationBatch)
                        else []
                    ),
                }],
            )
        except IncompleteBatchError as retry_error:
            recovered: List[VisualAnnotationDraft] = []
            for error in (first_error, retry_error):
                if isinstance(error.partial_result, VisualAnnotationBatch):
                    recovered.extend(error.partial_result.annotations)
            if recovered:
                unique: List[VisualAnnotationDraft] = []
                seen: Dict[Tuple[Any, ...], VisualAnnotationDraft] = {}
                for draft in recovered:
                    signature = visual_draft_signature(draft)
                    if signature not in seen:
                        seen[signature] = draft
                        unique.append(draft)
                    else:
                        seen[signature].evidence_unit_ids = list(
                            dict.fromkeys([*seen[signature].evidence_unit_ids, *draft.evidence_unit_ids])
                        )
                return (
                    VisualAnnotationBatch(annotations=unique),
                    [{
                        "kind": "visual_batch_recovery",
                        "stage": "conversion",
                        "status": "partial",
                        "recovered_items": len(unique),
                    }],
                )
            raise retry_error


def _direct_visual_annotation_batch(
    bundle: VisualContextBundle,
    config: Dict[str, Any],
    max_annotations: int,
) -> Tuple[VisualAnnotationBatch, List[Dict[str, Any]]]:
    settings = vision_settings(config)
    messages = build_visual_messages(bundle, max_annotations=max_annotations)

    def invoke(call_settings: Dict[str, Any]) -> str:
        return call_llm_vision_raw(
            api_url=call_settings["api_url"],
            model_name=call_settings["model_name"],
            messages=messages,
            temperature=call_settings["temperature"],
            max_tokens=call_settings["max_tokens"],
            timeout_seconds=call_settings["timeout_seconds"],
            enable_thinking=call_settings.get("enable_thinking"),
            reject_truncation=True,
        )

    raw = ""
    diagnostics: List[Dict[str, Any]] = []
    try:
        raw = invoke(settings)
        return (
            parse_llm_json(
                raw,
                VisualAnnotationBatch,
                settings["allow_json_extraction"],
                require_top_level_wrapper=True,
            ),
            diagnostics,
        )
    except (TruncatedLLMResponseError, ValueError) as first_error:
        if isinstance(first_error, TruncatedLLMResponseError):
            raw = first_error.raw_text
        elif raw:
            logging.error("Rejected malformed direct visual batch raw_response=%r", raw)
        retry_settings = _visual_retry_settings(config, settings)
        try:
            retry_raw = invoke(retry_settings)
            batch = parse_llm_json(
                retry_raw,
                VisualAnnotationBatch,
                retry_settings["allow_json_extraction"],
                require_top_level_wrapper=True,
            )
            diagnostics.append({"kind": "visual_batch_recovery", "stage": "direct", "status": "complete_after_retry"})
            return batch, diagnostics
        except (TruncatedLLMResponseError, ValueError):
            # A raw partial batch is never accepted as complete here. The
            # structured evidence path below preserves recoverable units.
            if raw:
                try:
                    converted = call_llm_structured(
                        messages=build_visual_conversion_messages(bundle, raw),
                        response_model=VisualAnnotationBatch,
                        schema_name="VisualAnnotationBatch",
                        require_complete_batch=True,
                        **visual_conversion_settings(config),
                    )
                    diagnostics.append({"kind": "visual_batch_recovery", "stage": "direct_conversion", "status": "complete"})
                    return converted, diagnostics
                except Exception:
                    pass
            return VisualAnnotationBatch(), diagnostics


def call_visual_annotation_batch(
    bundle: VisualContextBundle,
    config: Dict[str, Any],
    max_annotations: int,
    max_evidence_units: int,
) -> VisualBatchResult:
    evidence_batch = VisualEvidenceBatch()
    diagnostics: List[Dict[str, Any]] = []
    try:
        evidence_batch, evidence_diagnostics = call_visual_evidence_batch(
            bundle,
            config,
            max_evidence_units=max_evidence_units,
        )
        diagnostics.extend(evidence_diagnostics)
        vision_cfg = config.get("vision", {})
        max_evidence_pages = max(1, int(vision_cfg.get("max_evidence_pages_per_visual", 3)))
        evidence_page = 1
        while (
            sum(1 for unit in evidence_batch.evidence_units if not unit.derived_from_unit_id)
            >= evidence_page * max_evidence_units
            and evidence_page < max_evidence_pages
        ):
            continuation, continuation_diagnostics = call_visual_evidence_batch(
                bundle,
                config,
                max_evidence_units=max_evidence_units,
                existing_evidence=evidence_batch,
            )
            diagnostics.extend(continuation_diagnostics)
            existing_signatures = {
                (
                    re.sub(r"\s+", " ", visual_unit_text(unit).casefold()).strip(),
                    unit.evidence_type,
                )
                for unit in evidence_batch.evidence_units
            }
            new_units = [
                unit for unit in continuation.evidence_units
                if (
                    re.sub(r"\s+", " ", visual_unit_text(unit).casefold()).strip(),
                    unit.evidence_type,
                ) not in existing_signatures
            ]
            if not new_units:
                break
            evidence_batch.evidence_units.extend(new_units)
            evidence_page += 1
            diagnostics.append(
                {
                    "kind": "visual_evidence_pagination",
                    "page": evidence_page,
                    "new_units": len(new_units),
                }
            )
            if sum(1 for unit in continuation.evidence_units if not unit.derived_from_unit_id) < max_evidence_units:
                break
    except Exception as evidence_error:
        logging.warning("Structured visual evidence extraction failed: %s", evidence_error)
        diagnostics.append(
            {
                "kind": "visual_evidence_extraction",
                "status": "failed",
                "error": str(evidence_error),
            }
        )

    if evidence_batch.evidence_units:
        before_composition = len(evidence_batch.evidence_units)
        compose_flowchart_continuations(
            evidence_batch,
            max_composed_paths=int(
                config.get("vision", {}).get("max_flowchart_paths", 64)
            ),
        )
        composed_count = len(evidence_batch.evidence_units) - before_composition
        if composed_count:
            diagnostics.append(
                {
                    "kind": "flowchart_ancestry_composition",
                    "status": "complete",
                    "composed_paths": composed_count,
                }
            )

    drafts: List[VisualAnnotationDraft] = []
    reported_context_ids: set[str] = set()
    if evidence_batch.evidence_units:
        conversion_batch_size = max(
            1,
            int(config.get("vision", {}).get("evidence_conversion_batch_size", 6)),
        )
        for conversion_batch in initial_visual_conversion_batches(
            evidence_batch, conversion_batch_size
        ):
            conversion_ids = [
                unit.evidence_unit_id for unit in conversion_batch.evidence_units
            ]
            try:
                initial_batch, conversion_diagnostics = convert_visual_evidence_batch(
                    bundle,
                    conversion_batch,
                    config,
                )
                diagnostics.extend(conversion_diagnostics)
                reported_context_ids.update(
                    initial_batch.coverage.context_only_segment_ids
                )
                for draft in initial_batch.annotations:
                    normalize_visual_draft_unit_ids(draft, evidence_batch)
                    if referenced_table_row_count(draft, evidence_batch) > 1:
                        diagnostics.append({
                            "kind": "visual_table_row_isolation",
                            "status": "rejected_for_row_retry",
                            "evidence_unit_ids": list(draft.evidence_unit_ids),
                            "reason": "one draft referenced multiple semantic table rows",
                        })
                        continue
                    table_event = apply_table_row_semantics(draft, evidence_batch)
                    if table_event:
                        diagnostics.append(table_event)
                    drafts.append(draft)
            except Exception as conversion_error:
                logging.warning("Visual evidence conversion failed: %s", conversion_error)
                diagnostics.append(
                    {
                        "kind": "visual_evidence_conversion",
                        "status": "failed",
                        "evidence_unit_ids": conversion_ids,
                        "error": str(conversion_error),
                    }
                )

        covered = {unit_id for draft in drafts for unit_id in draft.evidence_unit_ids}
        retry_units = [
            unit for unit in evidence_batch.evidence_units
            if unit.evidence_unit_id not in covered
            and unit.coverage_role in {"rule", "uncertain"}
            and unit.evidence_type != "flowchart_incomplete_path"
        ]
        vision_cfg = config.get("vision", {})
        if retry_units and vision_cfg.get("retry_uncovered_evidence_units", True):
            batch_size = max(1, int(vision_cfg.get("evidence_conversion_batch_size", 6)))
            context_by_id = {unit.evidence_unit_id: unit for unit in evidence_batch.evidence_units}
            for rule_chunk in visual_conversion_groups(retry_units, batch_size):
                included_ids = {
                    related_id
                    for unit in rule_chunk
                    for related_id in unit.related_unit_ids
                }
                chunk_units = [
                    *rule_chunk,
                    *(
                        context_by_id[unit_id]
                        for unit_id in included_ids
                        if unit_id in context_by_id and context_by_id[unit_id] not in rule_chunk
                    ),
                ]
                try:
                    retry_batch, retry_diagnostics = convert_visual_evidence_batch(
                        bundle,
                        VisualEvidenceBatch(evidence_units=chunk_units),
                        config,
                    )
                    diagnostics.extend(retry_diagnostics)
                    reported_context_ids.update(
                        retry_batch.coverage.context_only_segment_ids
                    )
                    for draft in retry_batch.annotations:
                        normalize_visual_draft_unit_ids(draft, evidence_batch)
                        if referenced_table_row_count(draft, evidence_batch) > 1:
                            diagnostics.append({
                                "kind": "visual_table_row_isolation",
                                "status": "retry_still_merged",
                                "evidence_unit_ids": list(draft.evidence_unit_ids),
                            })
                            continue
                        table_event = apply_table_row_semantics(draft, evidence_batch)
                        if table_event:
                            diagnostics.append(table_event)
                        drafts.append(draft)
                except Exception as retry_error:
                    logging.warning("Uncovered visual evidence retry failed: %s", retry_error)
                    diagnostics.append(
                        {
                            "kind": "visual_evidence_conversion",
                            "status": "retry_failed",
                            "evidence_unit_ids": [unit.evidence_unit_id for unit in rule_chunk],
                            "error": str(retry_error),
                        }
                    )

    if (
        not drafts
        and not config.get("vision", {}).get("require_structured_visual_evidence", True)
    ):
        try:
            direct_batch, direct_diagnostics = _direct_visual_annotation_batch(
                bundle,
                config,
                max_annotations,
            )
            diagnostics.extend(direct_diagnostics)
            reported_context_ids.update(
                direct_batch.coverage.context_only_segment_ids
            )
            for draft in direct_batch.annotations:
                normalize_visual_draft_unit_ids(draft, evidence_batch)
                if referenced_table_row_count(draft, evidence_batch) > 1:
                    continue
                table_event = apply_table_row_semantics(draft, evidence_batch)
                if table_event:
                    diagnostics.append(table_event)
                drafts.append(draft)
        except Exception as raw_error:
            logging.warning("Direct visual annotation extraction failed: %s", raw_error)
            diagnostics.append(
                {
                    "kind": "direct_visual_extraction",
                    "status": "failed",
                    "error": str(raw_error),
                }
            )

    drafts, normalization_events = normalize_annotation_drafts(
        drafts,
        visual_context_text(bundle.placeholder),
    )
    diagnostics.extend(normalization_events)

    unique_drafts: List[VisualAnnotationDraft] = []
    seen: Dict[Tuple[Any, ...], VisualAnnotationDraft] = {}
    for draft in drafts:
        signature = visual_draft_signature(draft)
        if signature not in seen:
            seen[signature] = draft
            unique_drafts.append(draft)
        else:
            seen[signature].evidence_unit_ids = list(
                dict.fromkeys([*seen[signature].evidence_unit_ids, *draft.evidence_unit_ids])
            )

    if not unique_drafts and config.get("vision", {}).get("preserve_unresolved_evidence", True):
        unique_drafts = fallback_visual_annotations_from_evidence(
            evidence_batch,
            max_annotations=max_annotations,
        ).annotations

    semantic_coverage = reconcile_visual_semantic_coverage(
        SemanticCoverage(
            context_only_segment_ids=sorted(reported_context_ids)
        ),
        unique_drafts,
        evidence_batch,
    )
    diagnostics.append(
        {
            "kind": "semantic_coverage",
            **model_dump_jsonable(semantic_coverage),
        }
    )

    return VisualBatchResult(
        annotations=VisualAnnotationBatch(
            annotations=unique_drafts,
            coverage=semantic_coverage,
        ),
        evidence=evidence_batch,
        diagnostics=diagnostics,
    )


def annotation_draft_from_visual(draft: VisualAnnotationDraft) -> AnnotationDraft:
    return AnnotationDraft(
        summary=draft.summary,
        context=draft.context,
        recommendation=draft.recommendation,
        actions=draft.actions,
        timing=draft.timing,
        logic=draft.logic,
    )


def _value_covers_flow_node(value: str, node_text: str) -> bool:
    if _flow_anchors_match(value, node_text):
        return True
    value_tokens = set(_normalized_flow_anchor(value).split())
    node_tokens = set(_normalized_flow_anchor(node_text).split())
    if not value_tokens or not node_tokens:
        return False
    overlap = value_tokens & node_tokens
    return len(overlap) >= 3 and len(overlap) / min(len(value_tokens), len(node_tokens)) >= 0.75


def flowchart_predicates_for_draft(
    draft: VisualAnnotationDraft,
    evidence_batch: VisualEvidenceBatch,
) -> List[FlowPathPredicate]:
    units_by_id = {unit.evidence_unit_id: unit for unit in evidence_batch.evidence_units}
    predicates: List[FlowPathPredicate] = []
    for unit_id in draft.evidence_unit_ids:
        unit = units_by_id.get(unit_id)
        if unit is None or unit.evidence_type != "flowchart_path":
            continue
        predicates.extend(unit.path_predicates)
    return _dedupe_path_predicates(predicates)


def enforce_flowchart_path_ancestry(
    draft: VisualAnnotationDraft,
    evidence_batch: VisualEvidenceBatch,
) -> VisualAnnotationDraft:
    """Make graph-derived ancestry authoritative over model-selected logic."""
    predicates = flowchart_predicates_for_draft(draft, evidence_batch)
    if not predicates:
        return draft

    retained_if = normalize_logic_expression(
        draft.logic.if_, empty_operator="all_of"
    )
    missing_expressions: List[LogicExpression] = []
    for predicate in predicates:
        edge_label = clean_text(predicate.edge_label)
        require_not = bool(
            edge_label and NEGATIVE_FLOW_LABEL_RE.fullmatch(edge_label)
        )
        required_edge_label = (
            edge_label
            if edge_label
            and not require_not
            and not POSITIVE_FLOW_LABEL_RE.fullmatch(edge_label)
            else ""
        )
        if _logic_covers_flow_node(
            retained_if,
            predicate.node_text,
            require_not=require_not,
            required_edge_label=required_edge_label,
        ):
            continue
        if require_not:
            retained_if = _remove_flow_node_from_logic(
                retained_if, predicate.node_text
            )
        missing_expressions.append(_flow_predicate_expression(predicate))

    draft.logic.if_ = combine_logic_expressions(
        "all_of",
        [
            *([] if logic_expression_is_empty(retained_if) else [retained_if]),
            *missing_expressions,
        ],
    )
    draft.logic.unless = normalize_logic_expression(
        draft.logic.unless, empty_operator="any_of"
    )
    return draft


def validate_flowchart_path_ancestry(
    draft: VisualAnnotationDraft,
    evidence_batch: VisualEvidenceBatch,
) -> List[SemanticIssue]:
    missing: List[str] = []
    for predicate in flowchart_predicates_for_draft(draft, evidence_batch):
        edge_label = clean_text(predicate.edge_label)
        require_not = bool(
            edge_label and NEGATIVE_FLOW_LABEL_RE.fullmatch(edge_label)
        )
        required_edge_label = (
            edge_label
            if edge_label
            and not require_not
            and not POSITIVE_FLOW_LABEL_RE.fullmatch(edge_label)
            else ""
        )
        if not _logic_covers_flow_node(
            draft.logic.if_,
            predicate.node_text,
            require_not=require_not,
            required_edge_label=required_edge_label,
        ):
            missing.append(_path_predicate_text(predicate))
    if not missing:
        return []
    return [
        SemanticIssue(
            "flowchart_ancestry_missing",
            "Ein vollständiger Flowchart-Endpunkt verlor mindestens eine Python-abgeleitete Vorbedingung",
            3,
            0,
        )
    ]


def visual_segments_for_draft(
    draft: VisualAnnotationDraft,
    bundle: VisualContextBundle,
    evidence_batch: VisualEvidenceBatch,
) -> List[EvidenceSegment]:
    units_by_id = {unit.evidence_unit_id: unit for unit in evidence_batch.evidence_units}
    selected_units = [
        units_by_id[unit_id]
        for unit_id in draft.evidence_unit_ids
        if unit_id in units_by_id
    ]
    segments: List[EvidenceSegment] = []
    for unit in selected_units:
        relationship = (
            "flowchart_path"
            if unit.evidence_type == "flowchart_path"
            else "algorithm_branch"
            if unit.evidence_type == "algorithm_branch"
            else "same_table_row"
            if unit.evidence_type in {"table_row", "row_column_relationship"}
            else "visual_unit"
        )
        group_id = f"visual-unit:{unit.evidence_unit_id}"
        if unit.evidence_text:
            segments.append(
                EvidenceSegment(
                    segment_id=f"{unit.evidence_unit_id}:direct",
                    text=unit.evidence_text,
                    role="direct",
                    relationship=relationship,
                    group_id=group_id,
                    source_modality="image",
                    kind=unit.evidence_type,
                    page=bundle.placeholder.page,
                    bbox=bundle.placeholder.bbox,
                    table_id=unit.structure_id or None,
                    row_index=unit.row_index,
                    row_header=unit.row_header or None,
                    column_headers=list(unit.column_headers),
                )
            )
        structural_values = [
            *(('row_path', value) for value in unit.row_path),
            ("row_header", unit.row_header),
            *(('column_header', value) for value in unit.column_headers),
            *(
                (
                    "table_cell",
                    " ".join(
                        value
                        for value in (
                            cell.column_header,
                            cell.value,
                            cell.unit,
                            *cell.footnote_markers,
                        )
                        if clean_text(value)
                    ),
                )
                for cell in unit.row_cells
            ),
            ("caption", unit.caption_or_label),
            *(('path_node', value) for value in unit.path_nodes),
            *(('unit', value) for value in unit.units),
            *(('footnote', value) for value in unit.footnotes),
        ]
        for component_index, (kind, value) in enumerate(structural_values, start=1):
            if not clean_text(value):
                continue
            segments.append(
                EvidenceSegment(
                    segment_id=f"{unit.evidence_unit_id}:{kind}:{component_index}",
                    text=clean_text(value),
                    role=(
                        "shared_rule"
                        if kind in {"path_node", "unit", "row_path", "row_header", "table_cell"}
                        else "inherited"
                    ),
                    relationship=(
                        "flowchart_path"
                        if kind == "path_node"
                        else "same_table_row"
                        if kind in {"row_path", "row_header", "table_cell"}
                        else "visual_header"
                    ),
                    group_id=group_id,
                    source_modality="image",
                    kind=kind,
                    page=bundle.placeholder.page,
                    bbox=bundle.placeholder.bbox,
                    table_id=unit.structure_id or None,
                    row_index=unit.row_index,
                    row_header=unit.row_header or None,
                    column_headers=list(unit.column_headers),
                )
            )

    if not segments and clean_text(draft.evidence_text):
        segments.append(
            EvidenceSegment(
                segment_id="visual:direct",
                text=clean_text(draft.evidence_text),
                role="direct",
                relationship="visual_unit",
                group_id=bundle.placeholder.placeholder_id or "visual:unknown",
                source_modality="image",
                kind=bundle.placeholder.visual_type,
                page=bundle.placeholder.page,
                bbox=bundle.placeholder.bbox,
            )
        )

    for raw_segment in bundle.placeholder.related_text_segments:
        try:
            segment = model_validate(EvidenceSegment, raw_segment)
        except (ValueError, TypeError):
            continue
        if segment.role != "retrieval_context":
            segments.append(segment)
    if bundle.placeholder.caption_or_label:
        segments.append(
            EvidenceSegment(
                segment_id=f"{bundle.placeholder.placeholder_id}:caption",
                text=bundle.placeholder.caption_or_label,
                role="inherited",
                relationship="visual_header",
                group_id=bundle.placeholder.placeholder_id or "visual:unknown",
                source_modality="image+text_context",
                kind="caption",
                page=bundle.placeholder.page,
            )
        )
    return segments


def review_visual_draft(
    draft: VisualAnnotationDraft,
    bundle: VisualContextBundle,
    config: Dict[str, Any],
    evidence_batch: VisualEvidenceBatch,
) -> Tuple[VisualAnnotationDraft, List[SemanticIssue]]:
    normalize_visual_draft_unit_ids(draft, evidence_batch)
    apply_table_row_semantics(draft, evidence_batch)
    source_span = draft.evidence_text
    enforce_flowchart_path_ancestry(draft, evidence_batch)
    normalized_primary, _ = normalize_annotation_drafts([draft], source_span)
    draft = normalized_primary[0] if normalized_primary else draft
    evidence_segments = visual_segments_for_draft(draft, bundle, evidence_batch)
    evidence_segments.extend(
        document_alias_segments(
            config,
            "\n".join([source_span, *(segment.text for segment in evidence_segments)]),
        )
    )
    allowed_context = "\n".join(
        segment.text for segment in evidence_segments if segment.role != "direct"
    )
    evidence_segment_dicts = [model_dump_jsonable(segment) for segment in evidence_segments]
    modality = (draft.source_modality or "").strip().lower()
    if modality not in {"image", "image+text_context", "text_context"}:
        draft.source_modality = "image"
    primary_annotation = annotation_draft_from_visual(draft)
    issues = validate_annotation_draft(
        primary_annotation,
        source_span,
        allowed_context,
        annotation_index=0,
        evidence_segments=evidence_segment_dicts,
    )
    issues.extend(validate_flowchart_path_ancestry(draft, evidence_batch))

    known_unit_ids = {unit.evidence_unit_id for unit in evidence_batch.evidence_units}
    units_by_id = {unit.evidence_unit_id: unit for unit in evidence_batch.evidence_units}
    referenced_units = [
        units_by_id[unit_id] for unit_id in draft.evidence_unit_ids if unit_id in units_by_id
    ]
    if known_unit_ids and not draft.evidence_unit_ids:
        issues.append(
            SemanticIssue(
                "visual_annotation_without_evidence_unit",
                "Annotation referenziert keine strukturierte visuelle Evidenzeinheit",
                3,
                0,
            )
        )
    if referenced_units and all(
        unit.coverage_role in {"context_only", "administrative"}
        for unit in referenced_units
    ):
        issues.append(
            SemanticIssue(
                "visual_context_only_units_as_annotation",
                "Nur Header/Caption/administrative Einheiten tragen keine eigenständige Annotation",
                3,
                0,
            )
        )

    if (draft.source_modality or "").strip().lower() == "text_context":
        issues.append(
            SemanticIssue(
                "visual_text_context_only",
                "Visuelle Pipeline darf keine reine text_context-Annotation erzeugen",
                3,
                0,
            )
        )
    if (
        primary_annotation.recommendation.type == "other"
        and not any(
            getattr(primary_annotation.actions, field_name)
            for field_name in (
                "drugs", "doses", "routes", "durations", "frequencies",
                "procedures", "monitoring", "instruments",
                "preparation_steps", "other_actions",
            )
        )
    ):
        issues.append(
            SemanticIssue(
                "unresolved_visual_semantics",
                "Visuelle Evidenz wurde erhalten, aber noch keiner sicheren Aussage zugeordnet",
                2,
                0,
            )
        )

    selected_draft = draft
    if issues and config.get("vision", {}).get("repair_semantic_issues", True):
        try:
            repaired_visual = call_llm_structured(
                messages=build_visual_repair_messages(
                    bundle,
                    draft,
                    [issue.prompt_text() for issue in issues],
                ),
                response_model=VisualAnnotationDraft,
                schema_name="VisualAnnotationDraftRepair",
                **llm_settings(config),
            )
            # The repair may change semantic fields, never the direct visual quote.
            repaired_visual.evidence_text = draft.evidence_text
            repaired_visual.evidence_unit_ids = list(draft.evidence_unit_ids)
            if (
                (repaired_visual.source_modality or "").strip().lower() == "text_context"
                and (draft.source_modality or "").strip().lower()
                in {"image", "image+text_context"}
            ):
                repaired_visual.source_modality = draft.source_modality
            enforce_flowchart_path_ancestry(repaired_visual, evidence_batch)
            normalized_repair, _ = normalize_annotation_drafts(
                [repaired_visual], repaired_visual.evidence_text or source_span
            )
            repaired_visual = normalized_repair[0] if normalized_repair else repaired_visual
            repaired_annotation = annotation_draft_from_visual(repaired_visual)
            repaired_issues = validate_annotation_draft(
                repaired_annotation,
                repaired_visual.evidence_text or source_span,
                allowed_context,
                annotation_index=0,
                evidence_segments=evidence_segment_dicts,
            )
            repaired_issues.extend(
                validate_flowchart_path_ancestry(repaired_visual, evidence_batch)
            )
            selected, selected_issues = select_better_batch(
                [primary_annotation],
                [repaired_annotation],
                source_span,
                allowed_context,
                evidence_segments=evidence_segment_dicts,
            )
            # select_better_batch() normalizes/clones candidate models, so the
            # selected repair cannot be recognized by Python object identity.
            # Compare the normalized model values instead.
            if selected and selected[0] == repaired_annotation:
                selected_draft = repaired_visual
                issues = selected_issues
            elif (
                (draft.source_modality or "").strip().lower() == "text_context"
                and (repaired_visual.source_modality or "").strip().lower()
                in {"image", "image+text_context"}
                and not any(issue.severity >= 3 for issue in repaired_issues)
            ):
                # Modality is outside AnnotationDraft, so the generic semantic
                # comparator cannot see this otherwise safe correction.
                selected_draft = repaired_visual
                issues = repaired_issues
        except Exception as repair_error:
            logging.warning("Visual semantic repair failed; preserving primary evidence: %s", repair_error)

    normalized_selected, _ = normalize_annotation_drafts(
        [selected_draft], selected_draft.evidence_text or source_span
    )
    selected_draft = normalized_selected[0] if normalized_selected else selected_draft
    enforce_flowchart_path_ancestry(selected_draft, evidence_batch)
    apply_table_row_semantics(selected_draft, evidence_batch)
    normalized_selected, _ = normalize_annotation_drafts(
        [selected_draft], selected_draft.evidence_text or source_span
    )
    selected_draft = normalized_selected[0] if normalized_selected else selected_draft
    selected_annotation = annotation_draft_from_visual(selected_draft)
    # Revalidate the selected visual object so modality/fallback issues are not
    # accidentally cleared by a semantically unrelated repair.
    issues = validate_annotation_draft(
        selected_annotation,
        selected_draft.evidence_text,
        allowed_context,
        annotation_index=0,
        evidence_segments=evidence_segment_dicts,
    )
    issues.extend(validate_flowchart_path_ancestry(selected_draft, evidence_batch))
    if known_unit_ids and not selected_draft.evidence_unit_ids:
        issues.append(
            SemanticIssue(
                "visual_annotation_without_evidence_unit",
                "Annotation referenziert keine strukturierte visuelle Evidenzeinheit",
                3,
                0,
            )
        )
    selected_referenced_units = [
        units_by_id[unit_id]
        for unit_id in selected_draft.evidence_unit_ids
        if unit_id in units_by_id
    ]
    if selected_referenced_units and all(
        unit.coverage_role in {"context_only", "administrative"}
        for unit in selected_referenced_units
    ):
        issues.append(
            SemanticIssue(
                "visual_context_only_units_as_annotation",
                "Nur Header/Caption/administrative Einheiten tragen keine eigenständige Annotation",
                3,
                0,
            )
        )
    if any(
        unit.evidence_type == "flowchart_incomplete_path"
        for unit in selected_referenced_units
    ):
        issues.append(
            SemanticIssue(
                "visual_incomplete_flowchart_path",
                "Ein Flussdiagrammpfad ohne klinischen Endpunkt bleibt unresolved",
                3,
                0,
            )
        )
    if (selected_draft.source_modality or "").strip().lower() == "text_context":
        issues.append(
            SemanticIssue(
                "visual_text_context_only",
                "Visuelle Pipeline darf keine reine text_context-Annotation erzeugen",
                3,
                0,
            )
        )
    if selected_annotation.recommendation.type == "other" and not any(
        getattr(selected_annotation.actions, field_name)
        for field_name in (
            "drugs", "doses", "routes", "durations", "frequencies", "procedures",
            "monitoring", "instruments", "preparation_steps", "other_actions",
        )
    ):
        issues.append(
            SemanticIssue(
                "unresolved_visual_semantics",
                "Visuelle Evidenz wurde erhalten, aber noch keiner sicheren Aussage zugeordnet",
                2,
                0,
            )
        )

    apply_certainty_policy(
        selected_annotation,
        issues,
        selected_draft.evidence_text,
        allowed_context,
        annotation_index=0,
        evidence_segments=evidence_segment_dicts,
    )
    selected_draft.recommendation = selected_annotation.recommendation
    return selected_draft, issues


def visual_annotation_from_draft(
    draft: VisualAnnotationDraft,
    bundle: VisualContextBundle,
    rec_number: int,
    evidence_batch: VisualEvidenceBatch,
    config: Dict[str, Any],
    issues: Optional[Sequence[SemanticIssue]] = None,
    diagnostics: Optional[Sequence[Dict[str, Any]]] = None,
) -> FinalAnnotation:
    placeholder = bundle.placeholder
    source_modality = draft.source_modality or placeholder.visual_type
    context_text = visual_context_text(placeholder)

    rel_image_path = f"data/conversion_output/images/{bundle.visual_path.name}"
    rel_snapshot_path = f"data/conversion_output/pdf_pages/{bundle.page_snapshot_path.name}" if bundle.page_snapshot_path else None

    evidence_list = [
        {
            "kind": source_modality,
            "page": placeholder.page,
            "bbox": placeholder.bbox,
            "image_path": rel_image_path,
            "page_snapshot_path": rel_snapshot_path,
            "caption_or_label": placeholder.caption_or_label,
            "placeholder_text": placeholder.placeholder_text,
            "local_text_before": placeholder.local_text_before,
            "local_text_after": placeholder.local_text_after,
            "same_section_text": placeholder.same_section_text,
            "same_section_text_role": "retrieval_context_only",
            "placeholder_id": placeholder.placeholder_id,
        }
    ]
    referenced_units = [
        unit
        for unit in evidence_batch.evidence_units
        if unit.evidence_unit_id in draft.evidence_unit_ids
    ]
    evidence_list.append(
        {
            "kind": "visual_evidence_units",
            "evidence_unit_ids": list(draft.evidence_unit_ids),
            "units": [model_dump_jsonable(unit) for unit in referenced_units],
        }
    )
    evidence_list.append(
        {
            "kind": "annotation_focus",
            "segment_id": "visual:focus",
            "canonical_text": draft.evidence_text,
            "canonical_offsets": None,
        }
    )
    segments = visual_segments_for_draft(draft, bundle, evidence_batch)
    segments.extend(
        document_alias_segments(
            config,
            "\n".join([draft.evidence_text, *(segment.text for segment in segments)]),
        )
    )
    evidence_list.append(
        {
            "kind": "evidence_bundle",
            "segments": [model_dump_jsonable(segment) for segment in segments],
        }
    )
    evidence_list.append(
        field_support_evidence(annotation_draft_from_visual(draft), segments)
    )
    evidence_list.extend(diagnostics or [])
    issue_evidence = semantic_issue_evidence(issues or [], 0)
    if issue_evidence:
        evidence_list.append(issue_evidence)

    return FinalAnnotation(
        id=f"rec_{rec_number:03d}",
        source=SourceRecord(
            document_id=placeholder.document_id,
            document_type=placeholder.document_type,
            section=placeholder.section,
            text_span=draft.evidence_text or placeholder.caption_or_label or placeholder.placeholder_text or str(bundle.visual_path.name),
            offsets=None,
            modality=source_modality,
            page=placeholder.page,
            bbox=placeholder.bbox,
            visual_type=placeholder.visual_type,
            image_path=rel_image_path,
            page_snapshot_path=rel_snapshot_path,
            caption_or_label=placeholder.caption_or_label or None,
            context_text=context_text,
        ),
        evidence=evidence_list,
        context=draft.context,
        recommendation=draft.recommendation,
        actions=draft.actions,
        timing=draft.timing,
        logic=draft.logic,
        display=AnnotationDisplay(summary=clean_text(draft.summary)),
    )


def visual_draft_signature(draft: VisualAnnotationDraft) -> Tuple[Any, ...]:
    action_values: List[str] = []
    for field_name in (
        "drugs", "doses", "routes", "durations", "frequencies", "procedures",
        "monitoring", "instruments", "preparation_steps", "other_actions",
    ):
        action_values.extend(getattr(draft.actions, field_name))
    return (
        re.sub(r"\s+", " ", draft.evidence_text.casefold()).strip(),
        draft.recommendation.type,
        draft.recommendation.strength,
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in action_values)),
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in draft.context.subjects)),
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in draft.context.procedure)),
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in draft.context.patient_population)),
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in draft.context.conditions)),
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in draft.context.diagnostic_criteria)),
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in draft.context.thresholds)),
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in draft.context.exclusions)),
        tuple(sorted(re.sub(r"\s+", " ", value.casefold()).strip() for value in draft.timing)),
        logic_expression_key(draft.logic.if_),
        logic_expression_key(draft.logic.unless),
    )


def annotate_visuals(
    config: Dict[str, Any],
    docling_json: Dict[str, Any],
    input_path: str,
    document_type: str,
    start_rec_number: int,
) -> Tuple[List[FinalAnnotation], List[Dict[str, Any]], List[VisualEvidenceCoverage]]:
    vision_cfg = config.get("vision", {})
    images_root = Path(vision_cfg.get("images_root", "output_tables_images/images"))
    page_snapshots_root = Path(vision_cfg.get("page_snapshots_root", "pdf_pages"))
    use_page_snapshots = bool(vision_cfg.get("use_page_snapshots", True))
    max_annotations = int(vision_cfg.get("max_annotations_per_visual", 12))
    max_evidence_units = max(1, int(
        vision_cfg.get("max_evidence_units_per_visual", max(24, max_annotations))
    ))
    max_placeholders = vision_cfg.get("max_placeholders")
    max_placeholders = int(max_placeholders) if max_placeholders else None

    placeholders = discover_visual_placeholders(
        docling_json,
        document_type=document_type,
        input_path=input_path,
        parser_cfg=config.get("parser", {}),
    )
    if max_placeholders:
        placeholders = placeholders[:max_placeholders]

    logging.info("Visual placeholders found: %d", len(placeholders))
    visual_annotations: List[FinalAnnotation] = []
    rejected: List[Dict[str, Any]] = []
    coverage: List[VisualEvidenceCoverage] = []
    rec_number = start_rec_number

    for placeholder in placeholders:
        visual_path = resolve_visual_path(placeholder, images_root, input_path=input_path)

        if not visual_path:
            logging.warning("Missing layout image cutout for placeholder asset path: %s", placeholder.placeholder_path)
            rejected.append({"reason": "visual_asset_missing", "placeholder": placeholder.__dict__})
            continue

        page_snapshot_path = resolve_page_snapshot(placeholder, page_snapshots_root) if use_page_snapshots else None

        bundle = VisualContextBundle(
            placeholder=placeholder,
            visual_path=visual_path,
            page_snapshot_path=page_snapshot_path,
        )

        batch_result = call_visual_annotation_batch(
            bundle,
            config,
            max_annotations=max_annotations,
            max_evidence_units=max_evidence_units,
        )
        batch = batch_result.annotations
        evidence_batch = batch_result.evidence
        for diagnostic in batch_result.diagnostics:
            if diagnostic.get("status") in {"partial", "failed", "retry_failed"}:
                rejected.append(
                    {
                        "reason": "visual_stage_incomplete",
                        "image_path": str(visual_path),
                        "placeholder_id": placeholder.placeholder_id,
                        "diagnostic": diagnostic,
                    }
                )
        unit_to_annotations: Dict[str, List[str]] = {
            unit.evidence_unit_id: [] for unit in evidence_batch.evidence_units
        }

        if not batch.annotations:
            rejected.append(
                {
                    "reason": "vision_returned_zero_annotations",
                    "image_path": str(visual_path),
                    "placeholder": placeholder.__dict__,
                }
            )

        for draft in batch.annotations:
            if not clean_text(draft.evidence_text):
                rejected.append(
                    {
                        "reason": "visual_annotation_missing_direct_evidence",
                        "image_path": str(visual_path),
                        "draft": model_dump_jsonable(draft),
                    }
                )
                continue

            reviewed_draft, issues = review_visual_draft(
                draft,
                bundle,
                config,
                evidence_batch,
            )
            if (reviewed_draft.source_modality or "").strip().lower() == "text_context":
                rejected.append(
                    {
                        "reason": "visual_text_context_only_annotation_suppressed",
                        "image_path": str(visual_path),
                        "draft": model_dump_jsonable(reviewed_draft),
                    }
                )
                continue
            if any(issue.code == "visual_context_only_units_as_annotation" for issue in issues):
                rejected.append(
                    {
                        "reason": "visual_context_only_annotation_suppressed",
                        "image_path": str(visual_path),
                        "draft": model_dump_jsonable(reviewed_draft),
                    }
                )
                continue
            if any(issue.code == "visual_incomplete_flowchart_path" for issue in issues):
                rejected.append(
                    {
                        "reason": "visual_incomplete_flowchart_path_suppressed",
                        "image_path": str(visual_path),
                        "draft": model_dump_jsonable(reviewed_draft),
                    }
                )
                continue

            final = visual_annotation_from_draft(
                reviewed_draft,
                bundle,
                rec_number,
                evidence_batch,
                config,
                issues=issues,
                diagnostics=batch_result.diagnostics,
            )
            visual_annotations.append(final)
            for unit_id in reviewed_draft.evidence_unit_ids:
                if unit_id in unit_to_annotations:
                    unit_to_annotations[unit_id].append(final.id)
            rec_number += 1

        for unit in evidence_batch.evidence_units:
            annotation_ids = list(dict.fromkeys(unit_to_annotations.get(unit.evidence_unit_id, [])))
            if annotation_ids:
                status = "new_annotation"
                reason = "Visuelle Regelevidenz ist einer extrahierten Annotation zugeordnet"
            elif unit.coverage_role == "context_only":
                status = "context_only"
                reason = "Header/Caption/Legende/Fußnote stützt Kontext, ist aber keine eigene Regel"
            elif unit.coverage_role == "administrative":
                status = "excluded"
                reason = "Administrative oder nichtklinische Evidenzeinheit"
            else:
                status = "unresolved"
                reason = "Klinisch mögliche Evidenzeinheit blieb nach kleinerem Konvertierungs-Retry unzugeordnet"
                rejected.append(
                    {
                        "reason": "visual_evidence_unit_unresolved",
                        "image_path": str(visual_path),
                        "evidence_unit": model_dump_jsonable(unit),
                    }
                )
            coverage.append(
                VisualEvidenceCoverage(
                    evidence_unit_id=unit.evidence_unit_id,
                    status=status,  # type: ignore[arg-type]
                    annotation_ids=annotation_ids,
                    reason=reason,
                    page=placeholder.page,
                    placeholder_id=placeholder.placeholder_id,
                    evidence_unit=model_dump_jsonable(unit),
                )
            )

    return visual_annotations, rejected, coverage
