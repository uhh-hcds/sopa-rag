# src/rule_extracter/annotator/pipeline.py
import json
import hashlib
import logging
import re
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

from .config import batch_retry_settings, llm_settings
from .document_parser import build_canonical_section, load_raw_sections
from .llm import IncompleteBatchError, call_llm_structured
from .prompts import build_span_messages
from .schemas import (
    AnnotationDisplay,
    FinalAnnotation,
    LogicExpression,
    MedicalTagGroup,
    SourceLocation,
    SpanCandidateBatch,
    VisualEvidenceCoverage,
    assert_public_schema_contract,
    logic_expression_is_empty,
    logic_expression_key,
    logic_expression_values,
    model_dump_jsonable,
    normalize_logic_expression,
)
from .text_annotation import (
    build_final_annotations,
    evidence_for_offsets,
    expand_to_rule_unit,
    find_span_offsets,
    iter_chunks,
    revalidate_final_annotation,
    should_skip_section,
    valid_value_for_field,
    value_is_grounded,
)
from .visual_annotation import annotate_visuals


@dataclass
class DocumentRunResult:
    annotations: Any
    evidence: Dict[str, Any]
    rejected: Dict[str, Any]
    metrics: Dict[str, int]


DOCUMENT_ALIAS_RE = re.compile(
    r"\b([A-ZÄÖÜ][A-Za-zÄÖÜäöüß-]{4,})\s*\(([A-ZÄÖÜ]{2,10})\)|"
    r"\b([A-ZÄÖÜ]{2,10})\s*(?:=|steht\s+für)\s*"
    r"([A-ZÄÖÜ][A-Za-zÄÖÜäöüß-]{4,})\b"
)


def extract_document_aliases(raw_sections: Sequence[Any]) -> List[Dict[str, Any]]:
    aliases: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    for section in raw_sections:
        for item in section.items:
            for match in DOCUMENT_ALIAS_RE.finditer(item.text):
                long_form = (match.group(1) or match.group(4) or "").strip()
                short_form = (match.group(2) or match.group(3) or "").strip()
                key = (long_form.casefold(), short_form.casefold())
                if not long_form or not short_form or key in seen:
                    continue
                seen.add(key)
                aliases.append({
                    "long_form": long_form,
                    "short_form": short_form,
                    "source_text": match.group(0),
                    "section": section.section,
                    "page": item.page,
                    "item_id": item.item_id,
                })
    return aliases


def normalize_values(values: Iterable[str]) -> str:
    return "|".join(sorted(re.sub(r"\s+", " ", v.lower()).strip() for v in values if v))


def annotation_signature(record: FinalAnnotation) -> Tuple[str, ...]:
    """Exact statement signature; certainty and modality intentionally excluded."""
    return (
        record.source.section.lower().strip(),
        record.recommendation.type,
        record.recommendation.strength,
        normalize_values(record.context.subjects),
        normalize_values(record.actions.drugs),
        normalize_values(record.actions.doses),
        normalize_values(record.actions.routes),
        normalize_values(record.actions.durations),
        normalize_values(record.actions.frequencies),
        normalize_values(record.actions.procedures),
        normalize_values(record.actions.monitoring),
        normalize_values(record.actions.instruments),
        normalize_values(record.actions.preparation_steps),
        normalize_values(record.actions.other_actions),
        normalize_values(record.timing),
        repr(logic_expression_key(record.logic.if_)),
        repr(logic_expression_key(record.logic.unless)),
        normalize_values(record.context.procedure),
        normalize_values(record.context.patient_population),
        normalize_values(record.context.conditions),
        normalize_values(record.context.diagnostic_criteria),
        normalize_values(record.context.thresholds),
        normalize_values(record.context.exclusions),
    )


def annotation_focus_text(record: FinalAnnotation) -> str:
    return next(
        (
            str(item.get("canonical_text") or "")
            for item in record.evidence
            if item.get("kind") == "annotation_focus"
        ),
        "",
    )


def normalized_source_text(record: FinalAnnotation) -> str:
    focus_text = annotation_focus_text(record)
    text = focus_text or record.source.text_span
    return re.sub(r"[^\w%µ<>≥≤]+", " ", text.casefold()).strip()


def source_similarity(first: FinalAnnotation, second: FinalAnnotation) -> float:
    first_text = normalized_source_text(first)
    second_text = normalized_source_text(second)
    if not first_text or not second_text:
        return 0.0
    if first_text == second_text:
        return 1.0
    shorter, longer = sorted((first_text, second_text), key=len)
    if len(shorter) >= 20 and shorter in longer:
        # A visual row or atomic clause is often a strict substring of the
        # fuller text rule. Treat containment as strong source agreement; the
        # statement/action checks still prevent unrelated records from merging.
        return max(0.9, len(shorter) / len(longer))
    first_tokens = set(first_text.split())
    second_tokens = set(second_text.split())
    token_score = (
        len(first_tokens & second_tokens) / len(first_tokens | second_tokens)
        if first_tokens or second_tokens
        else 0.0
    )
    sequence_score = SequenceMatcher(None, first_text, second_text).ratio()
    return max(token_score, sequence_score)


def action_phrases(record: FinalAnnotation) -> Set[str]:
    values: List[str] = []
    for field_name in (
        "drugs", "doses", "routes", "durations", "frequencies", "procedures",
        "monitoring", "instruments", "preparation_steps", "other_actions",
    ):
        values.extend(getattr(record.actions, field_name))
    if not values and record.recommendation.type == "classification":
        values.extend(record.context.subjects)
        values.extend(record.context.diagnostic_criteria)
        values.extend(record.context.thresholds)
        values.extend(record.context.conditions)
    return {
        re.sub(r"[^\w%µ<>≥≤]+", " ", value.casefold()).strip()
        for value in values
        if value.strip()
    }


def phrase_similarity(first: Set[str], second: Set[str]) -> float:
    if not first or not second:
        return 0.0
    exact = len(first & second) / max(len(first), len(second))
    fuzzy_matches = 0
    for first_value in first:
        if any(
            first_value == second_value
            or (
                min(len(first_value), len(second_value)) >= 6
                and (
                    first_value in second_value
                    or second_value in first_value
                    or SequenceMatcher(None, first_value, second_value).ratio() >= 0.88
                )
            )
            for second_value in second
        ):
            fuzzy_matches += 1
    return max(exact, fuzzy_matches / max(len(first), len(second)))


def _normalized_record_values(record: FinalAnnotation, field_name: str) -> Set[str]:
    return {
        re.sub(r"[^\w%µ<>≥≤]+", " ", value.casefold()).strip()
        for value in getattr(record.actions, field_name)
        if value.strip()
    }


def same_core_clinical_action(first: FinalAnnotation, second: FinalAnnotation) -> bool:
    """Require an exact clinical anchor before same-modality containment fusion.

    A shared parent introduction can add route/context to one copy of a child
    rule.  Drugs, procedures, or monitoring targets provide a stable anchor;
    conflicting anchors prevent fusion even when the source text overlaps.
    """
    anchored = False
    for field_name in ("drugs", "procedures", "monitoring"):
        first_values = _normalized_record_values(first, field_name)
        second_values = _normalized_record_values(second, field_name)
        if first_values and second_values:
            if first_values != second_values:
                return False
            anchored = True
    return anchored


def no_conflicting_rule_qualifiers(first: FinalAnnotation, second: FinalAnnotation) -> bool:
    """Do not fuse repeated actions with incompatible explicit qualifiers."""
    for field_name in ("doses", "durations", "frequencies"):
        first_values = _normalized_record_values(first, field_name)
        second_values = _normalized_record_values(second, field_name)
        if first_values and second_values and first_values != second_values:
            return False
    first_timing = {
        re.sub(r"[^\w%µ<>≥≤]+", " ", value.casefold()).strip()
        for value in first.timing if value.strip()
    }
    second_timing = {
        re.sub(r"[^\w%µ<>≥≤]+", " ", value.casefold()).strip()
        for value in second.timing if value.strip()
    }
    return not (first_timing and second_timing and first_timing != second_timing)


def focus_offsets(record: FinalAnnotation) -> Optional[Tuple[int, int]]:
    for item in record.evidence:
        if item.get("kind") != "annotation_focus":
            continue
        offsets = item.get("canonical_offsets")
        if (
            isinstance(offsets, (list, tuple))
            and len(offsets) == 2
            and all(isinstance(value, int) for value in offsets)
        ):
            return int(offsets[0]), int(offsets[1])
    return record.source.offsets


def interval_overlap(first: FinalAnnotation, second: FinalAnnotation) -> float:
    first_offsets = focus_offsets(first)
    second_offsets = focus_offsets(second)
    if first_offsets is None or second_offsets is None:
        return 0.0
    first_start, first_end = first_offsets
    second_start, second_end = second_offsets
    overlap = max(0, min(first_end, second_end) - max(first_start, second_start))
    shortest = min(first_end - first_start, second_end - second_start)
    return overlap / shortest if shortest > 0 else 0.0


def statement_mode(record: FinalAnnotation) -> str:
    if record.recommendation.type == "no_action":
        return "no_action"
    if record.recommendation.type == "contraindication" or record.recommendation.strength == "must_not":
        return "prohibition"
    if record.recommendation.type == "classification" or record.recommendation.strength == "unspecified":
        return "descriptive"
    return "directive"


def types_compatible(first: FinalAnnotation, second: FinalAnnotation) -> bool:
    if first.recommendation.type == second.recommendation.type:
        return True
    if "other" in {first.recommendation.type, second.recommendation.type}:
        return True
    return {
        first.recommendation.type,
        second.recommendation.type,
    } <= {"procedure", "diagnostic", "monitoring"}


def table_row_identities(
    record: FinalAnnotation,
) -> Set[Tuple[str, Optional[int], str]]:
    """Collect structural table-row identities before public evidence compaction."""
    identities: Set[Tuple[str, Optional[int], str]] = set()
    for item in record.evidence:
        if item.get("kind") == "text":
            structure = item.get("structure") or {}
            if not isinstance(structure, dict) or structure.get("kind") not in {
                "table_row", "table_cell"
            }:
                continue
            table_id = str(structure.get("table_id") or "").strip()
            row_index = structure.get("row_index")
            row_header = normalize_phrase(str(structure.get("row_header") or ""))
            if table_id or row_index is not None or row_header:
                identities.add((table_id, row_index, row_header))
        elif item.get("kind") == "visual_evidence_units":
            for unit in item.get("units", []):
                if not isinstance(unit, dict) or unit.get("evidence_type") not in {
                    "table_row", "row_column_relationship"
                }:
                    continue
                structure_id = str(unit.get("structure_id") or "").strip()
                row_index = unit.get("row_index")
                header_values = [
                    *(unit.get("row_path") or []),
                    unit.get("row_header") or "",
                ]
                normalized_headers: List[str] = []
                for value in header_values:
                    normalized = normalize_phrase(str(value))
                    if normalized and normalized not in normalized_headers:
                        normalized_headers.append(normalized)
                row_header = " > ".join(normalized_headers)
                if structure_id or row_index is not None or row_header:
                    identities.add((structure_id, row_index, row_header))
    return identities


def conflicting_table_row_identities(
    first: FinalAnnotation,
    second: FinalAnnotation,
) -> bool:
    first_rows = table_row_identities(first)
    second_rows = table_row_identities(second)
    if not first_rows or not second_rows:
        return False
    shared_structures = {
        structure_id for structure_id, _, _ in first_rows if structure_id
    } & {
        structure_id for structure_id, _, _ in second_rows if structure_id
    }
    for structure_id in shared_structures:
        first_in_structure = {
            (row_index, row_header)
            for current_structure, row_index, row_header in first_rows
            if current_structure == structure_id
        }
        second_in_structure = {
            (row_index, row_header)
            for current_structure, row_index, row_header in second_rows
            if current_structure == structure_id
        }
        if first_in_structure != second_in_structure:
            return True
    return False


def records_are_duplicates(first: FinalAnnotation, second: FinalAnnotation) -> bool:
    if (
        first.source.document_id != second.source.document_id
        or first.source.section.casefold().strip() != second.source.section.casefold().strip()
    ):
        return False
    if statement_mode(first) != statement_mode(second) or not types_compatible(first, second):
        return False
    if conflicting_table_row_identities(first, second):
        return False

    same_statement = annotation_signature(first) == annotation_signature(second)
    first_focus = re.sub(
        r"[^\w%µ<>≥≤]+", " ", annotation_focus_text(first).casefold()
    ).strip()
    second_focus = re.sub(
        r"[^\w%µ<>≥≤]+", " ", annotation_focus_text(second).casefold()
    ).strip()
    source_score = source_similarity(first, second)
    action_score = phrase_similarity(action_phrases(first), action_phrases(second))
    overlap_score = interval_overlap(first, second)
    shared_visual_units = bool(visual_unit_ids(first) & visual_unit_ids(second))

    focus_containment = bool(
        first_focus
        and second_focus
        and min(len(first_focus), len(second_focus)) >= 12
        and (
            first_focus in second_focus
            or second_focus in first_focus
        )
    )
    if (
        first.source.modality == second.source.modality == "text"
        and focus_containment
        and source_score >= 0.9
        and same_core_clinical_action(first, second)
        and no_conflicting_rule_qualifiers(first, second)
    ):
        # Cross-span duplicate: one copy contains a shared list introduction
        # while the other contains only the atomic child. Fusion preserves the
        # richer grounded route/context instead of presenting both to reviewers.
        return True

    if first_focus and first_focus == second_focus and (
        overlap_score >= 0.9
        or shared_visual_units
        or (
            first.source.modality != second.source.modality
            and action_score >= 0.3
        )
    ):
        # Exact atomic focus at the same source location is a reconciliation
        # candidate even when one draft contains a conflicting/invalid field.
        # Repeated boilerplate at different text offsets remains separate.
        return True

    if same_statement and (source_score >= 0.72 or (overlap_score >= 0.9 and source_score >= 0.45)):
        return True
    if (
        source_score >= 0.92
        and action_score >= 0.5
        and first.source.modality != second.source.modality
    ):
        # Exact focused evidence across modalities may carry complementary
        # grounded fields (for example a route visible only in the table).
        return True
    if (
        action_score >= 0.8
        and source_score >= 0.72
        and (overlap_score >= 0.5 or first.source.modality != second.source.modality)
    ):
        return True
    return False


def unresolved_issue_count(record: FinalAnnotation) -> int:
    return sum(
        len(item.get("issue_codes", []))
        for item in record.evidence
        if item.get("kind") == "semantic_validation"
    )


def record_quality(record: FinalAnnotation) -> Tuple[int, int, int, int]:
    certainty_rank = {"speculative": 0, "conditional": 1, "definite": 2}
    modality_rank = 2 if record.source.modality == "text" else 1
    return (
        -unresolved_issue_count(record),
        certainty_rank.get(record.recommendation.certainty, 0),
        1 if record.recommendation.type != "other" else 0,
        modality_rank,
    )


def fuse_evidence(first: FinalAnnotation, second: FinalAnnotation) -> List[Dict[str, Any]]:
    combined: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for item in [*first.evidence, *second.evidence]:
        fingerprint = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
        if fingerprint not in seen:
            seen.add(fingerprint)
            combined.append(item)
    return combined


def normalize_phrase(value: str) -> str:
    return re.sub(r"[^\w%µ<>≥≤]+", " ", value.casefold()).strip()


def record_support_text(record: FinalAnnotation) -> str:
    values = [record.source.text_span]
    for item in record.evidence:
        if item.get("kind") in {"annotation_focus", "text"}:
            values.append(str(item.get("canonical_text") or ""))
        if item.get("kind") == "visual_evidence_units":
            for unit in item.get("units", []):
                if not isinstance(unit, dict):
                    continue
                values.extend(
                    str(value)
                    for value in [
                        unit.get("evidence_text"),
                        unit.get("row_header"),
                        *(unit.get("row_path") or []),
                        unit.get("caption_or_label"),
                        *(unit.get("column_headers") or []),
                        *(
                            " ".join(
                                str(part)
                                for part in [
                                    cell.get("column_header"),
                                    cell.get("value"),
                                    cell.get("unit"),
                                    *(cell.get("footnote_markers") or []),
                                ]
                                if part
                            )
                            for cell in (unit.get("row_cells") or [])
                            if isinstance(cell, dict)
                        ),
                        *(unit.get("path_nodes") or []),
                        *(unit.get("units") or []),
                        *(unit.get("footnotes") or []),
                    ]
                    if value
                )
    return "\n".join(value for value in values if value)


def value_supported_for_merge(record: FinalAnnotation, field_path: str, value: str) -> bool:
    if not valid_value_for_field(field_path, value):
        return False
    normalized_value = normalize_phrase(value)
    found_support_record = False
    for item in record.evidence:
        if item.get("kind") != "field_support":
            continue
        for support in item.get("supports", []):
            if not isinstance(support, dict) or support.get("field_path") != field_path:
                continue
            if normalize_phrase(str(support.get("value") or "")) != normalized_value:
                continue
            found_support_record = True
            if support.get("support_mode") in {
                "explicit", "structural_composition", "document_normalization"
            }:
                return True
    if found_support_record:
        return False
    return value_is_grounded(value, record_support_text(record))


def merge_supported_values(
    preferred: FinalAnnotation,
    other: FinalAnnotation,
    field_path: str,
    preferred_values: List[str],
    other_values: Iterable[str],
) -> List[str]:
    result = list(preferred_values)
    seen = {normalize_phrase(value) for value in result}
    for value in other_values:
        normalized = normalize_phrase(value)
        if not normalized or normalized in seen:
            continue
        if value_supported_for_merge(other, field_path, value):
            result.append(value)
            seen.add(normalized)
    return result


def merge_supported_logic(
    preferred: FinalAnnotation,
    other: FinalAnnotation,
    field_path: str,
    current: LogicExpression,
    addition: LogicExpression,
    *,
    empty_operator: str,
) -> LogicExpression:
    """Preserve Boolean meaning during fusion; never union unlike trees."""
    current = normalize_logic_expression(
        current,
        empty_operator="any_of" if empty_operator == "any_of" else "all_of",
    )
    addition = normalize_logic_expression(
        addition,
        empty_operator="any_of" if empty_operator == "any_of" else "all_of",
    )
    if logic_expression_key(current) == logic_expression_key(addition):
        return current
    if not logic_expression_is_empty(current) or logic_expression_is_empty(addition):
        return current
    if all(
        value_supported_for_merge(other, field_path, value)
        for value in logic_expression_values(addition)
    ):
        return addition
    return current


def fuse_records(preferred: FinalAnnotation, other: FinalAnnotation) -> FinalAnnotation:
    fused = deepcopy(preferred)
    fused.evidence = fuse_evidence(preferred, other)
    fused.evidence.append(
        {
            "kind": "reconciliation",
            "status": "merged",
            "source_record_ids": [preferred.id, other.id],
            "source_modalities": [preferred.source.modality, other.source.modality],
            "reason": "same focused clinical statement",
        }
    )
    for field_name in (
        "subjects", "procedure", "patient_population", "conditions", "diagnostic_criteria",
        "thresholds", "exclusions",
    ):
        setattr(
            fused.context,
            field_name,
            merge_supported_values(
                preferred,
                other,
                f"context.{field_name}",
                list(getattr(fused.context, field_name)),
                getattr(other.context, field_name),
            ),
        )
    for field_name in (
        "drugs", "doses", "routes", "durations", "frequencies", "procedures",
        "monitoring", "instruments", "preparation_steps", "other_actions",
    ):
        setattr(
            fused.actions,
            field_name,
            merge_supported_values(
                preferred,
                other,
                f"actions.{field_name}",
                list(getattr(fused.actions, field_name)),
                getattr(other.actions, field_name),
            ),
        )
    fused.timing = merge_supported_values(
        preferred, other, "timing", list(fused.timing), other.timing
    )
    fused.logic.if_ = merge_supported_logic(
        preferred,
        other,
        "logic.if",
        fused.logic.if_,
        other.logic.if_,
        empty_operator="all_of",
    )
    fused.logic.unless = merge_supported_logic(
        preferred,
        other,
        "logic.unless",
        fused.logic.unless,
        other.logic.unless,
        empty_operator="any_of",
    )
    return fused


def visual_unit_ids(record: FinalAnnotation) -> Set[str]:
    return {
        str(unit_id)
        for item in record.evidence
        if item.get("kind") == "visual_evidence_units"
        for unit_id in item.get("evidence_unit_ids", [])
        if unit_id
    }


def has_text_evidence(record: FinalAnnotation) -> bool:
    return record.source.modality == "text" or any(
        item.get("kind") == "text" for item in record.evidence
    )


def merge_annotations(
    text_annotations: List[FinalAnnotation],
    image_annotations: List[FinalAnnotation],
    visual_coverage: Optional[List[VisualEvidenceCoverage]] = None,
) -> List[FinalAnnotation]:
    merged: List[FinalAnnotation] = []
    for candidate in [*text_annotations, *image_annotations]:
        duplicate_index = next(
            (
                index
                for index, existing in enumerate(merged)
                if records_are_duplicates(existing, candidate)
            ),
            None,
        )
        if duplicate_index is None:
            merged.append(candidate)
            continue

        existing = merged[duplicate_index]
        preferred = candidate if record_quality(candidate) > record_quality(existing) else existing
        other = existing if preferred is candidate else candidate
        merged[duplicate_index] = fuse_records(preferred, other)

    for index, record in enumerate(merged, start=1):
        record.id = f"rec_{index:03d}"

    if visual_coverage is not None:
        for coverage in visual_coverage:
            linked_records = [
                record for record in merged
                if coverage.evidence_unit_id in visual_unit_ids(record)
            ]
            if linked_records:
                coverage.annotation_ids = [record.id for record in linked_records]
                coverage.status = (
                    "linked_to_existing"
                    if any(has_text_evidence(record) for record in linked_records)
                    else "new_annotation"
                )
                coverage.reason = (
                    "Visuelle Evidenz wurde mit einer bestehenden Textannotation zusammengeführt"
                    if coverage.status == "linked_to_existing"
                    else "Visuelle Regelevidenz trägt eine eigenständige Annotation"
                )
    return merged


PUBLIC_TEXT_EVIDENCE_KEYS = (
    "kind", "page", "bbox", "canonical_offsets", "canonical_text",
    "segment_id", "role", "relationship", "source_modality", "support_for",
)
PUBLIC_VISUAL_EVIDENCE_KEYS = (
    "kind", "page", "bbox", "image_path", "page_snapshot_path",
    "caption_or_label", "placeholder_text", "evidence_unit_ids",
)
PUBLIC_EVIDENCE_KINDS = {"text", "text_context", "image", "image+text_context"}


def _dedupe_dicts(values: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for value in values:
        fingerprint = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        if fingerprint not in seen:
            seen.add(fingerprint)
            result.append(value)
    return result


def _unique_texts(values: Iterable[Any]) -> List[str]:
    result: List[str] = []
    seen: Set[str] = set()
    for value in values:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result


def _non_subsumed_texts(values: Iterable[Any]) -> List[str]:
    unique = _unique_texts(values)
    return [
        text
        for text in unique
        if not any(
            text.casefold() != other.casefold()
            and text.casefold() in other.casefold()
            for other in unique
        )
    ]


def _selected_focus_ids(
    focus_ids: Sequence[str],
    evidence_segments: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Remove duplicate/subsumed focus spans without losing complementary spans."""
    unique: List[Tuple[str, str]] = []
    for segment_id in focus_ids:
        text = str(evidence_segments.get(segment_id, {}).get("text") or "").strip()
        if not text or any(text == known_text for _, known_text in unique):
            continue
        unique.append((segment_id, text))
    return [
        segment_id
        for segment_id, text in unique
        if not any(text != other_text and text in other_text for _, other_text in unique)
    ]


def _valid_segment_bbox(value: Any) -> Optional[List[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        bbox = [float(coordinate) for coordinate in value]
    except (TypeError, ValueError):
        return None
    if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
        return None
    return bbox


def _segment_offsets(segment: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    value = segment.get("canonical_offsets")
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        start, end = int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return None
    return (start, end) if start <= end else None


def _locator_text(value: Any) -> str:
    """Normalize punctuation/spacing while retaining clinical symbols."""
    return re.sub(r"[^\w%µ<>≥≤]+", " ", str(value or "").casefold()).strip()


def _source_location(page: int, bbox: Sequence[float]) -> SourceLocation:
    return SourceLocation(page=page, bbox=[float(value) for value in bbox])


def _set_source_coordinates_from_focus(
    record: FinalAnnotation,
    selected_focus_ids: Sequence[str],
    evidence_segments: Dict[str, Dict[str, Any]],
    coordinate_segment_ids: Sequence[str],
) -> None:
    """Anchor a public text record to the items containing its atomic focus.

    Annotation-focus segments intentionally contain exact text and canonical
    offsets but usually no coordinates. Parsed text-item segments contain the
    coordinates. Join them by offset overlap and retain every matching page
    fragment in ``source.locations``. ``source.page``/``source.bbox`` remain a
    backward-compatible primary locator on the best-scoring page.
    """
    if record.source.modality not in {None, "text"}:
        return

    # A broad single-page source unit is a valid fallback for this project's
    # coordinate contract: the bbox must contain the rule, but need not isolate
    # its exact line.  Preserve it unless focus projection finds a narrower,
    # trustworthy locator below.
    fallback_page = record.source.page
    fallback_bbox = _valid_segment_bbox(record.source.bbox)

    focus_ranges = [
        offsets
        for segment_id in selected_focus_ids
        if (offsets := _segment_offsets(evidence_segments.get(segment_id, {})))
        is not None
    ]
    focus_texts = [
        re.sub(r"\s+", " ", str(evidence_segments.get(segment_id, {}).get("text") or "")).strip()
        for segment_id in selected_focus_ids
    ]
    focus_texts = [text for text in focus_texts if text]

    # (overlapping focus characters, page, bbox)
    matches: List[Tuple[int, int, List[float]]] = []
    for segment_id in coordinate_segment_ids:
        segment = evidence_segments.get(segment_id, {})
        if segment_id in selected_focus_ids:
            # Focus segments normally have no bbox; allowing them to compete
            # with their parsed source item would also double-count overlap.
            continue
        page = segment.get("page")
        bbox = _valid_segment_bbox(segment.get("bbox"))
        if not isinstance(page, int) or bbox is None:
            continue

        offsets = _segment_offsets(segment)
        overlap = 0
        if offsets is not None:
            overlap = sum(
                max(0, min(offsets[1], focus_end) - max(offsets[0], focus_start))
                for focus_start, focus_end in focus_ranges
            )

        # Some composed/legacy focus records have no offsets. Match normalized
        # text so punctuation spacing (for example i.d.R. vs i .d. R.) does not
        # make a traceable annotation lose its coordinates.
        if overlap <= 0 and not focus_ranges:
            segment_text = _locator_text(segment.get("text"))
            for focus_text in (_locator_text(value) for value in focus_texts):
                if not segment_text or not focus_text:
                    continue
                if segment_text in focus_text or focus_text in segment_text:
                    score = min(len(segment_text), len(focus_text))
                    # Prefer the atomic child at the end of a composed focus
                    # over its shared introduction, including across pages.
                    if focus_text.endswith(segment_text):
                        score = len(focus_text) + 1
                    overlap = max(overlap, score)
                    continue
                if len(segment_text) >= 12 and len(focus_text) >= len(segment_text):
                    suffix = focus_text[-len(segment_text):]
                    if SequenceMatcher(None, suffix, segment_text).ratio() >= 0.90:
                        overlap = max(overlap, len(focus_text) + 1)

        if overlap > 0:
            matches.append((overlap, page, bbox))

    if not matches:
        if isinstance(fallback_page, int) and fallback_bbox is not None:
            record.source.page = fallback_page
            record.source.bbox = fallback_bbox
            record.source.locations = [_source_location(fallback_page, fallback_bbox)]
            return
        # Do not invent coordinates for an unrelated item.  The strict output
        # gate will stop this run before an accepted null-bbox record is written.
        record.source.page = None
        record.source.bbox = None
        record.source.locations = []
        return

    # Preserve each distinct matched source fragment, including fragments on
    # secondary pages. Do not envelope across pages or create a fictional box.
    seen_locations: Set[Tuple[int, Tuple[float, ...]]] = set()
    locations: List[SourceLocation] = []
    for _, page, bbox in sorted(matches, key=lambda item: (item[1], item[2])):
        if not all(0.0 <= coordinate <= 1.0 for coordinate in bbox):
            continue
        key = (page, tuple(round(coordinate, 8) for coordinate in bbox))
        if key in seen_locations:
            continue
        seen_locations.add(key)
        locations.append(_source_location(page, bbox))

    page_scores: Dict[int, int] = {}
    for overlap, page, _ in matches:
        page_scores[page] = page_scores.get(page, 0) + overlap
    selected_page = min(
        page_scores,
        key=lambda page: (-page_scores[page], page),
    )
    boxes = [bbox for _, page, bbox in matches if page == selected_page]
    record.source.page = selected_page
    record.source.bbox = [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]
    record.source.locations = locations


def _assert_non_null_source_coordinates(records: Sequence[FinalAnnotation]) -> None:
    """Reject an output batch containing an untraceable accepted annotation."""
    invalid_ids: List[str] = []
    for record in records:
        page = record.source.page
        bbox = _valid_segment_bbox(record.source.bbox)
        valid_primary = (
            isinstance(page, int)
            and page >= 1
            and bbox is not None
            and all(0.0 <= coordinate <= 1.0 for coordinate in bbox)
            and bbox[0] < bbox[2]
            and bbox[1] < bbox[3]
        )
        valid_locations: List[SourceLocation] = []
        for location in record.source.locations:
            location_bbox = _valid_segment_bbox(location.bbox)
            if (
                isinstance(location.page, int)
                and location.page >= 1
                and location_bbox is not None
                and all(0.0 <= coordinate <= 1.0 for coordinate in location_bbox)
                and location_bbox[0] < location_bbox[2]
                and location_bbox[1] < location_bbox[3]
            ):
                valid_locations.append(_source_location(location.page, location_bbox))

        # Backfill locations for legacy/visual records that have only the old
        # primary locator. This keeps old producers and consumers compatible.
        if not valid_locations and valid_primary:
            assert isinstance(page, int) and bbox is not None
            valid_locations = [_source_location(page, bbox)]
        record.source.locations = valid_locations

        if (
            not valid_primary
            or not valid_locations
        ):
            invalid_ids.append(record.id)
    if invalid_ids:
        raise ValueError(
            "Accepted annotations require a valid primary source.page/source.bbox "
            "and at least one normalized source.locations entry; unresolved "
            "coordinates for: "
            + ", ".join(invalid_ids)
        )


def _partition_by_source_coordinates(
    records: Sequence[FinalAnnotation],
    audit_annotations: Optional[Dict[str, Any]] = None,
) -> Tuple[List[FinalAnnotation], List[Dict[str, Any]]]:
    """Keep traceable records and quarantine only records without coordinates.

    A missing PDF locator is an output/audit problem, not a reason to discard
    every other annotation produced by an expensive document run. The full
    compact annotation is retained in the rejected sidecar for manual repair.
    """
    accepted: List[FinalAnnotation] = []
    rejected: List[Dict[str, Any]] = []

    for record in records:
        try:
            _assert_non_null_source_coordinates([record])
        except ValueError as error:
            rejected_item: Dict[str, Any] = {
                "id": record.id,
                "section": record.source.section,
                "reason": "unresolved_source_coordinates",
                "error_details": str(error),
                "annotation": model_dump_jsonable(record),
            }
            if audit_annotations and record.id in audit_annotations:
                rejected_item["audit"] = audit_annotations[record.id]
            rejected.append(rejected_item)
        else:
            accepted.append(record)

    return accepted, rejected


def _write_recovery_checkpoint(path_value: Any, payload: Dict[str, Any]) -> None:
    """Atomically persist a late-stage result that needs no more LLM calls."""
    if not path_value:
        return
    path = Path(str(path_value))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.flush()
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _sentence_spans(text: str) -> List[Tuple[int, int]]:
    """Conservative sentence spans used only to trim broad supporting segments."""
    spans: List[Tuple[int, int]] = []
    start = 0
    index = 0
    while index < len(text):
        char = text[index]
        boundary = char == "\n"
        if char in ".!?":
            following = text[index + 1:index + 2]
            if not following or following.isspace():
                token = text[max(start, text.rfind(" ", start, index) + 1):index + 1]
                letters = re.sub(r"[^A-Za-zÄÖÜäöüß]", "", token)
                dotted_abbreviation = bool(
                    re.fullmatch(r"(?:[A-Za-zÄÖÜäöüß]\.){2,}", token)
                )
                short_abbreviation = len(letters) <= 3 and token.endswith(".")
                boundary = not (dotted_abbreviation or short_abbreviation)
        if boundary:
            end = index + (0 if char == "\n" else 1)
            while start < end and text[start].isspace():
                start += 1
            if end > start:
                spans.append((start, end))
            start = index + 1
        index += 1
    while start < len(text) and text[start].isspace():
        start += 1
    if start < len(text):
        spans.append((start, len(text)))
    return spans or ([(0, len(text))] if text.strip() else [])


def _bounded_support_segment(
    segment: Dict[str, Any],
    values: Sequence[str],
    field_paths: Sequence[str],
) -> Dict[str, Any]:
    """Return the smallest exact clauses that visibly support referenced fields."""
    text = str(segment.get("text") or "").strip()
    chosen_spans: List[Tuple[int, int]] = []
    for start, end in _sentence_spans(text):
        sentence = text[start:end].strip()
        if any(value_is_grounded(value, sentence) for value in values if value):
            chosen_spans.append((start, end))

    view = dict(segment)
    if chosen_spans:
        snippets = _unique_texts(text[start:end] for start, end in chosen_spans)
        view["text"] = " ".join(snippets)
        base_offsets = segment.get("canonical_offsets")
        if (
            len(chosen_spans) == 1
            and isinstance(base_offsets, (list, tuple))
            and len(base_offsets) == 2
            and all(isinstance(value, int) for value in base_offsets)
        ):
            view["canonical_offsets"] = [
                int(base_offsets[0]) + chosen_spans[0][0],
                int(base_offsets[0]) + chosen_spans[0][1],
            ]
        elif len(chosen_spans) != 1:
            view["canonical_offsets"] = None
    view["support_for"] = list(dict.fromkeys(str(path) for path in field_paths if path))
    return view


def _logic_text(expression: LogicExpression) -> str:
    operator = str(expression.operator)
    if operator == "condition":
        return str(expression.value or "").strip()
    parts = [_logic_text(operand) for operand in expression.operands]
    parts = [part for part in parts if part]
    if not parts:
        return ""
    if operator == "not":
        return f"NOT ({parts[0]})"
    joiner = " AND " if operator == "all_of" else " OR "
    return f"({joiner.join(parts)})" if len(parts) > 1 else parts[0]

DISPLAY_TAG_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("context.subjects", "Subjects"),
    ("context.procedure", "Procedure context"),
    ("context.patient_population", "Patient population"),
    ("context.conditions", "Clinical conditions"),
    ("context.diagnostic_criteria", "Diagnostic criteria"),
    ("context.thresholds", "Thresholds"),
    ("context.exclusions", "Exclusions"),
    ("actions.drugs", "Drugs"),
    ("actions.doses", "Doses"),
    ("actions.routes", "Routes"),
    ("actions.durations", "Durations"),
    ("actions.frequencies", "Frequencies"),
    ("actions.procedures", "Clinical procedures"),
    ("actions.monitoring", "Monitoring"),
    ("actions.instruments", "Instruments"),
    ("actions.preparation_steps", "Preparation"),
    ("actions.other_actions", "Other actions"),
    ("timing", "Timing"),
)


def _record_values(record: FinalAnnotation, field_path: str) -> List[str]:
    value: Any = record
    for part in field_path.split("."):
        value = getattr(value, part, None)
    if not isinstance(value, (list, tuple)):
        return []
    return _unique_texts(str(item).strip() for item in value if str(item).strip())


def attach_annotation_display(records: Sequence[FinalAnnotation]) -> None:
    """Attach UI tags without altering the already generated clinical summary."""
    for record in records:
        groups: List[MedicalTagGroup] = []
        for field_path, label in DISPLAY_TAG_FIELDS:
            values = _record_values(record, field_path)
            if values:
                groups.append(
                    MedicalTagGroup(field=field_path, label=label, values=values)
                )

        if_text = _logic_text(record.logic.if_)
        unless_text = _logic_text(record.logic.unless)
        if if_text:
            groups.append(MedicalTagGroup(field="logic.if", label="IF", values=[if_text]))
        if unless_text:
            groups.append(
                MedicalTagGroup(field="logic.unless", label="UNLESS", values=[unless_text])
            )

        groups.extend(
            [
                MedicalTagGroup(
                    field="recommendation.type",
                    label="Recommendation type",
                    values=[str(record.recommendation.type)],
                ),
                MedicalTagGroup(
                    field="recommendation.strength",
                    label="Strength",
                    values=[str(record.recommendation.strength)],
                ),
                MedicalTagGroup(
                    field="recommendation.certainty",
                    label="Certainty",
                    values=[str(record.recommendation.certainty)],
                ),
            ]
        )
        record.display = AnnotationDisplay(
            summary=record.display.summary,
            medical_tags=groups,
        )


def _retrieval_text(record: FinalAnnotation, direct_texts: Sequence[str]) -> str:
    """Deterministic, self-contained projection for embedding and retrieval."""
    lines: List[str] = [f"Section: {record.source.section}"]
    if record.display.summary:
        lines.append(f"Clinical summary: {record.display.summary}")

    context_fields = (
        ("Subjects", record.context.subjects),
        ("Patient population", record.context.patient_population),
        ("Clinical conditions", record.context.conditions),
        ("Procedure context", record.context.procedure),
        ("Diagnostic criteria", record.context.diagnostic_criteria),
        ("Thresholds", record.context.thresholds),
        ("Exclusions", record.context.exclusions),
    )
    for label, values in context_fields:
        cleaned = _non_subsumed_texts(values)
        if cleaned:
            lines.append(f"{label}: {'; '.join(cleaned)}")

    if_text = _logic_text(record.logic.if_)
    unless_text = _logic_text(record.logic.unless)
    if if_text:
        lines.append(f"Applies when: {if_text}")
    if unless_text:
        lines.append(f"Does not apply when: {unless_text}")

    lines.append(
        "Recommendation: "
        f"type={record.recommendation.type}; "
        f"strength={record.recommendation.strength}; "
        f"certainty={record.recommendation.certainty}"
    )
    action_fields = (
        ("Drugs", record.actions.drugs),
        ("Doses", record.actions.doses),
        ("Routes", record.actions.routes),
        ("Durations", record.actions.durations),
        ("Frequencies", record.actions.frequencies),
        ("Procedures", record.actions.procedures),
        ("Monitoring", record.actions.monitoring),
        ("Instruments", record.actions.instruments),
        ("Preparation", record.actions.preparation_steps),
        ("Other actions", record.actions.other_actions),
    )
    for label, values in action_fields:
        cleaned = _non_subsumed_texts(values)
        if cleaned:
            lines.append(f"{label}: {'; '.join(cleaned)}")
    timing = _non_subsumed_texts(record.timing)
    if timing:
        lines.append(f"Timing: {'; '.join(timing)}")
    direct = _unique_texts(direct_texts)
    if direct:
        lines.append(f"Direct source evidence: {' '.join(direct)}")
    return "\n".join(lines)


def build_bounded_public_evidence(
    record: FinalAnnotation,
    *,
    focus_ids: Sequence[str],
    annotation_segment_ids: Sequence[str],
    evidence_segments: Dict[str, Dict[str, Any]],
    supports: Sequence[Dict[str, Any]],
    original_evidence: Sequence[Dict[str, Any]],
    visual_unit_ids: Sequence[str],
    validation_codes: Sequence[str],
) -> Tuple[List[Dict[str, Any]], List[str], str]:
    """Build bounded source evidence, retrieval text, and a stable audit join."""
    selected_focus_ids = _selected_focus_ids(focus_ids, evidence_segments)
    support_by_segment: Dict[str, Dict[str, List[str]]] = {}
    for support in supports:
        if str(support.get("support_mode") or "") == "uncertain_inference":
            continue
        for segment_id in support.get("evidence_segment_ids", []):
            segment_id = str(segment_id)
            segment = evidence_segments.get(segment_id, {})
            field_path = str(support.get("field_path") or "")
            relationship = str(segment.get("relationship") or "")
            support_mode = str(support.get("support_mode") or "")
            # Public context exists to make the direct rule interpretable, not to
            # repeat every provenance segment. Applicability/Boolean ancestry is
            # needed in the retrieval unit. A terminology definition is also safe
            # when it explicitly normalizes a value. Inherited action/timing
            # provenance can contain sibling recommendations and therefore stays
            # available only in the audit sidecar.
            include_publicly = (
                field_path.startswith("context.")
                or field_path.startswith("logic.")
                or support_mode == "document_normalization"
                or relationship == "document_alias"
            )
            if not include_publicly:
                continue
            bucket = support_by_segment.setdefault(
                segment_id, {"values": [], "field_paths": []}
            )
            bucket["values"].append(str(support.get("value") or ""))
            bucket["field_paths"].append(field_path)

    supporting_ids = [
        segment_id
        for segment_id in support_by_segment
        if segment_id not in selected_focus_ids and segment_id in evidence_segments
    ]
    public_segments: List[Dict[str, Any]] = []
    for segment_id in supporting_ids:
        segment = evidence_segments[segment_id]
        bounded = _bounded_support_segment(
            segment,
            support_by_segment[segment_id]["values"],
            support_by_segment[segment_id]["field_paths"],
        )
        public_segments.append(bounded)
    public_segments.extend(evidence_segments[segment_id] for segment_id in selected_focus_ids)

    # Remove an inherited/shared segment when its exact text is already contained
    # in a selected direct focus. This keeps the public projection concise.
    direct_texts = [
        str(evidence_segments[segment_id].get("text") or "").strip()
        for segment_id in selected_focus_ids
    ]
    public_segments = [
        segment
        for segment in public_segments
        if segment.get("role") == "direct"
        or not any(
            str(segment.get("text") or "").strip()
            and str(segment.get("text") or "").strip() in direct_text
            for direct_text in direct_texts
        )
    ]

    public_items: List[Dict[str, Any]] = []
    public_segment_ids: List[str] = []
    bounded_texts: List[str] = []
    for segment in public_segments:
        text = str(segment.get("text") or "").strip()
        segment_id = str(segment.get("segment_id") or "")
        if not text or not segment_id:
            continue
        public_segment_ids.append(segment_id)
        bounded_texts.append(text)
        item: Dict[str, Any] = {
            "kind": "text",
            "segment_id": segment_id,
            "canonical_text": text,
            "role": segment.get("role", "shared_rule"),
            "relationship": segment.get("relationship", "same_rule"),
            "source_modality": segment.get("source_modality", record.source.modality or "text"),
        }
        for key in ("page", "bbox", "canonical_offsets", "support_for"):
            if segment.get(key) is not None:
                item[key] = segment.get(key)
        public_items.append(item)

    for raw in original_evidence:
        kind = str(raw.get("kind") or "")
        if kind not in {"image", "image+text_context"}:
            continue
        item = {
            key: raw.get(key)
            for key in PUBLIC_VISUAL_EVIDENCE_KEYS
            if key in raw and key not in {"evidence_unit_ids"}
        }
        item["evidence_unit_ids"] = list(dict.fromkeys(str(value) for value in visual_unit_ids))
        public_items.append(item)

    retrieval_text = _retrieval_text(record, direct_texts)
    public_items.append({
        "kind": "retrieval_text",
        "text": retrieval_text,
        "derived_from_segment_ids": list(dict.fromkeys(public_segment_ids)),
        "embedding_input": True,
        "verbatim_source": False,
    })
    public_items.append({
        "kind": "traceability",
        "annotation_id": record.id,
        "audit_join_key": record.id,
        "evidence_segment_ids": list(dict.fromkeys(public_segment_ids)),
        "visual_unit_ids": list(dict.fromkeys(str(value) for value in visual_unit_ids)),
        "validation_status": "review_required" if validation_codes else "verified",
        "issue_codes": list(dict.fromkeys(str(code) for code in validation_codes)),
        "retrieval_text_sha256": hashlib.sha256(retrieval_text.encode("utf-8")).hexdigest(),
    })

    record.source.text_span = "\n".join(_unique_texts(bounded_texts))
    record.source.context_text = None
    _set_source_coordinates_from_focus(
        record,
        selected_focus_ids,
        evidence_segments,
        annotation_segment_ids,
    )
    if len(public_segments) == 1:
        offsets = public_segments[0].get("canonical_offsets")
        if isinstance(offsets, (list, tuple)) and len(offsets) == 2:
            record.source.offsets = (int(offsets[0]), int(offsets[1]))
        else:
            record.source.offsets = None
    else:
        record.source.offsets = None
    return _dedupe_dicts(public_items), list(dict.fromkeys(public_segment_ids)), retrieval_text


def _audit_namespace(record: FinalAnnotation) -> str:
    value = "|".join(
        [record.source.document_id, record.source.section, record.source.document_type]
    )
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def _generation_event_id(event: Dict[str, Any]) -> str:
    payload = json.dumps(event, sort_keys=True, ensure_ascii=False, default=str)
    return f"event:{hashlib.sha1(payload.encode('utf-8')).hexdigest()[:16]}"


def build_audit_sidecar_and_compact_annotations(
    records: List[FinalAnnotation],
    visual_coverage: Sequence[VisualEvidenceCoverage],
    *,
    schema_version: str,
    metrics: Dict[str, int],
    document_aliases: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Move every tracking object out of FinalAnnotation and deduplicate it."""
    annotations: Dict[str, Any] = {}
    evidence_segments: Dict[str, Any] = {}
    visual_units: Dict[str, Any] = {}
    generation_events: Dict[str, Any] = {}
    compact_visual_coverage: List[Dict[str, Any]] = []

    for coverage_item in visual_coverage:
        coverage_data = model_dump_jsonable(coverage_item)
        raw_unit = coverage_data.pop("evidence_unit", None)
        if isinstance(raw_unit, dict):
            unit_id = str(raw_unit.get("evidence_unit_id") or "")
            if unit_id:
                visual_units.setdefault(unit_id, raw_unit)
        compact_visual_coverage.append(coverage_data)

    for record in records:
        # Several annotations produced from one source span may intentionally
        # share the same SourceRecord instance.  The public evidence projection
        # rewrites text_span/offsets for each individual rule, so detach the
        # source before any mutation.  Otherwise the last projected sibling
        # overwrites the source text and PDF highlight of earlier annotations.
        record.source = deepcopy(record.source)
        original_evidence = list(record.evidence)
        namespace = _audit_namespace(record)
        segment_id_map: Dict[str, str] = {}
        focus_items = [
            dict(item)
            for item in original_evidence
            if item.get("kind") == "annotation_focus"
        ]
        focus_ids: List[str] = []
        for index, focus in enumerate(focus_items, start=1):
            focus_id = (
                f"{record.id}:focus"
                if len(focus_items) == 1
                else f"{record.id}:focus:{index:03d}"
            )
            original_id = str(focus.get("segment_id") or "annotation:focus")
            segment_id_map.setdefault(original_id, focus_id)
            focus_ids.append(focus_id)
            focus["segment_id"] = focus_id
            focus["text"] = focus.pop("canonical_text", "")
            focus["canonical_offsets"] = focus.get("canonical_offsets")
            focus["role"] = "direct"
            focus["relationship"] = "annotation_focus"
            focus["source_modality"] = record.source.modality or "text"
            focus.pop("kind", None)
            evidence_segments[focus_id] = focus

        annotation_segment_ids: List[str] = list(focus_ids)
        for item in original_evidence:
            if item.get("kind") != "evidence_bundle":
                continue
            for raw_segment in item.get("segments", []):
                if not isinstance(raw_segment, dict):
                    continue
                segment = dict(raw_segment)
                old_id = str(segment.get("segment_id") or "")
                if not old_id:
                    continue
                global_id = f"segment:{namespace}:{old_id}"
                segment_id_map[old_id] = global_id
                segment["segment_id"] = global_id
                evidence_segments.setdefault(global_id, segment)
                annotation_segment_ids.append(global_id)

        supports: List[Dict[str, Any]] = []
        validations: List[Dict[str, Any]] = []
        annotation_visual_ids: List[str] = []
        event_ids: List[str] = []
        for item in original_evidence:
            kind = str(item.get("kind") or "")
            if kind == "field_support":
                for raw_support in item.get("supports", []):
                    if not isinstance(raw_support, dict):
                        continue
                    support = dict(raw_support)
                    support["evidence_segment_ids"] = [
                        segment_id_map.get(str(segment_id), str(segment_id))
                        for segment_id in support.get("evidence_segment_ids", [])
                    ]
                    supports.append(support)
            elif kind == "semantic_validation":
                validations.append({
                    "status": item.get("status", "unresolved"),
                    "issue_codes": list(item.get("issue_codes", [])),
                    "issues": list(item.get("issues", [])),
                })
            elif kind == "visual_evidence_units":
                annotation_visual_ids.extend(
                    str(value) for value in item.get("evidence_unit_ids", []) if value
                )
                for raw_unit in item.get("units", []):
                    if not isinstance(raw_unit, dict):
                        continue
                    unit_id = str(raw_unit.get("evidence_unit_id") or "")
                    if unit_id:
                        visual_units.setdefault(unit_id, raw_unit)
            elif kind not in PUBLIC_EVIDENCE_KINDS | {
                "annotation_focus", "evidence_bundle", "field_support",
                "semantic_validation", "visual_evidence_units",
            }:
                event = dict(item)
                event_id = _generation_event_id(event)
                generation_events.setdefault(event_id, event)
                event_ids.append(event_id)

        validation_codes = [
            code for validation in validations for code in validation["issue_codes"]
        ]
        validation_messages = [
            message for validation in validations for message in validation["issues"]
        ]
        public_evidence, public_segment_ids, retrieval_text = build_bounded_public_evidence(
            record,
            focus_ids=focus_ids,
            annotation_segment_ids=annotation_segment_ids,
            evidence_segments=evidence_segments,
            supports=supports,
            original_evidence=original_evidence,
            visual_unit_ids=annotation_visual_ids,
            validation_codes=validation_codes,
        )
        annotations[record.id] = {
            "annotation_id": record.id,
            "focus_segment_ids": list(dict.fromkeys(focus_ids)),
            "evidence_segment_ids": list(dict.fromkeys(annotation_segment_ids)),
            "public_evidence_segment_ids": public_segment_ids,
            "field_support": _dedupe_dicts(supports),
            "validation": {
                "status": "unresolved" if validation_codes else "passed",
                "issue_codes": list(dict.fromkeys(validation_codes)),
                "issues": list(dict.fromkeys(validation_messages)),
            },
            "visual_unit_ids": list(dict.fromkeys(annotation_visual_ids)),
            "generation_event_ids": list(dict.fromkeys(event_ids)),
            "retrieval_text_sha256": hashlib.sha256(
                retrieval_text.encode("utf-8")
            ).hexdigest(),
        }
        record.evidence = public_evidence

    return {
        "schema_version": schema_version,
        "annotations": annotations,
        "evidence_segments": evidence_segments,
        "visual_units": visual_units,
        "generation_events": generation_events,
        "visual_coverage": compact_visual_coverage,
        "document_aliases": list(document_aliases or []),
        "metrics": dict(metrics),
    }


def output_payload(records: List[FinalAnnotation], root_key: Optional[str]) -> Any:
    dumped = [model_dump_jsonable(record) for record in records]
    if root_key:
        return {root_key: dumped}
    return dumped


def source_identity(record: FinalAnnotation) -> Tuple[Any, ...]:
    source = record.source
    if source.offsets is not None:
        return (source.document_id, source.document_type, source.section, tuple(source.offsets), source.modality)
    return (source.document_id, source.document_type, source.section, source.text_span, source.modality)


def span_identity(section: Any, start: int, end: int) -> Tuple[Any, ...]:
    return (section.document_id, section.document_type, section.section, (start, end), "text")


STRUCTURED_ZERO_SPAN_FALLBACK_KINDS = {"list_item", "table_row"}
NON_RULE_FALLBACK_SECTION_RE = re.compile(
    r"\b(?:literatur|references?|bibliograph(?:y|ie)|abkürzungsverzeichnis|"
    r"abbreviations?|glossar|glossary|geltungsbereich|scope|freigabe|approval)\b",
    re.IGNORECASE,
)


def _item_attribute(item: Any, *names: str) -> Any:
    for name in names:
        if isinstance(item, dict) and name in item:
            return item[name]
        if hasattr(item, name):
            return getattr(item, name)
    return None


def _normalized_item_kind(item: Any) -> str:
    raw_kind = _item_attribute(item, "kind", "item_kind", "item_type", "type")
    if hasattr(raw_kind, "value"):
        raw_kind = raw_kind.value
    normalized = str(raw_kind or "").strip().casefold().replace("-", "_").replace(" ", "_")
    # Also tolerate Enum string representations such as ItemKind.LIST_ITEM.
    return normalized.rsplit(".", 1)[-1]


def _explicit_item_offsets(item: Any) -> Optional[Tuple[int, int]]:
    raw_offsets = _item_attribute(item, "canonical_offsets", "offsets")
    if (
        isinstance(raw_offsets, (list, tuple))
        and len(raw_offsets) == 2
        and all(isinstance(value, int) for value in raw_offsets)
    ):
        return int(raw_offsets[0]), int(raw_offsets[1])

    for start_name, end_name in (
        ("start", "end"),
        ("start_offset", "end_offset"),
        ("canonical_start", "canonical_end"),
    ):
        start = _item_attribute(item, start_name)
        end = _item_attribute(item, end_name)
        if isinstance(start, int) and isinstance(end, int):
            return start, end
    return None


def structured_zero_span_fallback_offsets(section: Any, chunk: Any) -> List[Tuple[int, int]]:
    """Return canonical offsets for parsed rule-bearing units in an empty LLM batch.

    This deliberately uses only parser-labelled list items and table rows. Plain
    paragraphs, scope statements, literature and administrative text therefore
    remain rejected when the span selector returns an empty batch. The normal
    rule expansion, field extraction and semantic validation stages still run.
    """
    if NON_RULE_FALLBACK_SECTION_RE.search(str(section.section or "")):
        return []

    offsets: List[Tuple[int, int]] = []
    seen: Set[Tuple[int, int]] = set()
    chunk_start = int(chunk.start)
    raw_chunk_end = _item_attribute(chunk, "end")
    chunk_end = (
        int(raw_chunk_end)
        if isinstance(raw_chunk_end, int)
        else chunk_start + len(chunk.text)
    )

    for item in section.items:
        if _normalized_item_kind(item) not in STRUCTURED_ZERO_SPAN_FALLBACK_KINDS:
            continue

        item_text = str(_item_attribute(item, "text", "canonical_text") or "").strip()
        if not item_text:
            continue

        absolute_offsets = _explicit_item_offsets(item)
        if absolute_offsets is not None:
            start, end = absolute_offsets
            if start < 0 or end <= start or end > len(section.text):
                continue
            # Do not create a clipped clinical unit at a chunk boundary. Chunk
            # overlap gives a complete copy of the item to another chunk.
            if start < chunk_start or end > chunk_end:
                continue
        else:
            local_offsets = find_span_offsets(item_text, chunk.text)
            if local_offsets is None:
                continue
            start = chunk_start + local_offsets[0]
            end = chunk_start + local_offsets[1]

        pair = (start, end)
        if pair not in seen:
            seen.add(pair)
            offsets.append(pair)

    return sorted(offsets)


def call_span_candidate_batch(
    config: Dict[str, Any],
    chunk: Any,
    max_spans: int,
    metrics: Dict[str, int],
) -> Tuple[SpanCandidateBatch, Optional[Dict[str, Any]]]:
    settings = llm_settings(config)
    messages = build_span_messages(chunk, max_spans=max_spans)

    def invoke(call_settings: Dict[str, Any]) -> SpanCandidateBatch:
        return call_llm_structured(
            messages=messages,
            response_model=SpanCandidateBatch,
            schema_name="SpanCandidateBatch",
            require_complete_batch=True,
            **call_settings,
        )

    try:
        return invoke(settings), None
    except IncompleteBatchError as first_error:
        metrics["truncated_batches"] = metrics.get("truncated_batches", 0) + 1
        retry_settings = batch_retry_settings(config, settings, "annotation")
        metrics["batch_retries"] = metrics.get("batch_retries", 0) + 1
        try:
            return invoke(retry_settings), {
                "reason": "span_batch_complete_after_retry",
                "chunk_index": chunk.chunk_index,
            }
        except IncompleteBatchError as retry_error:
            candidates = []
            seen = set()
            for error in (first_error, retry_error):
                partial = error.partial_result
                if not isinstance(partial, SpanCandidateBatch):
                    continue
                for candidate in partial.candidates:
                    normalized = re.sub(r"\s+", " ", candidate.text_span).strip()
                    if normalized and normalized not in seen:
                        seen.add(normalized)
                        candidates.append(candidate)
            if candidates:
                metrics["partial_batch_recoveries"] = metrics.get("partial_batch_recoveries", 0) + 1
                return SpanCandidateBatch(candidates=candidates), {
                    "reason": "span_batch_partially_recovered",
                    "chunk_index": chunk.chunk_index,
                    "recovered_candidates": len(candidates),
                    "coverage_complete": False,
                }
            raise retry_error


def run_single_document(config: Dict[str, Any], input_path: str, document_type: str) -> DocumentRunResult:
    assert_public_schema_contract()
    config.setdefault("input", {})
    config.setdefault("output", {})
    config.setdefault("llm", {})
    config.setdefault("annotation", {})
    config.setdefault("parser", {})
    config.setdefault("logging", {})
    config.setdefault("vision", {})

    if not config["llm"].get("api_url"):
        raise ValueError("Missing llm.api_url in config.")
    if not config["llm"].get("model"):
        raise ValueError("Missing llm.model in config.")
    if document_type not in {"sop", "guideline"}:
        raise ValueError("document_type must be manually specified as either 'sop' or 'guideline'")

    ann_cfg = config.get("annotation", {})
    parser_cfg = config.get("parser", {})
    log_cfg = config.get("logging", {})
    output_cfg = config.get("output", {})
    evidence_mode = output_cfg.get("annotation_evidence_mode", "bounded_self_contained")
    if evidence_mode not in {"direct_only", "bounded_self_contained"}:
        raise ValueError(
            "output.annotation_evidence_mode must be 'bounded_self_contained' "
            "(or legacy alias 'direct_only'); full tracking belongs in the audit sidecar"
        )
    if evidence_mode == "direct_only":
        logging.info(
            "Treating legacy output.annotation_evidence_mode='direct_only' as "
            "'bounded_self_contained' for backward-compatible configuration."
        )

    raw_sections = load_raw_sections(input_path, document_type, parser_cfg)
    document_aliases = extract_document_aliases(raw_sections)
    # Internal-only runtime context. It is never serialized into an annotation.
    config["_document_aliases"] = document_aliases

    logging.info("Input: %s", input_path)
    logging.info("Document type: %s", document_type)

    min_chars = int(ann_cfg.get("min_section_chars", 30))
    max_chunk_chars = ann_cfg.get("max_chunk_chars")
    max_chunk_chars = int(max_chunk_chars) if max_chunk_chars else None
    overlap_chars = int(ann_cfg.get("chunk_overlap_chars", 400))
    max_spans = int(ann_cfg.get("max_spans_per_chunk", 12))
    rule_expansion_max_chars = int(ann_cfg.get("rule_expansion_max_chars", 2400))
    canonical_preview_chars = int(log_cfg.get("log_canonical_preview_chars", 800))

    final_annotations: List[FinalAnnotation] = []
    rejected: List[Dict[str, Any]] = []

    seen_spans = {source_identity(record) for record in final_annotations}
    rec_counter = len(final_annotations) + 1

    # Standalone Isolated Tracker for this execution thread run instance
    metrics: Dict[str, int] = {
        "text_spans_processed": 0,
        "primary_joint_calls": 0,
        "repair_calls": 0,
        "parsing_failures": 0,
        "semantic_validation_failures": 0,
        "unresolved_semantic_issues": 0,
        "final_unresolved_annotations": 0,
        "final_semantic_issues": 0,
        "joint_empty_batches": 0,
        "legacy_fallbacks": 0,
        "truncated_batches": 0,
        "batch_retries": 0,
        "batch_split_recoveries": 0,
        "partial_batch_recoveries": 0,
        "semantic_coverage_retries": 0,
        "zero_span_structured_fallback_chunks": 0,
        "zero_span_structured_fallback_units": 0,
        "visual_evidence_units": 0,
        "visual_unresolved_units": 0,
        "visual_units_linked_to_text": 0,
    }

    for section_index, raw_section in enumerate(raw_sections, start=1):
        section = build_canonical_section(raw_section)
        canonical_chars = len(section.text)
        logging.info("Section %r: %d chars, %d items", section.section, canonical_chars, len(section.items))

        skip_reason = should_skip_section(section.section, ann_cfg)
        if skip_reason:
            rejected.append(
                {
                    "section": section.section,
                    "reason": skip_reason,
                    "canonical_chars": canonical_chars,
                    "canonical_preview": section.text[:canonical_preview_chars],
                }
            )
            continue

        if canonical_chars < min_chars:
            rejected.append(
                {
                    "section": section.section,
                    "reason": "section_too_short",
                    "canonical_chars": canonical_chars,
                    "canonical_preview": section.text[:canonical_preview_chars],
                }
            )
            continue

        chunks = list(iter_chunks(section, max_chunk_chars, overlap_chars))
        for chunk in chunks:
            try:
                batch, batch_diagnostic = call_span_candidate_batch(
                    config,
                    chunk,
                    max_spans,
                    metrics,
                )
                if batch_diagnostic and not batch_diagnostic.get("coverage_complete", True):
                    rejected.append(
                        {
                            "section": section.section,
                            **batch_diagnostic,
                            "chunk_preview": chunk.text[:canonical_preview_chars],
                        }
                    )
            except (ValidationError, json.JSONDecodeError, ValueError) as validation_err:
                metrics["parsing_failures"] += 1
                logging.error("Tolerated schema parsing anomaly on section %r chunk %d. Skipping chunk.", section.section, chunk.chunk_index)
                rejected.append(
                    {
                        "section": section.section,
                        "chunk_index": chunk.chunk_index,
                        "reason": "chunk_span_generation_schema_validation_failure",
                        "error_details": str(validation_err),
                        "chunk_preview": chunk.text[:canonical_preview_chars]
                    }
                )
                continue

            logging.info(
                "Section %r chunk %d: span candidates = %d",
                section.section,
                chunk.chunk_index,
                len(batch.candidates),
            )

            span_targets: List[Tuple[int, int]] = []
            expand_span_targets = True
            if batch.candidates:
                for candidate in batch.candidates:
                    local_offsets = find_span_offsets(candidate.text_span, chunk.text)
                    if local_offsets is None:
                        rejected.append(
                            {
                                "section": section.section,
                                "chunk_index": chunk.chunk_index,
                                "reason": "span_not_aligned_to_chunk",
                                "candidate": model_dump_jsonable(candidate),
                                "chunk_preview": chunk.text[:canonical_preview_chars],
                            }
                        )
                        continue
                    span_targets.append(
                        (
                            chunk.start + local_offsets[0],
                            chunk.start + local_offsets[1],
                        )
                    )
            else:
                span_targets = structured_zero_span_fallback_offsets(section, chunk)
                if not span_targets:
                    rejected.append(
                        {
                            "section": section.section,
                            "chunk_index": chunk.chunk_index,
                            "reason": "llm_returned_zero_spans",
                            "chunk_preview": chunk.text[:canonical_preview_chars],
                        }
                    )
                    continue

                metrics["zero_span_structured_fallback_chunks"] += 1
                metrics["zero_span_structured_fallback_units"] += len(span_targets)
                # These targets already are exact parser-defined rule units.
                # Expanding them again can merge sibling list items/table rows,
                # causing duplicated annotations and loss of item-level meaning.
                expand_span_targets = False
                logging.warning(
                    "Section %r chunk %d: LLM returned zero spans; "
                    "processing %d parser-labelled list/table units.",
                    section.section,
                    chunk.chunk_index,
                    len(span_targets),
                )

            for global_start, global_end in span_targets:
                if expand_span_targets:
                    global_start, global_end = expand_to_rule_unit(
                        section,
                        global_start,
                        global_end,
                        max_chars=rule_expansion_max_chars,
                    )
                key = span_identity(section, global_start, global_end)
                if key in seen_spans:
                    continue
                seen_spans.add(key)

                try:
                    metrics["text_spans_processed"] += 1
                    finals = build_final_annotations(
                        section,
                        global_start,
                        global_end,
                        rec_counter,
                        config,
                        metrics=metrics,
                    )
                    final_annotations.extend(finals)
                    rec_counter += len(finals)
                except (ValidationError, json.JSONDecodeError, ValueError) as parsing_err:
                    metrics["parsing_failures"] += 1
                    logging.error("Tolerated schema parsing anomaly during field extraction for candidate span.")
                    rejected.append(
                        {
                            "section": section.section,
                            "chunk_index": chunk.chunk_index,
                            "reason": "span_field_extraction_schema_validation_failure",
                            "failed_target_span": section.text[global_start:global_end],
                            "error_details": str(parsing_err)
                        }
                    )
                    continue

    logging.info("Text annotation metrics: %s", metrics)
    text_annotations = final_annotations
    image_annotations: List[FinalAnnotation] = []
    visual_coverage: List[VisualEvidenceCoverage] = []

    if config.get("vision", {}).get("enabled", False):
        input_suffix = Path(input_path).suffix.lower()
        if input_suffix != ".json":
            logging.warning("Vision stage requires Docling JSON input; skipping for %s", input_path)
        else:
            with open(input_path, "r", encoding="utf-8") as f:
                docling_json = json.load(f)

            try:
                image_annotations, visual_rejected, visual_coverage = annotate_visuals(
                    config=config,
                    docling_json=docling_json,
                    input_path=input_path,
                    document_type=document_type,
                    start_rec_number=len(text_annotations) + 1,
                )
                rejected.extend(visual_rejected)
            except (ValidationError, json.JSONDecodeError, ValueError) as vision_err:
                metrics["parsing_failures"] += 1
                logging.error("Tolerated schema parsing anomaly during multi-modal batch vision extraction.")
                rejected.append(
                    {
                        "reason": "visual_batch_stage_schema_validation_failure",
                        "error_details": str(vision_err)
                    }
                )

    final_annotations = merge_annotations(
        text_annotations,
        image_annotations,
        visual_coverage=visual_coverage,
    )
    final_validation = [
        revalidate_final_annotation(record)
        for record in final_annotations
    ]
    metrics["final_unresolved_annotations"] = sum(
        1 for issues in final_validation if issues
    )
    metrics["final_semantic_issues"] = sum(
        len(issues) for issues in final_validation
    )
    metrics["visual_evidence_units"] = len(visual_coverage)
    metrics["visual_unresolved_units"] = sum(
        1 for item in visual_coverage if item.status == "unresolved"
    )
    metrics["visual_units_linked_to_text"] = sum(
        1 for item in visual_coverage if item.status == "linked_to_existing"
    )
    logging.info("Final merged annotations: %d", len(final_annotations))

    # Each summary is generated in the same LLM response as its annotation and
    # has already been preserved in display.summary by the draft converters.
    attach_annotation_display(final_annotations)

    # Build the audit sidecar, then strip tracking entries from the
    # doctor/RAG-facing annotations. The existing rec_... id is the join key.
    evidence_output = build_audit_sidecar_and_compact_annotations(
        final_annotations,
        visual_coverage,
        schema_version=str(output_cfg.get("audit_schema_version", "annotation-audit-v1")),
        metrics=metrics,
        document_aliases=document_aliases,
    )

    # A single unresolved locator must not abort and erase an otherwise valid
    # multi-hour run. Keep the clinical record in the rejected sidecar so its
    # coordinates can be repaired manually, while accepting all traceable
    # records. The batch-wide assertion remains as a final invariant check.
    audit_annotations = evidence_output.get("annotations", {})
    final_annotations, coordinate_rejections = _partition_by_source_coordinates(
        final_annotations,
        audit_annotations if isinstance(audit_annotations, dict) else None,
    )
    if coordinate_rejections:
        rejected.extend(coordinate_rejections)
        metrics["coordinate_rejections"] = len(coordinate_rejections)
        logging.warning(
            "Quarantined %d annotation(s) with unresolved source coordinates: %s",
            len(coordinate_rejections),
            ", ".join(str(item.get("id")) for item in coordinate_rejections),
        )
        if isinstance(audit_annotations, dict):
            for item in coordinate_rejections:
                audit_annotations.pop(str(item.get("id")), None)
    else:
        metrics["coordinate_rejections"] = 0

    payload = output_payload(final_annotations, output_cfg.get("root_key"))
    rejected_payload = {"rejected": rejected}
    _write_recovery_checkpoint(
        output_cfg.get("recovery_checkpoint_path"),
        {
            "schema_version": "annotation-pipeline-recovery-v1",
            "annotations": payload,
            "evidence": evidence_output,
            "rejected": rejected_payload,
            "metrics": metrics,
        },
    )
    # Keep the strict invariant as defense in depth, but only after a complete
    # recovery payload exists on disk.
    _assert_non_null_source_coordinates(final_annotations)
    return DocumentRunResult(
        annotations=payload,
        evidence=evidence_output,
        rejected=rejected_payload,
        metrics=metrics,
    )


def count_rejected(result: DocumentRunResult) -> int:
    rejected = result.rejected.get("rejected", []) if isinstance(result.rejected, dict) else []
    return len(rejected) if isinstance(rejected, list) else 0

def inspect_sections(config: Dict[str, Any], document_type: str = "sop") -> None:
    input_path = config["input"]["input_path"]

    # Pass the explicit document_type directly into load_raw_sections
    raw_sections = load_raw_sections(input_path, document_type, config.get("parser", {}))

    for idx, raw_section in enumerate(raw_sections, start=1):
        section = build_canonical_section(raw_section)
        print(f"{idx:03d} | {len(section.text):5d} chars | {len(section.items):3d} items | {section.section}")
