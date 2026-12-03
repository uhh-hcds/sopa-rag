import logging
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Type

from pydantic import BaseModel, Field, ValidationError

from .config import batch_retry_settings, llm_settings
from .document_parser import clean_text
from .llm import IncompleteBatchError, call_llm_structured
from .prompts import (
    build_annotation_batch_messages,
    field_messages as legacy_field_messages,
    structured_text_context,
)
from .schemas import (
    AnnotationDisplay,
    AnnotationDraft,
    CandidateActions,
    CandidateContext,
    CandidateLogic,
    CandidateRecommendation,
    CandidateTiming,
    CanonicalSection,
    EvidenceSegment,
    FieldSupport,
    FinalAnnotation,
    LogicExpression,
    ModelT,
    SectionChunk,
    SemanticCoverage,
    SourceRecord,
    SpanCandidateBatch,
    TextItem,
    combine_logic_expressions,
    condition_expression,
    logic_expression_is_empty,
    logic_expression_key,
    logic_expression_values,
    model_dump_jsonable,
    model_validate,
    normalize_logic_expression,
)

USE_JOINT_ANNOTATION_EXTRACTION = True


class _AtomicAnnotationDraft(AnnotationDraft):
    summary: str = Field(
        ...,
        min_length=20,
        max_length=800,
        description=(
            "Vollständig deutsche klinische Kontextzusammenfassung dieser "
            "einzelnen Annotation für ärztliche Reviewer."
        ),
    )
    evidence_text: str = Field(
        "",
        description=(
            "Exakte direkte Teilphrase innerhalb der gemeinsamen Regelevidenz, "
            "die diese einzelne Aussage trägt. Der vollständige gemeinsame "
            "Kontext bleibt separat erhalten."
        ),
    )


class _AnnotationDraftBatch(BaseModel):
    """Internal LLM response wrapper; the persisted annotation schema is unchanged."""

    annotations: List[_AtomicAnnotationDraft] = Field(default_factory=list)
    coverage: SemanticCoverage = Field(default_factory=SemanticCoverage)


@dataclass(frozen=True)
class SemanticIssue:
    code: str
    message: str
    severity: int = 2
    annotation_index: Optional[int] = None

    def prompt_text(self) -> str:
        location = (
            f"annotation[{self.annotation_index}]"
            if self.annotation_index is not None
            else "batch"
        )
        return f"{location} | {self.code} | {self.message}"


@dataclass
class AnnotationBatchCallResult:
    batch: _AnnotationDraftBatch
    issues: List[SemanticIssue]
    diagnostics: List[Dict[str, Any]]


def iter_chunks(
    section: CanonicalSection,
    max_chars: Optional[int],
    overlap_chars: int,
) -> Iterable[SectionChunk]:
    """Yield chunks aligned to parsed paragraphs/list items whenever possible."""
    text_len = len(section.text)
    if not max_chars or text_len <= max_chars:
        yield SectionChunk(section=section, chunk_index=1, start=0, end=text_len, text=section.text)
        return

    positioned_items = [
        item for item in section.items
        if item.start is not None and item.end is not None and item.text.strip()
    ]
    if not positioned_items:
        yield SectionChunk(section=section, chunk_index=1, start=0, end=text_len, text=section.text)
        return

    start_index = 0
    minimum_end_index = 0
    chunk_index = 1
    while start_index < len(positioned_items):
        start = positioned_items[start_index].start
        assert start is not None
        end_index = max(start_index, minimum_end_index)
        end = positioned_items[end_index].end
        assert end is not None

        while end_index + 1 < len(positioned_items):
            candidate_end = positioned_items[end_index + 1].end
            assert candidate_end is not None
            if candidate_end - start > max_chars:
                break
            end_index += 1
            end = candidate_end

        yield SectionChunk(
            section=section,
            chunk_index=chunk_index,
            start=start,
            end=end,
            text=section.text[start:end],
        )
        chunk_index += 1

        if end_index >= len(positioned_items) - 1:
            break

        minimum_end_index = end_index + 1
        overlap_start = max(start + 1, end - max(0, overlap_chars))
        next_index = end_index + 1
        for index in range(start_index + 1, end_index + 1):
            item_end = positioned_items[index].end
            if item_end is not None and item_end > overlap_start:
                next_index = index
                break
        start_index = max(start_index + 1, next_index)


def find_span_offsets(span: str, text: str) -> Optional[Tuple[int, int]]:
    span = clean_text(span)
    if not span:
        return None

    exact = text.find(span)
    if exact != -1:
        return exact, exact + len(span)

    tokens = [re.escape(t) for t in re.split(r"\s+", span) if t]
    if not tokens:
        return None

    pattern = r"\s+".join(tokens)
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if match:
        return match.start(), match.end()

    # Native PDF text commonly contains decomposed Unicode (for example
    # ``Ko\u0308rper``), while an LLM returns the canonically equivalent NFC form
    # (``Körper``).  Match both strings in NFD, where they have the same code
    # points, and map the result back to offsets in the original source text.
    # Returning original-text offsets is essential because TextItem boundaries
    # and PDF bboxes are indexed against ``text``, not the normalized view.
    normalized_text_parts: List[str] = []
    normalized_to_original: List[int] = []
    for original_index, character in enumerate(text):
        normalized_character = unicodedata.normalize("NFD", character)
        normalized_text_parts.append(normalized_character)
        normalized_to_original.extend(
            [original_index] * len(normalized_character)
        )
    normalized_text = "".join(normalized_text_parts)
    normalized_span = unicodedata.normalize("NFD", span)

    normalized_exact = normalized_text.find(normalized_span)
    normalized_match: Optional[re.Match[str]] = None
    if normalized_exact == -1:
        normalized_tokens = [
            re.escape(token)
            for token in re.split(r"\s+", normalized_span)
            if token
        ]
        if normalized_tokens:
            normalized_match = re.search(
                r"\s+".join(normalized_tokens),
                normalized_text,
                flags=re.IGNORECASE,
            )

    if normalized_exact != -1:
        normalized_start = normalized_exact
        normalized_end = normalized_exact + len(normalized_span)
    elif normalized_match is not None:
        normalized_start = normalized_match.start()
        normalized_end = normalized_match.end()
    else:
        return None

    if normalized_end <= normalized_start or not normalized_to_original:
        return None
    return (
        normalized_to_original[normalized_start],
        normalized_to_original[normalized_end - 1] + 1,
    )


CONNECTED_ITEM_START_RE = re.compile(
    r"^(?:dabei|hierbei|dies(?:e|er|es)?|davon|dafür|anschließend|danach|"
    r"in\s+diesem\s+fall|daher|deshalb|somit|folglich|bis\b|außer\b)",
    re.IGNORECASE,
)


def expand_to_rule_unit(
    section: CanonicalSection,
    start: int,
    end: int,
    max_chars: int = 2400,
) -> Tuple[int, int]:
    """Expand a candidate to complete parsed items and directly connected items."""
    positioned_items = [
        item for item in section.items
        if item.start is not None and item.end is not None and item.text.strip()
    ]
    overlapping = [
        index
        for index, item in enumerate(positioned_items)
        if item.end > start and item.start < end  # type: ignore[operator]
    ]
    if not overlapping:
        return start, end

    first = overlapping[0]
    last = overlapping[-1]

    def expanded_size(candidate_first: int, candidate_last: int) -> int:
        left = positioned_items[candidate_first].start
        right = positioned_items[candidate_last].end
        assert left is not None and right is not None
        return right - left

    # Structural scope is stronger than punctuation adjacency. A list
    # introduction and all of its children, or a table header and its rows,
    # remain one coherent rule unit so the model can create focused sibling
    # annotations without losing inherited scope.
    active_scopes = {
        positioned_items[index].scope_id
        for index in overlapping
        if positioned_items[index].scope_id
    }
    if active_scopes:
        scoped_indices = [
            index
            for index, item in enumerate(positioned_items)
            if item.scope_id in active_scopes
        ]
        if scoped_indices:
            candidate_first = min(first, min(scoped_indices))
            candidate_last = max(last, max(scoped_indices))
            if expanded_size(candidate_first, candidate_last) <= max_chars:
                first, last = candidate_first, candidate_last

    while first > 0:
        previous_text = positioned_items[first - 1].text.strip()
        current_text = positioned_items[first].text.strip()
        connected = previous_text.endswith(":") or bool(CONNECTED_ITEM_START_RE.match(current_text))
        if not connected or expanded_size(first - 1, last) > max_chars:
            break
        first -= 1

    while last + 1 < len(positioned_items):
        current_text = positioned_items[last].text.strip()
        following_text = positioned_items[last + 1].text.strip()
        connected = current_text.endswith(":") or bool(CONNECTED_ITEM_START_RE.match(following_text))
        if not connected or expanded_size(first, last + 1) > max_chars:
            break
        last += 1

    expanded_start = positioned_items[first].start
    expanded_end = positioned_items[last].end
    assert expanded_start is not None and expanded_end is not None
    return expanded_start, expanded_end


def evidence_for_offsets(items: List[TextItem], start: int, end: int) -> List[Dict[str, Any]]:
    evidence = []
    for item in items:
        if item.start is None or item.end is None:
            continue
        if item.end <= start or item.start >= end:
            continue
        evidence.append(
            {
                "kind": "text",
                "segment_id": f"text:{item.start}:{item.end}",
                "page": item.page,
                "bbox": item.bbox,
                "canonical_offsets": [item.start, item.end],
                "canonical_text": item.text,
                "structure": {
                    "item_id": item.item_id,
                    "kind": item.kind,
                    "blob_index": item.blob_index,
                    "table_id": item.table_id,
                    "row_index": item.row_index,
                    "column_index": item.column_index,
                    "row_header": item.row_header,
                    "column_headers": list(item.column_headers),
                    "list_id": item.list_id,
                    "list_level": item.list_level,
                    "parent_id": item.parent_id,
                    "scope_id": item.scope_id,
                    "section_path": list(item.section_path),
                    "related_item_ids": list(item.related_item_ids),
                    "raw_text": item.raw_text,
                    "normalization_source": item.normalization_source,
                    "normalization_similarity": item.normalization_similarity,
                },
            }
        )
    return evidence


def should_skip_section(section_title: str, ann_cfg: Dict[str, Any]) -> Optional[str]:
    if ann_cfg.get("skip_numeric_section_titles", True) and re.fullmatch(r"\d{5,}", section_title.strip()):
        return "numeric_section_title"

    skip_pattern = ann_cfg.get("skip_section_title_regex")
    if skip_pattern and re.search(str(skip_pattern), section_title):
        return "section_title_skip_regex"
    return None

def field_messages(
    field_name: str,
    section: CanonicalSection,
    start: int,
    end: int,
    context_limit: int = 700,
) -> List[Dict[str, str]]:
    return legacy_field_messages(field_name, section, start, end, context_limit=context_limit)


def default_recommendation(config: Dict[str, Any]) -> CandidateRecommendation:
    data = config.get("annotation", {}).get("default_recommendation", {})
    try:
        return model_validate(CandidateRecommendation, data)
    except ValidationError:
        return CandidateRecommendation()


def call_field_extractor(
    field_name: str,
    response_model: Type[ModelT],
    config: Dict[str, Any],
    section: CanonicalSection,
    start: int,
    end: int,
) -> Optional[ModelT]:
    context_limit = int(config.get("annotation", {}).get("supporting_context_chars", 700))
    return call_llm_structured(
        messages=field_messages(
            field_name,
            section,
            start,
            end,
            context_limit=context_limit,
        ),
        response_model=response_model,
        schema_name=response_model.__name__,
        **llm_settings(config),
    )


DOSE_RE = re.compile(
    r"(?<!\w)\d+(?:[,.]\d+)?\s*(?:mg|g|µg|ug|ml|mL|%)(?!\w)",
    re.IGNORECASE,
)
ROUTE_RE = re.compile(
    r"(?<!\w)(?:i\.\s*v\.|intravenös\w*|per\s+os|oral\w*|"
    r"epidural\w*|intramuskulär\w*|subkutan\w*|inhalativ\w*)(?!\w)",
    re.IGNORECASE,
)
TIMING_RE = re.compile(
    r"\b(?:vor|nach|während|bis|seit|innerhalb|unmittelbar|"
    r"Minuten?|Min\.|Stunden?|Tage?|"
    r"präoperativ\w*|preoperativ\w*|perioperativ\w*|"
    r"intraoperativ\w*|postoperativ\w*|präanästhesiologisch\w*)\b",
    re.IGNORECASE,
)
FREQUENCY_RE = re.compile(
    r"\b(?:regelmäßig\w*|erneut|täglich\w*|stündlich\w*|"
    r"(?:ein|zwei|drei|vier)mal\s+täglich)\b",
    re.IGNORECASE,
)
DURATION_THRESHOLD_RE = re.compile(
    r"\b(?:OP-?Dauer|Dauer)\b[^\n]{0,30}(?:[<>]=?|=)\s*\d+"
    r"[^\n]{0,20}\b(?:Minuten?|Stunden?)\b",
    re.IGNORECASE,
)
ACTION_CUE_RE = re.compile(
    r"\b(?:muss|müssen|soll|sollen|sollte|sollten|kann|können|darf|dürfen|"
    r"durchführen|durchgeführt|verabreichen|verabreicht|geben|gegeben|"
    r"fortführen|fortgeführt|anpassen|angepasst|reduzieren|reduziert|"
    r"beenden|beendet|vermeiden|vermieden|erwägen|erwogen|überwachen|"
    r"kontrollieren|kontrolliert|dokumentieren|dokumentiert|aufklären|"
    r"sicherstellen|beginnen|anschließen|einleiten|einzuleiten|"
    r"vorstellen|überweisen|applizieren|appliziert)\b|"
    r"\b(?:ist|sind|hat|haben)\b[^\n.;:]{0,80}\bzu\b",
    re.IGNORECASE,
)
IMPLICIT_SOP_ACTION_RE = re.compile(
    r"\b(?:SpO2|EKG|NIBD|Blutgasanalyse|Vitalparameter|Monitoring|"
    r"Seitenlage|Lagerung|Aufklärung|Dokumentation|Sicherstellung|"
    r"Bestimmung|Aushändigung|Beibehaltung|Fortführung|Überprüfung)\b",
    re.IGNORECASE,
)
NO_ACTION_RE = re.compile(
    r"\b(?:nicht|keine|kein)\b[^\n.;:]{0,90}\b(?:erforderlich|notwendig|"
    r"indiziert|angezeigt|bedarf|benötigt)\b|\bkann\s+entfallen\b",
    re.IGNORECASE,
)
DIRECT_PROHIBITION_RE = re.compile(
    r"\b(?:(?:darf|d\u00fcrfen|soll|sollen)\b[^\n.;:]{0,80}\bnicht|"
    r"nicht\s+verabreichen|nicht\s+anwenden|"
    r"kontraindiziert|verboten|unzul\u00e4ssig|zu\s+vermeiden|"
    r"(?:muss|m\u00fcssen|sollte|sollten)\s+vermieden\s+werden|"
    r"vermeiden\s+Sie|must\s+not|shall\s+not|should\s+not|"
    r"do\s+not\s+(?:give|administer|use)|contraindicated|prohibited|"
    r"forbidden|(?:must|should)\s+be\s+avoided)\b",
    re.IGNORECASE,
)
PREVENTION_PURPOSE_RE = re.compile(
    r"\bum\b[^\n.;:]{0,240}?\bzu\s+vermeiden\b|"
    r"\b(?:in\s+order\s+)?to\s+(?:avoid|prevent)\b[^\n,.;:]{0,240}",
    re.IGNORECASE,
)


def has_prohibition_signal(value: str) -> bool:
    """Distinguish prohibited actions from explanatory prevention goals.

    A phrase such as ``um eine Krise zu vermeiden`` explains why a positive
    action is required; it does not prohibit the crisis or the following
    action.  Purpose spans are removed clause by clause before direct
    prohibition cues are evaluated.  If the same clause also contains an
    actual prohibition (for example ``...; Arznei X darf nicht gegeben
    werden``), the remaining direct cue is still detected.
    """
    cleaned = clean_text(value)
    if not cleaned:
        return False
    without_prevention_goals = PREVENTION_PURPOSE_RE.sub(" ", cleaned)
    return bool(DIRECT_PROHIBITION_RE.search(without_prevention_goals))
CONDITIONAL_CUE_RE = re.compile(
    r"\b(?:wenn|falls|sofern|sobald|je\s+nach|im\s+Fall|bei\s+fehlend\w*|"
    r"bei\s+Vorliegen|bei\s+(?!(?:Aufnahme|Entlassung|Operation|OP|Beginn|"
    r"Ende|Einleitung|Intubation|Extubation|Narkose)\b)\w+|ab\s+\d|"
    r"unter\s+der\s+Bedingung)\b|(?:[<>]=?|≥|≤)\s*\d",
    re.IGNORECASE,
)
EXECUTION_TRIGGER_RE = re.compile(
    r"\b(?:wenn|falls|sofern|sobald|je\s+nach|im\s+Fall|bei\s+fehlend\w*|"
    r"bei\s+Vorliegen|unter\s+der\s+Bedingung)\b",
    re.IGNORECASE,
)
LEADING_BEI_TRIGGER_RE = re.compile(
    r"^\s*bei\s+(?!(?:Aufnahme|Entlassung|Operation|OP|Beginn|Ende|Einleitung|"
    r"Intubation|Extubation|Narkose)\b).{1,120}?(?:[,;:]|\b(?:muss|müssen|soll|"
    r"sollen|sollte|sollten|geben|verabreichen|fortführen|anpassen|durchführen|"
    r"kontrollieren|überwachen)\b)",
    re.IGNORECASE | re.DOTALL,
)
STRUCTURAL_ACTION_RE = re.compile(
    r"\b(?:empfohlen\w*|Empfehlung|Dosierung(?:sintervall)?|"
    r"Therapieschema|Vorgehen|Durchführung)\b",
    re.IGNORECASE,
)
FREQUENCY_SIGNAL_RE = re.compile(
    r"\b(?:alle\s+\d|Intervall|Dosierungsintervall|regelmäßig\w*|täglich\w*|"
    r"stündlich\w*|(?:ein|zwei|drei|vier)mal|\d+\s*[x×]\s*(?:/|pro))\b",
    re.IGNORECASE,
)
DURATION_PROPERTY_RE = re.compile(
    r"\b(?:Wirkdauer|Wirkeintritt|Halbwertszeit|Eliminationshalbwertszeit)\b",
    re.IGNORECASE,
)
PREFERENCE_CUE_RE = re.compile(
    r"\b(?:wenn\s+möglich|möglichst|nach\s+Möglichkeit)\b",
    re.IGNORECASE,
)
STOP_CUE_RE = re.compile(
    r"\b(?:bis\s+zur|bis\s+zum|bis\s+zu|solange|außer|es\s+sei\s+denn)\b",
    re.IGNORECASE,
)
TEMPORAL_PROCEDURE_RE = re.compile(
    r"^(?:(?:prä|pre|peri|intra|post)operativ\w*"
    r"(?:\s+(?:Phase|Zeitraum|Zeitpunkt|Versorgung))?|"
    r"(?:bei|vor|zur|nach)\s+(?:Aufnahme|Entlassung|Operation|OP)|"
    r"Entlassung)$",
    re.IGNORECASE,
)
TEMPORAL_CONTEXT_VALUE_RE = re.compile(
    r"^(?:(?:im|während)\s+)?"
    r"(?:(?:prä|pre|peri|intra|post)operativ\w*|ambulant\w*)"
    r"(?:\s+(?:und|oder)\s+(?:(?:prä|pre|peri|intra|post)operativ\w*|ambulant\w*))*"
    r"(?:\s+(?:Phase|Zeitraum|Zeitpunkt|Verlauf|Versorgung|Setting))?$",
    re.IGNORECASE,
)
ACTION_LIKE_PROCEDURE_RE = re.compile(
    r"\b(?:Hydrocortison|Kortikosteroid|Medikament\w*)\w*"
    r"(?:gabe|substitution|einleitung|anpassung|fortführung)\b|"
    r"\b(?:Gabe|Substitution|Dosisanpassung|Medikamentenfortführung)\b",
    re.IGNORECASE,
)
GENERIC_DRUG_VALUE_RE = re.compile(
    r"^(?:(?:normale|übliche|reguläre)\s+)?(?:Tages)?dosis(?:anpassung)?$|"
    r"^(?:Medikation|Therapie|Regime|Substitution|Gabe|Bolus(?:gabe)?|"
    r"Single\s*Shot|Perfusor(?:therapie)?|Dauerinfusion|Infusionsschema|"
    r"Therapieschema|Dosierungsschema)$",
    re.IGNORECASE,
)
LONG_NAME_ABBREVIATION_RE = re.compile(
    r"\b([A-ZÄÖÜ][A-Za-zÄÖÜäöüß-]{4,})\s*\(([A-ZÄÖÜ]{2,8})\)",
)

ACTIONABLE_TYPES = {
    "medication", "procedure", "diagnostic", "monitoring", "referral",
    "documentation", "triage", "supportive_care",
}
ACTION_FIELD_NAMES = (
    "drugs", "doses", "routes", "durations", "frequencies", "procedures",
    "monitoring", "instruments", "preparation_steps", "other_actions",
)
CONTEXT_FIELD_NAMES = (
    "subjects", "procedure", "patient_population", "conditions",
    "diagnostic_criteria", "thresholds", "exclusions",
)

RELATIVE_DOSE_RE = re.compile(
    r"\b(?:\d+(?:[,.]\d+)?\s*[- ]?fach\w*|(?:doppelte|halbe|reduzierte|"
    r"erhöhte|normale|übliche)\s+(?:Tages)?dosis)\b",
    re.IGNORECASE,
)
REGIMEN_VALUE_RE = re.compile(
    r"\b(?:single\s*shot|perfusor(?:therapie)?|bolus(?:gabe)?|"
    r"dauerinfusion|infusionsschema|therapieschema|dosierungsschema)\b",
    re.IGNORECASE,
)
POSITIVE_ACTION_CUE_RE = re.compile(
    r"\b(?:zusätzlich\w*|extra|erneut|fortführen|beibehalten|geben|Gabe|"
    r"verabreichen|applizieren|beginnen|einleiten|durchführen|bestimmen|"
    r"aushändigen|überprüf\w*|überwach\w*|kontrollier\w*|"
    r"reduzier\w*|erhöh\w*|anpass\w*|dokumentier\w*|untersuch\w*|"
    r"test\w*|sicherstellen|administer\w*|give|continue|repeat|perform|"
    r"monitor\w*|document\w*|increase|reduce|adjust|ensure)\b",
    re.IGNORECASE,
)
ANAPHORIC_MEDICATION_ACTION_RE = re.compile(
    r"\b(?:Dosis|Tagesdosis|Dosierung|Medikation|Therapie|Regime|Substitution|"
    r"Gabe)\b.{0,100}\b(?:reduzier\w*|erhöh\w*|anpass\w*|fortführ\w*|"
    r"beibehalt\w*|verzöger\w*|geb\w*|verabreich\w*)\b|"
    r"\b(?:reduzier\w*|erhöh\w*|anpass\w*|fortführ\w*|beibehalt\w*|"
    r"verzöger\w*)\b.{0,100}\b(?:Dosis|Medikation|Therapie|Substitution|Gabe)\b",
    re.IGNORECASE,
)
NON_TIMING_CONTEXT_RE = re.compile(
    r"\b(?:prä|pre|peri|intra|post)operativ\w*\s+"
    r"(?:Komplikation\w*|Verlauf\w*|Risiko\w*|Patient\w*)\b",
    re.IGNORECASE,
)
BOOLEAN_OR_RE = re.compile(
    r"\b(?:oder|or|and\s*/\s*or|entweder)\b|\bbzw\.",
    re.IGNORECASE,
)
NEGATIVE_BRANCH_RE = re.compile(
    r"(?:->|→)\s*(?:nein|no|false)\b",
    re.IGNORECASE,
)
ACTION_THEN_CONDITION_RE = re.compile(
    r"^(?P<action>.+?)\s+(?:wenn|falls|sofern|when|if|provided\s+that)\s+"
    r"(?P<condition>.+)$",
    re.IGNORECASE,
)
CONDITION_THEN_ACTION_RE = re.compile(
    r"^(?:wenn|falls|sofern|when|if|provided\s+that)\s+"
    r"(?P<condition>.+?)[,:;]\s*(?P<action>.+)$",
    re.IGNORECASE,
)


def _dedupe_values(values: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen: Set[str] = set()
    for value in values:
        cleaned = clean_text(value)
        normalized = normalize_semantic_text(cleaned)
        if cleaned and normalized not in seen:
            seen.add(normalized)
            result.append(cleaned)
    return result


def _filter_logic_expression(
    expression: LogicExpression,
    removed_values: Set[str],
    *,
    empty_operator: str,
) -> LogicExpression:
    """Remove selected leaves while preserving the remaining Boolean tree."""
    expression = normalize_logic_expression(
        expression,
        empty_operator="any_of" if empty_operator == "any_of" else "all_of",
    )
    if expression.operator == "condition":
        if normalize_semantic_text(expression.value) in removed_values:
            return LogicExpression(operator=empty_operator)
        return expression
    retained = [
        _filter_logic_expression(
            operand,
            removed_values,
            empty_operator="all_of",
        )
        for operand in expression.operands
    ]
    retained = [
        operand for operand in retained if not logic_expression_is_empty(operand)
    ]
    return normalize_logic_expression(
        LogicExpression(operator=expression.operator, operands=retained),
        empty_operator="any_of" if empty_operator == "any_of" else "all_of",
    )


def valid_value_for_field(field_path: str, value: str) -> bool:
    """Conservative type check used before validation and during fusion."""
    cleaned = clean_text(value)
    if not cleaned:
        return False
    if field_path == "actions.drugs":
        return GENERIC_DRUG_VALUE_RE.fullmatch(cleaned) is None
    if field_path == "actions.doses":
        return bool(DOSE_RE.search(cleaned) or RELATIVE_DOSE_RE.search(cleaned))
    return True


def _clone_draft(draft: Any) -> Any:
    return model_validate(type(draft), model_dump_jsonable(draft))


def _draft_focus_text(draft: Any, fallback: str = "") -> str:
    return clean_text(getattr(draft, "evidence_text", "")) or clean_text(fallback)


def _normalization_event(
    draft: Any,
    operations: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "kind": "deterministic_normalization",
        "annotation_focus": _draft_focus_text(draft),
        "operations": list(operations),
    }


def _infer_action_type(draft: Any) -> str:
    actions = draft.actions
    if actions.drugs or actions.doses or actions.routes or actions.frequencies:
        return "medication"
    if actions.monitoring:
        return "monitoring"
    if actions.procedures or actions.preparation_steps:
        return "procedure"
    if actions.other_actions:
        return "other"
    return "other"


def _focus_clauses(value: str) -> List[str]:
    return [
        clean_text(part)
        for part in re.split(r"\s*(?:->|→)\s*|(?<=[.!?;:])\s+|\n+", value)
        if clean_text(part)
    ]


def _explicit_condition_in_action_clause(clause: str) -> str:
    """Return an explicit condition grammatically bound to one action clause."""
    cleaned = clean_text(clause).strip(" .;:")
    if not cleaned:
        return ""
    for pattern in (CONDITION_THEN_ACTION_RE, ACTION_THEN_CONDITION_RE):
        match = pattern.match(cleaned)
        if not match:
            continue
        condition = clean_text(match.group("condition")).strip(" .;:")
        action = clean_text(match.group("action")).strip(" .;:")
        if condition and action and POSITIVE_ACTION_CUE_RE.search(action):
            return condition
    return ""


def _remove_overlapping_logic_condition(
    expression: LogicExpression,
    condition: str,
    *,
    empty_operator: str,
) -> LogicExpression:
    """Remove leaves equivalent to a clause-local condition from a logic tree."""
    expression = normalize_logic_expression(
        expression,
        empty_operator="any_of" if empty_operator == "any_of" else "all_of",
    )
    if expression.operator == "condition":
        if _phrases_overlap(expression.value, condition):
            return LogicExpression(operator=empty_operator)
        return expression
    retained = [
        _remove_overlapping_logic_condition(
            operand,
            condition,
            empty_operator="all_of",
        )
        for operand in expression.operands
    ]
    retained = [
        operand for operand in retained if not logic_expression_is_empty(operand)
    ]
    return normalize_logic_expression(
        LogicExpression(operator=expression.operator, operands=retained),
        empty_operator="any_of" if empty_operator == "any_of" else "all_of",
    )


def _split_mixed_no_action_draft(draft: Any) -> Optional[List[Any]]:
    focus = _draft_focus_text(draft)
    clauses = _focus_clauses(focus)
    no_action_clauses = [clause for clause in clauses if NO_ACTION_RE.search(clause)]
    positive_clauses = [
        clause
        for clause in clauses
        if not NO_ACTION_RE.search(clause) and POSITIVE_ACTION_CUE_RE.search(clause)
    ]
    if not no_action_clauses or not positive_clauses:
        return None

    negative = _clone_draft(draft)
    positive = _clone_draft(draft)
    # The original narrative may describe both statements. Force the normal
    # annotation-repair call to regenerate one accurate summary per new atom.
    negative.summary = ""
    positive.summary = ""
    negative.recommendation.type = "no_action"
    if hasattr(negative, "evidence_text"):
        negative.evidence_text = no_action_clauses[0]
        positive.evidence_text = positive_clauses[-1]

    # Keep the negated target, but never let a positive procedure/dose remain
    # inside the no_action statement. The positive sibling retains all grounded
    # action fields and the same structural scope/conditions.
    negative.actions.doses = [
        value for value in negative.actions.doses if NO_ACTION_RE.search(value)
    ]
    negative.actions.routes = []
    negative.actions.durations = []
    negative.actions.frequencies = []
    negative.actions.procedures = []
    negative.actions.monitoring = []
    negative.actions.instruments = []
    negative.actions.preparation_steps = []
    negative.actions.other_actions = [
        value for value in negative.actions.other_actions if NO_ACTION_RE.search(value)
    ]

    positive.actions.other_actions = [
        value for value in positive.actions.other_actions if not NO_ACTION_RE.search(value)
    ]
    positive.actions.doses = [
        value for value in positive.actions.doses if not NO_ACTION_RE.search(value)
    ]

    # A condition written inside the positive action clause belongs only to
    # that sibling. It is an exception to the default no-action statement, not
    # a prerequisite for the no-action statement itself. This is intentionally
    # vocabulary-agnostic and relies only on explicit conditional grammar.
    positive_condition = _explicit_condition_in_action_clause(positive_clauses[-1])
    if positive_condition:
        negative.logic.if_ = _remove_overlapping_logic_condition(
            negative.logic.if_,
            positive_condition,
            empty_operator="all_of",
        )
        positive.logic.if_ = combine_logic_expressions(
            "all_of",
            [positive.logic.if_, condition_expression(positive_condition)],
        )
        negative.logic.unless = combine_logic_expressions(
            "any_of",
            [negative.logic.unless, condition_expression(positive_condition)],
        )

    positive.recommendation.type = _infer_action_type(positive)
    if positive.recommendation.strength == "unspecified":
        positive.recommendation.strength = (
            "conditional"
            if not logic_expression_is_empty(positive.logic.if_)
            else "should"
        )
    return [negative, positive]


def normalize_annotation_drafts(
    drafts: Sequence[Any],
    source_span: str = "",
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """Apply safe field relocations and mode splitting before validation."""
    normalized_drafts: List[Any] = []
    events: List[Dict[str, Any]] = []

    for original in drafts:
        draft = _clone_draft(original)
        operations: List[Dict[str, Any]] = []

        for field_name in CONTEXT_FIELD_NAMES:
            setattr(draft.context, field_name, _dedupe_values(getattr(draft.context, field_name)))
        for field_name in ACTION_FIELD_NAMES:
            setattr(draft.actions, field_name, _dedupe_values(getattr(draft.actions, field_name)))
        draft.timing = _dedupe_values(draft.timing)
        draft.logic.if_ = normalize_logic_expression(
            draft.logic.if_, empty_operator="all_of"
        )
        draft.logic.unless = normalize_logic_expression(
            draft.logic.unless, empty_operator="any_of"
        )

        retained_procedures: List[str] = []
        for value in draft.context.procedure:
            if (
                TEMPORAL_PROCEDURE_RE.fullmatch(value.strip())
                or TEMPORAL_CONTEXT_VALUE_RE.fullmatch(value.strip())
            ):
                draft.timing = _dedupe_values([*draft.timing, value])
                operations.append({
                    "code": "move_temporal_context_to_timing",
                    "value": value,
                    "from": "context.procedure",
                    "to": "timing",
                })
            else:
                retained_procedures.append(value)
        draft.context.procedure = retained_procedures

        retained_conditions: List[str] = []
        logic_to_remove: Set[str] = set()
        focus_for_placement = _draft_focus_text(draft, source_span)
        for condition in draft.context.conditions:
            overlapping_triggers = [
                trigger
                for trigger in logic_expression_values(draft.logic.if_)
                if _phrases_overlap(condition, trigger)
            ]
            population_scope = bool(
                re.search(r"(?i)\b(?:Patient(?:en|innen|:innen)?|Pat\.)\b", condition)
            )
            explicit_branch = bool(
                re.search(r"(?:->|→)|\b(?:wenn|falls|sofern|sobald)\b", focus_for_placement, re.IGNORECASE)
                or re.search(r"(?:[<>]=?|≥|≤)\s*\d", focus_for_placement)
            )
            if overlapping_triggers and population_scope and not explicit_branch:
                logic_to_remove.update(overlapping_triggers)
                retained_conditions.append(condition)
                operations.append({
                    "code": "keep_population_scope_out_of_logic",
                    "value": condition,
                    "kept_in": "context.conditions",
                    "removed_from": "logic.if",
                })
            elif overlapping_triggers:
                operations.append({
                    "code": "remove_condition_logic_duplicate",
                    "value": condition,
                    "from": "context.conditions",
                    "kept_in": "logic.if",
                })
            else:
                retained_conditions.append(condition)
        draft.context.conditions = retained_conditions
        if logic_to_remove:
            draft.logic.if_ = _filter_logic_expression(
                draft.logic.if_,
                {normalize_semantic_text(value) for value in logic_to_remove},
                empty_operator="all_of",
            )

        retained_doses: List[str] = []
        for value in draft.actions.doses:
            regimen_match = REGIMEN_VALUE_RE.search(value)
            numeric_dose_match = DOSE_RE.search(value)
            if regimen_match and numeric_dose_match:
                regimen = clean_text(regimen_match.group(0))
                dose = clean_text(numeric_dose_match.group(0))
                retained_doses.append(dose)
                draft.actions.procedures = _dedupe_values(
                    [*draft.actions.procedures, regimen]
                )
                operations.append({
                    "code": "split_regimen_and_numeric_dose",
                    "value": value,
                    "dose": dose,
                    "regimen": regimen,
                    "from": "actions.doses",
                    "to": ["actions.doses", "actions.procedures"],
                })
            elif valid_value_for_field("actions.doses", value):
                retained_doses.append(value)
            elif REGIMEN_VALUE_RE.search(value):
                draft.actions.procedures = _dedupe_values([*draft.actions.procedures, value])
                operations.append({
                    "code": "move_regimen_out_of_dose",
                    "value": value,
                    "from": "actions.doses",
                    "to": "actions.procedures",
                })
            elif NO_ACTION_RE.search(value):
                draft.actions.other_actions = _dedupe_values([*draft.actions.other_actions, value])
                operations.append({
                    "code": "move_negated_action_out_of_dose",
                    "value": value,
                    "from": "actions.doses",
                    "to": "actions.other_actions",
                })
            else:
                # Preservation first: retain ambiguous values and let validation
                # mark them unresolved instead of deleting source information.
                retained_doses.append(value)
        draft.actions.doses = retained_doses

        retained_drugs: List[str] = []
        for value in draft.actions.drugs:
            if valid_value_for_field("actions.drugs", value):
                retained_drugs.append(value)
            else:
                operations.append({
                    "code": "remove_generic_non_drug",
                    "value": value,
                    "from": "actions.drugs",
                })
        draft.actions.drugs = retained_drugs

        split = _split_mixed_no_action_draft(draft)
        if split:
            operations.append({
                "code": "split_mixed_no_action_and_positive_action",
                "outputs": [_draft_focus_text(item, source_span) for item in split],
            })
            for item in split:
                normalized_drafts.append(item)
                events.append(_normalization_event(item, operations))
        else:
            normalized_drafts.append(draft)
            if operations:
                events.append(_normalization_event(draft, operations))

    return dedupe_annotation_drafts(normalized_drafts), events


def has_execution_trigger(source_text: str) -> bool:
    return bool(
        EXECUTION_TRIGGER_RE.search(source_text)
        or LEADING_BEI_TRIGGER_RE.search(source_text)
    )


def has_timing_signal(source_span: str) -> bool:
    timing_text = NON_TIMING_CONTEXT_RE.sub("", source_span)
    if not TIMING_RE.search(timing_text):
        return False
    if DURATION_THRESHOLD_RE.search(timing_text) and not re.search(
        r"\b(?:vor|nach|während|bis|seit|innerhalb|präoperativ|preoperativ|"
        r"perioperativ|intraoperativ|postoperativ|präanästhesiologisch)\b",
        timing_text,
        re.IGNORECASE,
    ):
        return False
    return True


def normalize_semantic_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "").casefold()
    value = value.replace("ß", "ss")
    return re.sub(r"[^\w%µ<>≥≤]+", " ", value, flags=re.UNICODE).strip()


def _meaningful_tokens(value: str) -> List[str]:
    return [
        token for token in normalize_semantic_text(value).split()
        if len(token) >= 3 or token.isdigit() or token in {">", "<", ">=", "<="}
    ]


CRITICAL_SEMANTIC_TOKENS = {
    "alle", "nicht", "kein", "keine", "ohne", "mehr", "weniger",
    "vor", "nach", "während", "wahrend", "waehrend", "bis", "über", "uber", "ueber",
    "unter", "mindestens", "höchstens", "hochstens", "hoechstens", ">", "<", ">=", "<=", "≥", "≤",
}


def critical_semantics_supported(value: str, evidence_text: str) -> bool:
    value_tokens = set(_meaningful_tokens(value))
    evidence_tokens = set(_meaningful_tokens(evidence_text))
    critical = value_tokens & CRITICAL_SEMANTIC_TOKENS
    return critical.issubset(evidence_tokens)


def value_is_grounded(value: str, evidence_text: str) -> bool:
    normalized_value = normalize_semantic_text(value)
    normalized_evidence = normalize_semantic_text(evidence_text)
    if not normalized_value:
        return True
    if normalized_value in normalized_evidence and critical_semantics_supported(value, evidence_text):
        return True

    value_tokens = _meaningful_tokens(value)
    evidence_tokens = set(_meaningful_tokens(evidence_text))
    if not value_tokens or not evidence_tokens:
        return False

    matched = 0
    for token in value_tokens:
        if token in evidence_tokens:
            matched += 1
            continue
        if len(token) >= 6 and any(
            candidate.startswith(token[:6]) or token.startswith(candidate[:6])
            for candidate in evidence_tokens
            if len(candidate) >= 6
        ):
            matched += 1
    if matched / len(value_tokens) >= 0.8 and critical_semantics_supported(value, evidence_text):
        return True

    return (
        len(normalized_value) >= 10
        and critical_semantics_supported(value, evidence_text)
        and SequenceMatcher(None, normalized_value, normalized_evidence).ratio() >= 0.88
    )


def _validation_segments(
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]],
    focus_text: str,
) -> List[EvidenceSegment]:
    parsed: List[EvidenceSegment] = []
    for raw_segment in evidence_segments or []:
        try:
            parsed.append(model_validate(EvidenceSegment, raw_segment))
        except (ValidationError, ValueError, TypeError):
            continue

    if not parsed:
        parsed.append(
            EvidenceSegment(
                segment_id="rule:direct",
                text=source_span,
                role="shared_rule",
                relationship="rule_source",
                group_id="rule:legacy",
            )
        )
        if allowed_context:
            parsed.append(
                EvidenceSegment(
                    segment_id="context:legacy",
                    text=allowed_context,
                    role="inherited",
                    relationship="legacy_context",
                    group_id="rule:legacy",
                )
            )

    if focus_text:
        normalized_focus = normalize_semantic_text(focus_text)
        for segment in parsed:
            normalized_segment = normalize_semantic_text(segment.text)
            contains_focus = bool(
                normalized_focus
                and normalized_segment
                and (
                    normalized_focus in normalized_segment
                    or normalized_segment in normalized_focus
                )
            )
            structurally_inheritable = segment.relationship in {
                "parent_introduction", "table_header_or_caption", "list_introduction",
                "connected_sentence", "visual_header", "flowchart_path", "algorithm_branch",
            }
            if (
                segment.role == "shared_rule"
                and not contains_focus
                and not structurally_inheritable
            ):
                # A broad source unit may contain several focused sibling
                # statements. Keep it for retrieval, but do not let one sibling
                # validate another sibling's action.
                segment.role = "retrieval_context"
        parsed.insert(
            0,
            EvidenceSegment(
                segment_id="annotation:focus",
                text=focus_text,
                role="direct",
                relationship="annotation_focus",
                group_id=next(
                    (
                        segment.group_id
                        for segment in parsed
                        if focus_text in segment.text and segment.group_id
                    ),
                    "rule:focus",
                ),
            ),
        )
    return parsed


def document_alias_segments(
    config: Dict[str, Any],
    relevant_text: str,
) -> List[EvidenceSegment]:
    """Expose only document-defined aliases that occur in the current rule."""
    normalized_relevant = normalize_semantic_text(relevant_text)
    result: List[EvidenceSegment] = []
    for alias in config.get("_document_aliases", []):
        if not isinstance(alias, dict):
            continue
        long_form = clean_text(alias.get("long_form"))
        short_form = clean_text(alias.get("short_form"))
        if not long_form or not short_form:
            continue
        if not (
            re.search(rf"(?<!\w){re.escape(short_form.casefold())}(?!\w)", relevant_text.casefold())
            or normalize_semantic_text(long_form) in normalized_relevant
        ):
            continue
        result.append(
            EvidenceSegment(
                segment_id=f"alias:{normalize_semantic_text(short_form)}",
                text=clean_text(alias.get("source_text")) or f"{long_form} ({short_form})",
                role="inherited",
                relationship="document_alias",
                group_id=f"alias:{normalize_semantic_text(short_form)}",
                source_modality="text",
                kind="document_alias",
                page=alias.get("page"),
                item_id=alias.get("item_id"),
            )
        )
    return result


def _eligible_support_segments(field_path: str, segments: Sequence[EvidenceSegment]) -> List[EvidenceSegment]:
    result: List[EvidenceSegment] = []
    for segment in segments:
        if segment.role == "retrieval_context":
            continue
        if field_path.startswith("actions.") or field_path in {"timing", "logic.if", "logic.unless"}:
            if segment.relationship == "section_heading":
                continue
        result.append(segment)
    return result


def field_support_for_value(
    field_path: str,
    value: str,
    segments: Sequence[EvidenceSegment],
) -> FieldSupport:
    eligible = _eligible_support_segments(field_path, segments)
    for segment in eligible:
        if value_is_grounded(value, segment.text):
            return FieldSupport(
                field_path=field_path,
                value=value,
                evidence_segment_ids=[segment.segment_id],
                support_mode=(
                    "document_normalization"
                    if segment.relationship == "document_alias"
                    or segment.normalization_source is not None
                    else "explicit"
                    if segment.role == "direct" or segment.relationship == "rule_source"
                    else "structural_composition"
                ),
            )

    groups: Dict[str, List[EvidenceSegment]] = {}
    for segment in eligible:
        if segment.group_id:
            groups.setdefault(segment.group_id, []).append(segment)
    for grouped in groups.values():
        if len(grouped) < 2:
            continue
        combined = "\n".join(segment.text for segment in grouped)
        if value_is_grounded(value, combined):
            return FieldSupport(
                field_path=field_path,
                value=value,
                evidence_segment_ids=[segment.segment_id for segment in grouped],
                support_mode="structural_composition",
            )

    return FieldSupport(
        field_path=field_path,
        value=value,
        evidence_segment_ids=[],
        support_mode="uncertain_inference",
    )


def build_field_support(
    draft: AnnotationDraft,
    segments: Sequence[EvidenceSegment],
) -> List[FieldSupport]:
    return [
        field_support_for_value(field_path, value, segments)
        for field_path, value in iter_draft_values(draft)
        if value
    ]


def field_support_evidence(
    draft: AnnotationDraft,
    segments: Sequence[EvidenceSegment],
) -> Dict[str, Any]:
    return {
        "kind": "field_support",
        "supports": [
            model_dump_jsonable(support)
            for support in build_field_support(draft, segments)
        ],
    }


def apply_structural_table_subjects(
    drafts: Sequence[Any],
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Inherit an unambiguous parsed row label as the described subject.

    This is deliberately structural rather than domain-specific. It only acts
    when the focused evidence resolves to one table row. A span containing
    multiple different rows is left to semantic extraction instead of guessing
    which label belongs to which draft.
    """
    events: List[Dict[str, Any]] = []
    for draft in drafts:
        segments = _validation_segments(
            source_span,
            allowed_context,
            evidence_segments,
            _draft_focus_text(draft),
        )
        row_headers: Dict[Tuple[str, Optional[int]], List[str]] = {}
        for segment in segments:
            if (
                segment.relationship != "same_table_row"
                or segment.role not in {"direct", "shared_rule"}
                or not clean_text(segment.row_header or "")
            ):
                continue
            identity = (clean_text(segment.table_id or ""), segment.row_index)
            row_headers.setdefault(identity, []).append(
                clean_text(segment.row_header or "")
            )
        if len(row_headers) != 1:
            continue
        inherited = _dedupe_values(next(iter(row_headers.values())))
        if not inherited:
            continue
        before = list(draft.context.subjects)
        draft.context.subjects = _dedupe_values([*before, *inherited])
        added = [value for value in draft.context.subjects if value not in before]
        if added:
            events.append({
                "kind": "deterministic_normalization",
                "annotation_focus": _draft_focus_text(draft),
                "operations": [{
                    "code": "inherit_table_row_subject",
                    "values": added,
                    "from": "parsed_table_row.row_header",
                    "to": "context.subjects",
                }],
            })
    return events


def reconcile_semantic_coverage(
    reported: SemanticCoverage,
    drafts: Sequence[AnnotationDraft],
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]],
) -> SemanticCoverage:
    """Verify semantic completeness independently of JSON/batch completeness."""
    segments = _validation_segments(
        source_span, allowed_context, evidence_segments, ""
    )
    by_id = {segment.segment_id: segment for segment in segments}
    expected = {
        segment.segment_id
        for segment in segments
        if segment.role in {"direct", "shared_rule"}
        and segment.relationship not in {"section_heading"}
    }
    automatically_context_only = {
        segment.segment_id
        for segment in segments
        if segment.segment_id in expected
        and (
            segment.kind in {"section_header", "table_header", "caption", "legend", "footnote"}
            or segment.relationship in {"table_header_or_caption"}
        )
    }

    covered: Set[str] = set()
    for draft in drafts:
        focus = _draft_focus_text(draft)
        normalized_focus = normalize_semantic_text(focus)
        if normalized_focus:
            for segment in segments:
                normalized_segment = normalize_semantic_text(segment.text)
                if normalized_segment and (
                    normalized_focus in normalized_segment
                    or normalized_segment in normalized_focus
                ):
                    covered.add(segment.segment_id)
        draft_segments = _validation_segments(
            source_span,
            allowed_context,
            evidence_segments,
            focus,
        )
        for support in build_field_support(draft, draft_segments):
            if support.support_mode != "uncertain_inference":
                covered.update(
                    segment_id
                    for segment_id in support.evidence_segment_ids
                    if segment_id in by_id
                )

    reported_context = {
        segment_id
        for segment_id in reported.context_only_segment_ids
        if segment_id in expected
        and (
            by_id[segment_id].relationship
            in {"parent_introduction", "list_introduction", "table_header_or_caption"}
            or by_id[segment_id].kind
            in {"section_header", "table_header", "caption", "legend", "footnote"}
            or not (
                ACTION_CUE_RE.search(by_id[segment_id].text)
                or NO_ACTION_RE.search(by_id[segment_id].text)
                or has_prohibition_signal(by_id[segment_id].text)
                or DOSE_RE.search(by_id[segment_id].text)
                or re.search(r"(?:[<>]=?|≥|≤)\s*\d", by_id[segment_id].text)
            )
        )
    }
    context_only = automatically_context_only | reported_context
    unresolved = expected - covered - context_only
    reviewed = set(expected) | {
        segment.segment_id
        for segment in segments
        if segment.role in {"inherited", "retrieval_context"}
    }
    return SemanticCoverage(
        reviewed_segment_ids=sorted(reviewed),
        covered_segment_ids=sorted(covered & expected),
        context_only_segment_ids=sorted(context_only & expected),
        unresolved_segment_ids=sorted(unresolved),
        coverage_complete=not unresolved,
    )


def semantic_coverage_event(coverage: SemanticCoverage) -> Dict[str, Any]:
    return {
        "kind": "semantic_coverage",
        **model_dump_jsonable(coverage),
    }


def semantic_coverage_retry_offsets(
    coverage: SemanticCoverage,
    evidence_segments: Optional[Sequence[Dict[str, Any]]],
    source_start: int,
    source_end: int,
    max_retries: int,
) -> List[Tuple[int, int]]:
    parsed: Dict[str, EvidenceSegment] = {}
    for raw in evidence_segments or []:
        try:
            segment = model_validate(EvidenceSegment, raw)
        except (ValidationError, ValueError, TypeError):
            continue
        parsed[segment.segment_id] = segment

    grouped: Dict[str, List[Tuple[int, int]]] = {}
    for segment_id in coverage.unresolved_segment_ids:
        segment = parsed.get(segment_id)
        if segment is None or segment.canonical_offsets is None:
            continue
        left, right = segment.canonical_offsets
        left = max(source_start, left)
        right = min(source_end, right)
        if right <= left:
            continue
        grouped.setdefault(segment.group_id or segment.segment_id, []).append((left, right))

    ranges = [
        (min(left for left, _ in values), max(right for _, right in values))
        for values in grouped.values()
    ]
    ranges.sort()
    return ranges[: max(0, max_retries)]


def any_value_grounded(values: Iterable[str], evidence_text: str) -> bool:
    return any(value and value_is_grounded(value, evidence_text) for value in values)


def iter_draft_values(draft: AnnotationDraft) -> Iterable[Tuple[str, str]]:
    for field_name in CONTEXT_FIELD_NAMES:
        for value in getattr(draft.context, field_name):
            yield f"context.{field_name}", value
    for field_name in ACTION_FIELD_NAMES:
        for value in getattr(draft.actions, field_name):
            yield f"actions.{field_name}", value
    for value in draft.timing:
        yield "timing", value
    for value in logic_expression_values(draft.logic.if_):
        yield "logic.if", value
    for value in logic_expression_values(draft.logic.unless):
        yield "logic.unless", value


def _has_any_action(draft: AnnotationDraft) -> bool:
    return any(getattr(draft.actions, field_name) for field_name in ACTION_FIELD_NAMES)


def _logic_structure_issues(
    expression: LogicExpression,
    field_path: str,
    ancestors: Tuple[str, ...] = (),
) -> List[Tuple[str, str]]:
    """Validate Boolean shape and explicit OR/negation representation."""
    issues: List[Tuple[str, str]] = []
    operator = expression.operator
    if operator == "condition":
        if not clean_text(expression.value):
            issues.append(("empty_logic_condition", f"{field_path} enthält ein leeres condition-Blatt"))
        if expression.operands:
            issues.append(("condition_with_operands", f"{field_path}: condition darf keine Operanden enthalten"))
        if BOOLEAN_OR_RE.search(expression.value):
            issues.append((
                "unstructured_or_condition",
                f"{field_path} enthält eine explizite Alternative ohne any_of: {expression.value!r}",
            ))
        if NEGATIVE_BRANCH_RE.search(expression.value) and "not" not in ancestors:
            issues.append((
                "unstructured_negative_branch",
                f"{field_path} enthält einen Nein-Zweig ohne not: {expression.value!r}",
            ))
        return issues
    if expression.value:
        issues.append((
            "logic_operator_with_value",
            f"{field_path}: nur condition darf value tragen",
        ))
    if operator == "not" and len(expression.operands) != 1:
        issues.append((
            "invalid_not_arity",
            f"{field_path}: not benötigt genau einen Operanden",
        ))
    for operand in expression.operands:
        issues.extend(
            _logic_structure_issues(operand, field_path, (*ancestors, operator))
        )
    return issues


def _phrases_overlap(first: str, second: str) -> bool:
    first_normalized = normalize_semantic_text(first)
    second_normalized = normalize_semantic_text(second)
    if not first_normalized or not second_normalized:
        return False
    if first_normalized == second_normalized:
        return True
    shorter, longer = sorted((first_normalized, second_normalized), key=len)
    return len(shorter) >= 5 and shorter in longer


def _dedupe_issues(issues: Iterable[SemanticIssue]) -> List[SemanticIssue]:
    result: List[SemanticIssue] = []
    seen: Set[Tuple[str, str, Optional[int]]] = set()
    for issue in issues:
        key = (issue.code, issue.message, issue.annotation_index)
        if key not in seen:
            seen.add(key)
            result.append(issue)
    return result


def _action_bound_evidence(
    draft: AnnotationDraft,
    statement_source: str,
    statement_segments: Sequence[EvidenceSegment],
) -> str:
    """Return clauses structurally or lexically bound to this draft's action."""
    action_values = [
        value
        for field_name in (
            "drugs", "procedures", "monitoring", "preparation_steps", "other_actions"
        )
        for value in getattr(draft.actions, field_name)
        if value
    ]
    selected: List[str] = []
    for segment in statement_segments:
        structurally_applicable = segment.relationship in {
            "parent_introduction", "list_introduction", "table_header_or_caption",
            "same_table_row", "flowchart_path", "algorithm_branch",
        }
        for clause in _focus_clauses(segment.text):
            if structurally_applicable:
                selected.append(clause)
                continue
            if segment.role == "direct" and clause in statement_source:
                if not action_values:
                    selected.append(clause)
                    continue
                clause_tokens = set(_meaningful_tokens(clause))
                if any(
                    value_is_grounded(value, clause)
                    or (
                        clause_tokens
                        and len(clause_tokens & set(_meaningful_tokens(value)))
                        >= max(1, min(2, len(set(_meaningful_tokens(value)))))
                    )
                    for value in action_values
                ):
                    selected.append(clause)
            elif any(value_is_grounded(value, clause) for value in action_values):
                selected.append(clause)

    if draft.recommendation.type == "no_action":
        selected.extend(
            clause for clause in _focus_clauses(statement_source) if NO_ACTION_RE.search(clause)
        )
    if draft.recommendation.type == "contraindication" or draft.recommendation.strength == "must_not":
        selected.extend(
            clause for clause in _focus_clauses(statement_source) if has_prohibition_signal(clause)
        )
    return "\n".join(_dedupe_values(selected)) or statement_source


def validate_annotation_draft(
    draft: AnnotationDraft,
    source_span: str,
    allowed_context: str = "",
    *,
    annotation_index: Optional[int] = None,
    enforce_source_coverage: bool = True,
    evidence_segments: Optional[Sequence[Dict[str, Any]]] = None,
    focus_text_override: Optional[str] = None,
) -> List[SemanticIssue]:
    problems: List[SemanticIssue] = []
    rec_type = draft.recommendation.type
    actions = draft.actions
    statement_source = (
        clean_text(focus_text_override)
        or clean_text(getattr(draft, "evidence_text", ""))
        or source_span
    )
    segments = _validation_segments(
        source_span,
        allowed_context,
        evidence_segments,
        statement_source,
    )
    grounded_segments = [segment for segment in segments if segment.role != "retrieval_context"]
    statement_segments = [
        segment for segment in grounded_segments
        if segment.role in {"direct", "shared_rule"}
        or segment.relationship in {
            "parent_introduction", "dependent_child", "same_table_row",
            "table_header_or_caption", "list_introduction", "connected_sentence",
            "visual_unit", "visual_header", "flowchart_path", "algorithm_branch",
        }
    ]
    allowed_evidence = "\n".join(segment.text for segment in grounded_segments)
    statement_evidence = "\n".join(segment.text for segment in statement_segments)
    action_bound_evidence = _action_bound_evidence(
        draft, statement_source, statement_segments
    )

    def add(code: str, message: str, severity: int = 2) -> None:
        problems.append(
            SemanticIssue(
                code=code,
                message=message,
                severity=severity,
                annotation_index=annotation_index,
            )
        )

    summary = clean_text(getattr(draft, "summary", ""))
    if len(summary) < 20:
        add(
            "missing_contextual_summary",
            "Jede Annotation benötigt eine eigenständige deutsche klinische Kontextzusammenfassung",
            3,
        )
    elif re.search(
        r"(?i)^(?:Required|Recommended|Empfohlen|Erforderlich|Klinische Aussage)\s*:",
        summary,
    ):
        add(
            "invalid_contextual_summary",
            "summary darf keine alte Label-/Tag-Projektion sein",
            3,
        )
    elif re.search(r"(?i)\b(?:die Annotation|der Quelltext|im PDF|bitte prüfen)\b", summary):
        add(
            "invalid_contextual_summary",
            "summary enthält reviewerfremde Implementierungs- oder Prüfsprache",
            3,
        )

    for field_path, expression in (
        ("logic.if", draft.logic.if_),
        ("logic.unless", draft.logic.unless),
    ):
        for code, message in _logic_structure_issues(expression, field_path):
            add(code, message, 3)

    if isinstance(draft, _AtomicAnnotationDraft):
        focus_text = clean_text(draft.evidence_text)
        if not focus_text:
            add(
                "missing_atomic_evidence_text",
                "Jede Annotation im Batch benötigt eine direkte evidence_text-Teilphrase",
                2,
            )
        elif find_span_offsets(focus_text, source_span) is None:
            add(
                "atomic_evidence_not_in_source",
                "evidence_text ist kein exakter Teil der gemeinsamen Regelevidenz",
                3,
            )

    if (
        rec_type == "medication"
        and not actions.drugs
        and not ANAPHORIC_MEDICATION_ACTION_RE.search(
            re.sub(r"_+", " ", statement_evidence)
        )
    ):
        add("medication_without_drug", "type=medication, aber actions.drugs ist leer", 3)
    if rec_type == "monitoring" and not actions.monitoring:
        add("monitoring_without_target", "type=monitoring, aber actions.monitoring ist leer", 3)
    if rec_type == "procedure" and not actions.procedures:
        add("procedure_without_action", "type=procedure, aber actions.procedures ist leer", 3)
    if rec_type == "diagnostic" and not (actions.procedures or actions.monitoring):
        add(
            "diagnostic_without_action",
            "type=diagnostic, aber weder procedures noch monitoring ist befüllt",
            3,
        )

    if rec_type == "classification":
        commanded_action_fields = bool(
            actions.procedures
            or actions.monitoring
            or actions.preparation_steps
            or actions.other_actions
        )
        if commanded_action_fields or (
            _has_any_action(draft) and ACTION_CUE_RE.search(statement_evidence)
        ):
            add(
                "classification_with_action",
                "Eine beschreibende classification darf keine angeordnete Handlung enthalten",
                3,
            )
        elif actions.drugs:
            add(
                "descriptive_drug_in_action_field",
                "Bloße Medikamentenerwähnung einer beschreibenden Aussage gehört nicht in actions.drugs",
                2,
            )
    if rec_type in ACTIONABLE_TYPES and draft.recommendation.strength == "unspecified":
        add(
            "actionable_type_without_directive",
            "Ein handlungsbezogener type mit strength=unspecified wirkt wie eine beschreibende Aussage",
            2,
        )
    if (
        rec_type in {"medication", "procedure", "diagnostic"}
        and _has_any_action(draft)
        and draft.recommendation.strength in {"must", "should", "may", "conditional"}
        and not ACTION_CUE_RE.search(statement_evidence)
        and not IMPLICIT_SOP_ACTION_RE.search(statement_evidence)
        and not STRUCTURAL_ACTION_RE.search(statement_evidence)
    ):
        add(
            "action_without_instruction_signal",
            "Der Zieltext enthält kein eindeutiges Handlungs- oder SOP-Signal; prüfe auf beschreibende Aussage",
            2,
        )

    if rec_type == "other":
        if actions.drugs:
            add("other_instead_of_medication", "actions.drugs legt type=medication nahe", 2)
        elif actions.monitoring:
            add("other_instead_of_monitoring", "actions.monitoring legt type=monitoring nahe", 2)
        elif actions.procedures:
            add("other_instead_of_procedure", "actions.procedures legt einen spezifischeren type nahe", 2)
        elif not any(True for _ in iter_draft_values(draft)):
            add(
                "other_without_extracted_content",
                "type=other enthält weder eine spezifische Handlung noch extrahierte Kontextinformation",
                1,
            )

    for drug in actions.drugs:
        if GENERIC_DRUG_VALUE_RE.fullmatch(drug.strip()):
            add(
                "generic_non_drug_in_actions_drugs",
                f"actions.drugs enthält keinen Medikamentennamen: {drug!r}",
                3,
            )
    for dose in actions.doses:
        if not valid_value_for_field("actions.doses", dose):
            add(
                "invalid_dose_value",
                f"actions.doses enthält keine Dosis mit Einheit oder relative Dosis: {dose!r}",
                3,
            )
    for long_name, abbreviation in LONG_NAME_ABBREVIATION_RE.findall(allowed_evidence):
        has_abbreviation = any(
            normalize_semantic_text(drug) == normalize_semantic_text(abbreviation)
            for drug in actions.drugs
        )
        has_long_name = any(
            normalize_semantic_text(long_name) in normalize_semantic_text(drug)
            for drug in actions.drugs
        )
        if has_abbreviation and not has_long_name:
            add(
                "abbreviation_without_explicit_long_drug_name",
                f"Vollständigen Namen {long_name!r} zusammen mit {abbreviation!r} erhalten",
                2,
            )

    if rec_type == "no_action" and not NO_ACTION_RE.search(statement_evidence):
        add("no_action_without_source_negation", "type=no_action ist nicht durch eine Null-Handlung belegt", 3)
    if rec_type == "no_action":
        clauses = _focus_clauses(statement_source)
        if any(NO_ACTION_RE.search(clause) for clause in clauses) and any(
            POSITIVE_ACTION_CUE_RE.search(clause) and not NO_ACTION_RE.search(clause)
            for clause in clauses
        ):
            add(
                "mixed_no_action_and_positive_action",
                "Null-Handlung und positive Handlung müssen getrennte Annotationen sein",
                3,
            )
    if (
        rec_type == "contraindication" or draft.recommendation.strength == "must_not"
    ) and not has_prohibition_signal(statement_evidence):
        add("prohibition_without_source_cue", "Verbot/Kontraindikation ist nicht explizit belegt", 3)

    for value in draft.context.procedure:
        normalized = normalize_semantic_text(value)
        if (
            TEMPORAL_PROCEDURE_RE.fullmatch(value.strip())
            or TEMPORAL_CONTEXT_VALUE_RE.fullmatch(value.strip())
        ):
            add(
                "temporal_value_in_context_procedure",
                f"context.procedure enthält reine Zeitangabe: {value!r}",
                3,
            )
        if ACTION_LIKE_PROCEDURE_RE.search(value):
            add(
                "action_value_in_context_procedure",
                f"context.procedure wirkt wie die angeordnete Handlung: {value!r}",
                2,
            )
        if any(
            normalized and _phrases_overlap(value, action_value)
            for action_value in actions.procedures
        ):
            add(
                "procedure_context_duplicates_action",
                f"context.procedure dupliziert actions.procedures: {value!r}",
                2,
            )

    for condition in draft.context.conditions:
        for trigger in logic_expression_values(draft.logic.if_):
            if _phrases_overlap(condition, trigger):
                add(
                    "condition_logic_overlap",
                    f"Dieselbe Aussage steht in conditions und logic.if: {condition!r} / {trigger!r}",
                    2,
                )

    if not logic_expression_is_empty(draft.logic.if_):
        has_comparator = bool(
            draft.context.thresholds
            or any(
                re.search(r"(?:[<>]=?|≥|≤)\s*\d", value)
                for value in logic_expression_values(draft.logic.if_)
            )
        )
        has_structural_branch = any(
            segment.relationship in {"algorithm_branch", "flowchart_path", "table_branch"}
            for segment in statement_segments
        )
        has_structural_condition = any(
            segment.relationship in {
                "parent_introduction", "list_introduction", "connected_sentence",
            }
            and any(
                value_is_grounded(value, segment.text)
                for value in logic_expression_values(draft.logic.if_)
            )
            for segment in statement_segments
        )
        has_branch_signal = bool(
            has_execution_trigger(statement_evidence)
            or has_structural_branch
            or has_structural_condition
            or (
                has_comparator
                and rec_type != "classification"
                and (_has_any_action(draft) or rec_type in {"no_action", "contraindication"})
            )
            or draft.recommendation.strength == "conditional"
        )
        if not has_branch_signal:
            add(
                "logic_without_branch_signal",
                "logic.if enthält keinen expliziten Trigger, Vergleich oder Tabellen-/Algorithmuszweig",
                2,
            )

    support_by_field_value: Dict[Tuple[str, str], FieldSupport] = {}
    for field_path, value in iter_draft_values(draft):
        support = field_support_for_value(field_path, value, segments)
        support_by_field_value[(field_path, value)] = support
        if value and support.support_mode == "uncertain_inference":
            add(
                "ungrounded_value",
                f"{field_path} ist in keinem direkt oder strukturell verknüpften Evidenzsegment belegt: {value!r}",
                3,
            )

    segment_by_id = {segment.segment_id: segment for segment in segments}
    for frequency in actions.frequencies:
        support = support_by_field_value.get(("actions.frequencies", frequency))
        support_text = "\n".join(
            segment_by_id[segment_id].text
            for segment_id in (support.evidence_segment_ids if support else [])
            if segment_id in segment_by_id
        )
        frequency_evidence = support_text or statement_evidence
        if (
            re.search(r"\d", frequency)
            and DURATION_PROPERTY_RE.search(frequency_evidence)
            and not FREQUENCY_SIGNAL_RE.search(frequency_evidence)
        ):
            add(
                "duration_property_as_frequency",
                f"Eine Wirk-/Eigenschaftsdauer belegt kein Dosierungsintervall: {frequency!r}",
                3,
            )

    if enforce_source_coverage:
        requires_action_components = rec_type in ACTIONABLE_TYPES or rec_type in {
            "no_action", "contraindication"
        }
        if requires_action_components and DOSE_RE.search(action_bound_evidence) and not any_value_grounded(actions.doses, action_bound_evidence):
            add("missing_explicit_dose", "Explizite Zieldosis/Konzentration fehlt in actions.doses", 3)
        if requires_action_components and ROUTE_RE.search(action_bound_evidence) and not any_value_grounded(actions.routes, action_bound_evidence):
            add("missing_explicit_route", "Explizite Zielroute fehlt in actions.routes", 3)
        if requires_action_components and has_timing_signal(action_bound_evidence) and not any_value_grounded(draft.timing, action_bound_evidence):
            add("missing_explicit_timing", "Explizite Zielzeitangabe fehlt in timing", 3)
        if requires_action_components and FREQUENCY_RE.search(action_bound_evidence) and not any_value_grounded(actions.frequencies, action_bound_evidence):
            add("missing_explicit_frequency", "Explizite Zielfrequenz fehlt in actions.frequencies", 2)
        if NO_ACTION_RE.search(action_bound_evidence) and rec_type != "no_action":
            add("missing_no_action_statement", "Explizite Null-Handlung wurde nicht als no_action erfasst", 3)
        if has_prohibition_signal(action_bound_evidence) and not (
            rec_type == "contraindication" or draft.recommendation.strength == "must_not"
        ):
            add("missing_prohibition", "Explizites Verbot/Kontraindikation wurde nicht erfasst", 3)
        if (
            rec_type != "classification"
            and (_has_any_action(draft) or rec_type in {"no_action", "contraindication"})
            and (
                has_execution_trigger(action_bound_evidence)
                or re.search(r"(?:[<>]=?|≥|≤)\s*\d", action_bound_evidence)
            )
            and not PREFERENCE_CUE_RE.search(action_bound_evidence)
            and not any_value_grounded(
                logic_expression_values(draft.logic.if_), action_bound_evidence
            )
        ):
            add("missing_explicit_trigger", "Expliziter Trigger fehlt in logic.if", 2)
        if (
            requires_action_components
            and STOP_CUE_RE.search(action_bound_evidence)
            and not (
                draft.timing
                or not logic_expression_is_empty(draft.logic.unless)
            )
        ):
            add("missing_stop_or_endpoint", "Expliziter Endpunkt/Stopp fehlt in timing oder logic.unless", 3)

    return _dedupe_issues(problems)


def _draft_signature(draft: AnnotationDraft) -> Tuple[Any, ...]:
    return (
        draft.recommendation.type,
        draft.recommendation.strength,
        tuple(
            sorted(
                (field_path, normalize_semantic_text(value))
                for field_path, value in iter_draft_values(draft)
                if value
            )
        ),
        logic_expression_key(draft.logic.if_),
        logic_expression_key(draft.logic.unless),
        normalize_semantic_text(getattr(draft, "evidence_text", "")),
    )


def dedupe_annotation_drafts(drafts: Sequence[AnnotationDraft]) -> List[AnnotationDraft]:
    unique: List[AnnotationDraft] = []
    seen: Dict[Tuple[Any, ...], AnnotationDraft] = {}
    for draft in drafts:
        signature = _draft_signature(draft)
        if signature in seen:
            existing = seen[signature]
            if hasattr(existing, "evidence_unit_ids") and hasattr(draft, "evidence_unit_ids"):
                existing.evidence_unit_ids = list(
                    dict.fromkeys(
                        [*existing.evidence_unit_ids, *draft.evidence_unit_ids]
                    )
                )
            continue
        seen[signature] = draft
        unique.append(draft)
    return unique


def validate_annotation_batch(
    drafts: Sequence[AnnotationDraft],
    source_span: str,
    allowed_context: str = "",
    evidence_segments: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[SemanticIssue]:
    issues: List[SemanticIssue] = []
    for index, draft in enumerate(drafts):
        issues.extend(
            validate_annotation_draft(
                draft,
                source_span,
                allowed_context,
                annotation_index=index,
                enforce_source_coverage=True,
                evidence_segments=evidence_segments,
            )
        )

    signatures: Dict[Tuple[Any, ...], int] = {}
    for index, draft in enumerate(drafts):
        signature = _draft_signature(draft)
        if signature in signatures:
            issues.append(
                SemanticIssue(
                    "duplicate_annotation",
                    f"Semantisches Duplikat von annotation[{signatures[signature]}]",
                    2,
                    index,
                )
            )
        else:
            signatures[signature] = index

    return _dedupe_issues(issues)


def _grounded_value_count(
    drafts: Sequence[AnnotationDraft],
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]] = None,
) -> int:
    segments = _validation_segments(source_span, allowed_context, evidence_segments, "")
    return sum(
        1
        for draft in drafts
        for field_path, value in iter_draft_values(draft)
        if value and field_support_for_value(field_path, value, segments).support_mode != "uncertain_inference"
    )


def batch_quality(
    drafts: Sequence[AnnotationDraft],
    issues: Sequence[SemanticIssue],
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[int, int, int, int, int]:
    return (
        sum(1 for issue in issues if issue.severity >= 3),
        sum(issue.severity for issue in issues),
        len(issues),
        -_grounded_value_count(drafts, source_span, allowed_context, evidence_segments),
        -len({_draft_signature(draft) for draft in drafts}),
    )


def _draft_focus_similarity(first: AnnotationDraft, second: AnnotationDraft) -> float:
    first_focus = normalize_semantic_text(getattr(first, "evidence_text", ""))
    second_focus = normalize_semantic_text(getattr(second, "evidence_text", ""))
    if first_focus and second_focus:
        if first_focus == second_focus:
            return 1.0
        shorter, longer = sorted((first_focus, second_focus), key=len)
        if len(shorter) >= 12 and shorter in longer:
            return max(0.85, len(shorter) / len(longer))
        return SequenceMatcher(None, first_focus, second_focus).ratio()
    return 1.0 if _draft_signature(first) == _draft_signature(second) else 0.0


def _grounded_normalized_values(
    draft: AnnotationDraft,
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]],
) -> Set[Tuple[str, str]]:
    segments = _validation_segments(
        source_span,
        allowed_context,
        evidence_segments,
        clean_text(getattr(draft, "evidence_text", "")),
    )
    return {
        (field_path, normalize_semantic_text(value))
        for field_path, value in iter_draft_values(draft)
        if value
        and field_support_for_value(field_path, value, segments).support_mode
        != "uncertain_inference"
    }


ALLOWED_FIELD_RELOCATIONS = {
    ("context.conditions", "logic.if"),
    ("logic.if", "context.conditions"),
    ("context.procedure", "timing"),
    ("timing", "context.procedure"),
}


def _same_or_relocated_field(first: str, second: str) -> bool:
    return first == second or (first, second) in ALLOWED_FIELD_RELOCATIONS


def _draft_quality(
    draft: AnnotationDraft,
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]],
    extra_issues: Sequence[SemanticIssue] = (),
) -> Tuple[int, int, int, int]:
    issues = [
        *validate_annotation_draft(
            draft,
            source_span,
            allowed_context,
            enforce_source_coverage=False,
            evidence_segments=evidence_segments,
        ),
        *extra_issues,
    ]
    return (
        sum(1 for issue in issues if issue.severity >= 3),
        sum(issue.severity for issue in issues),
        len(issues),
        -_grounded_value_count([draft], source_span, allowed_context, evidence_segments),
    )


def _draft_statement_mode(draft: AnnotationDraft) -> str:
    if draft.recommendation.type == "no_action":
        return "no_action"
    if draft.recommendation.type == "contraindication" or draft.recommendation.strength == "must_not":
        return "prohibition"
    if draft.recommendation.type == "classification" or draft.recommendation.strength == "unspecified":
        return "descriptive"
    return "directive"


def _merge_supported_draft_values(
    preferred: AnnotationDraft,
    other: AnnotationDraft,
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]],
) -> AnnotationDraft:
    merged = _clone_draft(preferred)
    segments = _validation_segments(
        source_span,
        allowed_context,
        evidence_segments,
        _draft_focus_text(other),
    )

    def merge_list(field_path: str, current: List[str], additions: Iterable[str]) -> List[str]:
        result = list(current)
        seen = {normalize_semantic_text(value) for value in result}
        for value in additions:
            normalized = normalize_semantic_text(value)
            if not normalized or normalized in seen or not valid_value_for_field(field_path, value):
                continue
            support = field_support_for_value(field_path, value, segments)
            if support.support_mode == "uncertain_inference":
                continue
            result.append(value)
            seen.add(normalized)
        return result

    def merge_logic(
        field_path: str,
        current: LogicExpression,
        addition: LogicExpression,
        *,
        empty_operator: str,
    ) -> LogicExpression:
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
            # Never turn two different repair trees into an invented AND/OR.
            return current
        if all(
            field_support_for_value(field_path, value, segments).support_mode
            != "uncertain_inference"
            for value in logic_expression_values(addition)
        ):
            return addition
        return current

    for field_name in CONTEXT_FIELD_NAMES:
        setattr(
            merged.context,
            field_name,
            merge_list(
                f"context.{field_name}",
                list(getattr(merged.context, field_name)),
                getattr(other.context, field_name),
            ),
        )
    for field_name in ACTION_FIELD_NAMES:
        setattr(
            merged.actions,
            field_name,
            merge_list(
                f"actions.{field_name}",
                list(getattr(merged.actions, field_name)),
                getattr(other.actions, field_name),
            ),
        )
    merged.timing = merge_list("timing", list(merged.timing), other.timing)
    merged.logic.if_ = merge_logic(
        "logic.if", merged.logic.if_, other.logic.if_, empty_operator="all_of"
    )
    merged.logic.unless = merge_logic(
        "logic.unless",
        merged.logic.unless,
        other.logic.unless,
        empty_operator="any_of",
    )
    normalized, _ = normalize_annotation_drafts([merged], source_span)
    return normalized[0] if normalized else merged


def consolidate_same_focus_drafts(
    drafts: Sequence[AnnotationDraft],
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[AnnotationDraft], List[Dict[str, Any]]]:
    """Resolve exact-focus/same-mode conflicts to one traceable draft."""
    groups: Dict[Tuple[str, str], List[AnnotationDraft]] = {}
    ungrouped: List[AnnotationDraft] = []
    for draft in drafts:
        focus = normalize_semantic_text(getattr(draft, "evidence_text", ""))
        if not focus:
            ungrouped.append(draft)
            continue
        groups.setdefault((focus, _draft_statement_mode(draft)), []).append(draft)

    selected: List[AnnotationDraft] = []
    events: List[Dict[str, Any]] = []
    for (focus, mode), candidates in groups.items():
        ranked = sorted(
            candidates,
            key=lambda draft: _draft_quality(
                draft, source_span, allowed_context, evidence_segments
            ),
        )
        preferred = ranked[0]
        for other in ranked[1:]:
            preferred = _merge_supported_draft_values(
                preferred, other, source_span, allowed_context, evidence_segments
            )
        selected.append(preferred)
        if len(candidates) > 1:
            events.append({
                "kind": "same_focus_reconciliation",
                "annotation_focus": _draft_focus_text(preferred),
                "statement_mode": mode,
                "input_drafts": len(candidates),
                "result": "one_merged_draft",
            })

    selected.extend(ungrouped)
    return dedupe_annotation_drafts(selected), events


def select_better_batch(
    primary: Sequence[AnnotationDraft],
    repaired: Sequence[AnnotationDraft],
    source_span: str,
    allowed_context: str,
    evidence_segments: Optional[Sequence[Dict[str, Any]]] = None,
    primary_external_issues: Sequence[SemanticIssue] = (),
    repaired_external_issues: Sequence[SemanticIssue] = (),
) -> Tuple[List[AnnotationDraft], List[SemanticIssue]]:
    normalized_primary, _ = normalize_annotation_drafts(primary, source_span)
    normalized_repaired, _ = normalize_annotation_drafts(repaired, source_span)
    primary_list, _ = consolidate_same_focus_drafts(
        normalized_primary, source_span, allowed_context, evidence_segments
    )
    repaired_list, _ = consolidate_same_focus_drafts(
        normalized_repaired, source_span, allowed_context, evidence_segments
    )
    selected: List[AnnotationDraft] = []
    selected_origins: List[str] = []
    used_repaired: Set[int] = set()

    for primary_draft in primary_list:
        matches = sorted(
            (
                (_draft_focus_similarity(primary_draft, repaired_draft), index, repaired_draft)
                for index, repaired_draft in enumerate(repaired_list)
                if index not in used_repaired
            ),
            key=lambda value: value[0],
            reverse=True,
        )
        if not matches or matches[0][0] < 0.55:
            selected.append(primary_draft)
            selected_origins.append("primary")
            continue

        _, repaired_index, repaired_draft = matches[0]
        # A focus match is consumed regardless of which version wins. Without
        # this, a losing repaired draft is appended later as a second record.
        used_repaired.add(repaired_index)
        primary_values = _grounded_normalized_values(
            primary_draft, source_span, allowed_context, evidence_segments
        )
        repaired_values = {
            (field_path, normalize_semantic_text(value))
            for field_path, value in iter_draft_values(repaired_draft)
            if value
        }
        preserves_grounded_information = all(
            any(
                _same_or_relocated_field(primary_field, repaired_field)
                and (
                    primary_value == repaired_value
                or (
                    min(len(primary_value), len(repaired_value)) >= 2
                    and (
                        primary_value in repaired_value
                        or repaired_value in primary_value
                    )
                )
                )
                for repaired_field, repaired_value in repaired_values
            )
            for primary_field, primary_value in primary_values
        )
        repaired_is_better = _draft_quality(
            repaired_draft,
            source_span,
            allowed_context,
            evidence_segments,
            repaired_external_issues,
        ) < _draft_quality(
            primary_draft,
            source_span,
            allowed_context,
            evidence_segments,
            primary_external_issues,
        )
        if repaired_is_better and preserves_grounded_information:
            selected.append(repaired_draft)
            selected_origins.append("repaired")
        else:
            selected.append(primary_draft)
            selected_origins.append("primary")

    for repaired_index, repaired_draft in enumerate(repaired_list):
        if repaired_index in used_repaired:
            continue
        focus = clean_text(getattr(repaired_draft, "evidence_text", ""))
        if focus and find_span_offsets(focus, source_span) is None:
            continue
        if any(_draft_focus_similarity(existing, repaired_draft) >= 0.92 and _draft_signature(existing) == _draft_signature(repaired_draft) for existing in selected):
            continue
        if not _grounded_normalized_values(
            repaired_draft, source_span, allowed_context, evidence_segments
        ) and not focus:
            continue
        selected.append(repaired_draft)
        selected_origins.append("repaired")

    selected = dedupe_annotation_drafts(selected)
    selected_issues = validate_annotation_batch(
        selected,
        source_span,
        allowed_context,
        evidence_segments=evidence_segments,
    )
    if "primary" in selected_origins:
        selected_issues.extend(primary_external_issues)
    if "repaired" in selected_origins:
        selected_issues.extend(repaired_external_issues)
    return selected, _dedupe_issues(selected_issues)


def apply_certainty_policy(
    draft: AnnotationDraft,
    issues: Sequence[SemanticIssue],
    source_span: str,
    allowed_context: str,
    *,
    annotation_index: Optional[int] = None,
    evidence_segments: Optional[Sequence[Dict[str, Any]]] = None,
) -> None:
    relevant_issues = [
        issue for issue in issues
        if issue.annotation_index in {None, annotation_index}
        and issue.code not in {
            "missing_contextual_summary",
            "invalid_contextual_summary",
        }
    ]
    if relevant_issues:
        draft.recommendation.certainty = "speculative"
        return

    direct_evidence = clean_text(getattr(draft, "evidence_text", "")) or source_span
    segments = _validation_segments(
        source_span,
        allowed_context,
        evidence_segments,
        direct_evidence,
    )
    supports = build_field_support(draft, segments)
    context_dependent = any(
        support.support_mode == "structural_composition" for support in supports
    )
    explicitly_conditional = bool(
        not logic_expression_is_empty(draft.logic.if_)
        or not logic_expression_is_empty(draft.logic.unless)
        or draft.recommendation.strength == "conditional"
    )
    draft.recommendation.certainty = (
        "conditional" if context_dependent or explicitly_conditional else "definite"
    )


def semantic_issue_evidence(
    issues: Sequence[SemanticIssue],
    annotation_index: Optional[int],
) -> Optional[Dict[str, Any]]:
    relevant = [
        issue for issue in issues
        if issue.annotation_index in {None, annotation_index}
    ]
    if not relevant:
        return None
    return {
        "kind": "semantic_validation",
        "status": "unresolved",
        "issue_codes": [issue.code for issue in relevant],
        "issues": [issue.message for issue in relevant],
    }


def revalidate_final_annotation(record: FinalAnnotation) -> List[SemanticIssue]:
    """Rebuild support and validation for the actual post-fusion record.

    Draft-level issues must not be copied blindly through reconciliation: the
    preferred record can drop an unsupported field, while a supported field or
    condition can be added from another duplicate.  Validation therefore has
    to run once more after the final record and its combined evidence exist.
    """
    evidence_segments: List[Dict[str, Any]] = []
    focus_texts: List[str] = []
    for item in record.evidence:
        kind = str(item.get("kind") or "")
        if kind == "evidence_bundle":
            evidence_segments.extend(
                dict(segment)
                for segment in item.get("segments", [])
                if isinstance(segment, dict)
            )
        elif kind == "annotation_focus":
            focus = clean_text(item.get("canonical_text") or item.get("text"))
            if focus and focus not in focus_texts:
                focus_texts.append(focus)

    focus_text = "\n".join(focus_texts)
    allowed_context = clean_text(record.source.context_text)
    draft = AnnotationDraft(
        summary=record.display.summary,
        context=record.context,
        recommendation=record.recommendation,
        actions=record.actions,
        timing=list(record.timing),
        logic=record.logic,
    )
    normalized_drafts, normalization_events = normalize_annotation_drafts(
        [draft], focus_text or record.source.text_span
    )
    if len(normalized_drafts) == 1:
        draft = normalized_drafts[0]
        record.context = draft.context
        record.recommendation = draft.recommendation
        record.actions = draft.actions
        record.timing = draft.timing
        record.logic = draft.logic
    else:
        # A final reconciliation must not silently turn one record into several.
        # Leave the record unchanged and let validation expose the mixed result.
        normalization_events = []
    issues = validate_annotation_draft(
        draft,
        record.source.text_span,
        allowed_context,
        evidence_segments=evidence_segments,
        focus_text_override=focus_text,
    )
    validation_segments = _validation_segments(
        record.source.text_span,
        allowed_context,
        evidence_segments,
        focus_text,
    )

    refreshed_evidence = [
        item
        for item in record.evidence
        if item.get("kind") not in {"field_support", "semantic_validation"}
    ]
    refreshed_evidence.extend(normalization_events)
    refreshed_evidence.append(field_support_evidence(draft, validation_segments))
    issue_evidence = semantic_issue_evidence(issues, None)
    if issue_evidence:
        refreshed_evidence.append(issue_evidence)
    record.evidence = refreshed_evidence
    return issues


def annotation_focus_evidence(
    draft: AnnotationDraft,
    source_span: str,
    source_start: int,
) -> Optional[Dict[str, Any]]:
    focus_text = clean_text(getattr(draft, "evidence_text", ""))
    if not focus_text:
        return None
    local_offsets = find_span_offsets(focus_text, source_span)
    absolute_offsets = (
        [source_start + local_offsets[0], source_start + local_offsets[1]]
        if local_offsets is not None
        else None
    )
    return {
        "kind": "annotation_focus",
        "segment_id": "annotation:focus",
        "canonical_text": focus_text,
        "canonical_offsets": absolute_offsets,
    }


def build_annotation_repair_messages(
    section: CanonicalSection,
    start: int,
    end: int,
    drafts: Sequence[AnnotationDraft],
    problems: Sequence[SemanticIssue],
    context_limit: int = 700,
    max_annotations: int = 12,
) -> List[Dict[str, str]]:
    messages = build_annotation_batch_messages(
        section=section,
        start=start,
        end=end,
        context_limit=context_limit,
        max_annotations=max_annotations,
    )
    # Serialize the current drafts without re-validating them against the LLM
    # response model. A deterministic normalization may intentionally blank a
    # now-stale summary so the repair call can regenerate it per atomic record.
    draft_batch = {
        "annotations": [model_dump_jsonable(draft) for draft in drafts],
        "coverage": model_dump_jsonable(SemanticCoverage()),
    }
    messages.append(
        {
            "role": "assistant",
            "content": json_dump(draft_batch),
        }
    )
    messages.append(
        {
            "role": "user",
            "content": (
                "Der vorherige vollständige Entwurf hat deterministische "
                "Konsistenzprüfungen nicht bestanden. Repariere den gesamten "
                "Annotations-Batch für dieselbe SELF-CONTAINED RULE EVIDENCE "
                "und gib dieselbe vollständige Batch-JSON-Struktur zurück.\n\n"
                "INFORMATIONSERHALT BEI DER REPARATUR\n"
                "- Korrigiere gezielt die beanstandeten Felder.\n"
                "- Nicht beanstandete, durch die Regelevidenz belegte Werte erhalten.\n"
                "- Entferne keine belegten Trigger, Endpunkte, Ausnahmen, Negationen, "
                "Medikamente, Verfahren oder Handlungen.\n"
                "- Explizite Regelevidenz hat Vorrang vor Überschrift und "
                "Unterstützungskontext.\n"
                "- Mehrere unterschiedliche Aussagen getrennt erhalten oder ergänzen.\n"
                "- Semantische Duplikate entfernen, ohne gemeinsamen Kontext zu verlieren.\n"
                "- Keine inhaltlich unabhängigen Nachbarregeln importieren.\n"
                "- Wenn ein Problem nicht sicher lösbar ist, belegte Teilinformationen "
                "behalten, unsichere Felder leer lassen und certainty=speculative setzen.\n\n"
                "Erkannte Probleme:\n- "
                + "\n- ".join(problem.prompt_text() for problem in problems)
            ),
        }
    )
    return messages


def json_dump(data: Any) -> str:
    import json
    return json.dumps(data, ensure_ascii=False, indent=2)


def _split_rule_offsets(
    section: CanonicalSection,
    start: int,
    end: int,
) -> List[Tuple[int, int]]:
    scoped_items = [
        item
        for item in section.items
        if item.start is not None
        and item.end is not None
        and item.end > start
        and item.start < end
    ]
    structural_groups: List[List[TextItem]] = []
    group_keys: List[str] = []
    for index, item in enumerate(scoped_items):
        key = (
            item.scope_id
            or item.table_id
            or item.list_id
            or item.parent_id
            or f"item:{item.item_id or index}"
        )
        if group_keys and group_keys[-1] == key:
            structural_groups[-1].append(item)
        else:
            group_keys.append(key)
            structural_groups.append([item])

    if len(structural_groups) > 1:
        ranges: List[Tuple[int, int]] = []
        for group in structural_groups:
            left = max(start, min(item.start for item in group if item.start is not None))
            right = min(end, max(item.end for item in group if item.end is not None))
            if right - left >= 40:
                ranges.append((left, right))
        if len(ranges) > 1:
            return ranges

    # Never bisect one coherent table/list scope merely to hit the midpoint.
    if len(structural_groups) == 1 and any(
        item.scope_id or item.table_id or item.list_id for item in structural_groups[0]
    ):
        return []

    boundaries = sorted(
        {
            item.end
            for item in section.items
            if item.start is not None
            and item.end is not None
            and item.end > start
            and item.end < end
        }
    )
    midpoint = start + (end - start) // 2
    if boundaries:
        split = min(boundaries, key=lambda value: abs(value - midpoint))
    else:
        local_text = section.text[start:end]
        local_boundaries = [match.end() for match in re.finditer(r"\n+|(?<=[.!?;:])\s+", local_text)]
        if not local_boundaries:
            return []
        split = start + min(local_boundaries, key=lambda value: abs(value - (end - start) // 2))
    if split - start < 40 or end - split < 40:
        return []
    return [(start, split), (split, end)]


def _partial_annotation_drafts(error: IncompleteBatchError) -> List[_AtomicAnnotationDraft]:
    partial = error.partial_result
    if isinstance(partial, _AnnotationDraftBatch):
        return list(partial.annotations)
    return []


def call_joint_annotation_batch(
    config: Dict[str, Any],
    section: CanonicalSection,
    start: int,
    end: int,
    metrics: Dict[str, int],
    *,
    repair_drafts: Optional[Sequence[AnnotationDraft]] = None,
    repair_problems: Optional[Sequence[SemanticIssue]] = None,
    allow_split_recovery: bool = True,
) -> AnnotationBatchCallResult:
    ann_cfg = config.get("annotation", {})
    is_repair = repair_drafts is not None
    context_limit = int(ann_cfg.get("supporting_context_chars", 700))
    max_annotations = int(ann_cfg.get("max_annotations_per_rule_unit", 12))
    if is_repair:
        metrics["repair_calls"] += 1
        messages = build_annotation_repair_messages(
            section,
            start,
            end,
            repair_drafts or [],
            repair_problems or [],
            context_limit=context_limit,
            max_annotations=max_annotations,
        )
    else:
        metrics["primary_joint_calls"] += 1
        messages = build_annotation_batch_messages(
            section=section,
            start=start,
            end=end,
            context_limit=context_limit,
            max_annotations=max_annotations,
        )

    alias_segments = document_alias_segments(
        config,
        "\n".join([section.text[start:end], section.section]),
    )
    if alias_segments and messages and isinstance(messages[-1].get("content"), str):
        messages[-1]["content"] += (
            "\n\nDOKUMENTWEIT DEFINIERTE ALIAS-BEZIEHUNGEN "
            "(nur zur quellengestützten Normalisierung):\n"
            + json_dump(
                [model_dump_jsonable(segment) for segment in alias_segments]
            )
        )

    settings = llm_settings(config)

    def invoke(call_messages: List[Dict[str, str]], call_settings: Dict[str, Any]) -> _AnnotationDraftBatch:
        return call_llm_structured(
            messages=call_messages,
            response_model=_AnnotationDraftBatch,
            schema_name="AnnotationDraftBatch",
            require_complete_batch=True,
            **call_settings,
        )

    try:
        return AnnotationBatchCallResult(invoke(messages, settings), [], [])
    except IncompleteBatchError as first_error:
        metrics["truncated_batches"] = metrics.get("truncated_batches", 0) + 1
        metrics["batch_retries"] = metrics.get("batch_retries", 0) + 1
        partial_drafts = _partial_annotation_drafts(first_error)
        retry_settings = batch_retry_settings(config, settings, "annotation")
        try:
            retry_batch = invoke(messages, retry_settings)
            return AnnotationBatchCallResult(
                retry_batch,
                [],
                [{
                    "kind": "batch_recovery",
                    "status": "complete_after_retry",
                    "initial_partial_items": len(partial_drafts),
                    "retry_max_tokens": retry_settings["max_tokens"],
                }],
            )
        except IncompleteBatchError as retry_error:
            partial_drafts.extend(_partial_annotation_drafts(retry_error))

            if not is_repair and allow_split_recovery:
                split_offsets = _split_rule_offsets(section, start, end)
                if split_offsets:
                    split_drafts: List[_AtomicAnnotationDraft] = []
                    split_failed = False
                    for split_start, split_end in split_offsets:
                        split_messages = build_annotation_batch_messages(
                            section=section,
                            start=split_start,
                            end=split_end,
                            context_limit=context_limit,
                            max_annotations=max_annotations,
                        )
                        try:
                            split_drafts.extend(invoke(split_messages, retry_settings).annotations)
                        except IncompleteBatchError as split_error:
                            split_failed = True
                            split_drafts.extend(_partial_annotation_drafts(split_error))
                    if split_drafts:
                        combined = dedupe_annotation_drafts([*partial_drafts, *split_drafts])
                        metrics["batch_split_recoveries"] = metrics.get("batch_split_recoveries", 0) + 1
                        issues = (
                            [
                                SemanticIssue(
                                    "batch_partially_recovered",
                                    "Batch blieb nach Token-Retry teilweise unvollständig; vollständige Teilentwürfe wurden erhalten",
                                    3,
                                    None,
                                )
                            ]
                            if split_failed
                            else []
                        )
                        return AnnotationBatchCallResult(
                            _AnnotationDraftBatch(annotations=combined),
                            issues,
                            [{
                                "kind": "batch_recovery",
                                "status": "partial" if split_failed else "complete_after_split",
                                "split_ranges": [[left, right] for left, right in split_offsets],
                                "recovered_items": len(combined),
                            }],
                        )

            recovered = dedupe_annotation_drafts(partial_drafts)
            if recovered:
                metrics["partial_batch_recoveries"] = metrics.get("partial_batch_recoveries", 0) + 1
                return AnnotationBatchCallResult(
                    _AnnotationDraftBatch(annotations=recovered),
                    [
                        SemanticIssue(
                            "batch_truncated_after_retry",
                            "Nur vollständig parsebare Teilentwürfe konnten erhalten werden; Batch-Abdeckung ist unvollständig",
                            3,
                            None,
                        )
                    ],
                    [{
                        "kind": "batch_recovery",
                        "status": "partial",
                        "recovered_items": len(recovered),
                        "finish_reason": retry_error.finish_reason,
                    }],
                )
            raise retry_error


def source_record_for_span(
    section: CanonicalSection,
    start: int,
    end: int,
    evidence: List[Dict[str, Any]],
    context_text: Optional[str] = None,
) -> SourceRecord:
    # A rule unit can contain several list items and can even cross a page
    # boundary.  The first item's bbox is therefore not a valid locator for the
    # complete source span.  Keep a broad source envelope only when every
    # coordinate-bearing item is on one page.  The public projection later
    # narrows this locator to the atomic annotation focus.
    coordinate_items: List[Tuple[int, List[float]]] = []
    for item in evidence:
        page_value = item.get("page")
        bbox_value = item.get("bbox")
        if not isinstance(page_value, int):
            continue
        if not isinstance(bbox_value, (list, tuple)) or len(bbox_value) != 4:
            continue
        try:
            box = [float(value) for value in bbox_value]
        except (TypeError, ValueError):
            continue
        if box[0] > box[2] or box[1] > box[3]:
            continue
        coordinate_items.append((page_value, box))

    coordinate_pages = {page_value for page_value, _ in coordinate_items}
    if coordinate_items and len(coordinate_pages) == 1:
        page = coordinate_items[0][0]
        boxes = [box for _, box in coordinate_items]
        bbox = [
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        ]
    else:
        # A single SourceRecord cannot honestly encode a multi-page rectangle.
        # Leave it unset until annotation-focus projection can select the page.
        page = None
        bbox = None

    return SourceRecord(
        document_id=section.document_id,
        document_type=section.document_type,  # type: ignore[arg-type]
        section=section.section,
        text_span=section.text[start:end],
        offsets=(start, end),
        modality="text",
        page=page,
        bbox=bbox,
        context_text=context_text or None,
    )


def final_annotation_from_draft(record_id: str, source_record: SourceRecord, draft: AnnotationDraft, evidence: List[Dict[str, Any]]) -> FinalAnnotation:
    return FinalAnnotation(
        id=record_id,
        source=source_record,
        evidence=evidence,
        context=draft.context,
        recommendation=draft.recommendation,
        actions=draft.actions,
        timing=draft.timing,
        logic=draft.logic,
        display=AnnotationDisplay(summary=clean_text(draft.summary)),
    )


def build_legacy_final_annotation(
    section: CanonicalSection,
    start: int,
    end: int,
    rec_id: str,
    config: Dict[str, Any],
    metrics: Dict[str, int],
) -> FinalAnnotation:
    metrics["legacy_fallbacks"] += 1
    extractors = config.get("annotation", {}).get("field_extractors", {})

    context = CandidateContext()
    recommendation = default_recommendation(config)
    actions = CandidateActions()
    timing = CandidateTiming()
    logic = CandidateLogic()

    if extractors.get("context", True):
        context = call_field_extractor("context", CandidateContext, config, section, start, end) or context
    if extractors.get("recommendation", True):
        recommendation = (
            call_field_extractor("recommendation", CandidateRecommendation, config, section, start, end)
            or recommendation
        )
    if extractors.get("actions", True):
        actions = call_field_extractor("actions", CandidateActions, config, section, start, end) or actions
    if extractors.get("timing", True):
        timing = call_field_extractor("timing", CandidateTiming, config, section, start, end) or timing
    if extractors.get("logic", True):
        logic = call_field_extractor("logic", CandidateLogic, config, section, start, end) or logic

    evidence = evidence_for_offsets(section.items, start, end)
    context_limit = int(config.get("annotation", {}).get("supporting_context_chars", 700))
    context_bundle = structured_text_context(section, start, end, limit=context_limit)
    allowed_context = "\n".join(
        part for part in (
            context_bundle["section_heading"],
            context_bundle["supporting_before"],
            context_bundle["supporting_after"],
        ) if part
    )
    evidence_segments = list(context_bundle.get("evidence_segments", []))
    evidence_segments.extend(
        model_dump_jsonable(segment)
        for segment in document_alias_segments(
            config,
            "\n".join([section.text[start:end], allowed_context]),
        )
    )
    source_record = source_record_for_span(
        section,
        start,
        end,
        evidence,
        context_text=allowed_context,
    )
    draft = AnnotationDraft(
        context=context,
        recommendation=recommendation,
        actions=actions,
        timing=timing.timing,
        logic=logic,
    )
    structural_subject_events = apply_structural_table_subjects(
        [draft], source_record.text_span, allowed_context, evidence_segments
    )
    normalized, normalization_events = normalize_annotation_drafts(
        [draft], source_record.text_span
    )
    normalization_events = [*structural_subject_events, *normalization_events]
    draft = normalized[0] if normalized else draft
    issues = validate_annotation_draft(
        draft,
        source_record.text_span,
        allowed_context,
        evidence_segments=evidence_segments,
    )
    apply_certainty_policy(
        draft,
        issues,
        source_record.text_span,
        allowed_context,
        evidence_segments=evidence_segments,
    )
    validation_segments = _validation_segments(
        source_record.text_span,
        allowed_context,
        evidence_segments,
        "",
    )
    evidence.append({"kind": "evidence_bundle", "segments": evidence_segments})
    evidence.append(field_support_evidence(draft, validation_segments))
    evidence.extend(normalization_events)
    issue_evidence = semantic_issue_evidence(issues, None)
    if issue_evidence:
        evidence = [*evidence, issue_evidence]

    return FinalAnnotation(
        id=rec_id,
        source=source_record,
        evidence=evidence,
        context=draft.context,
        recommendation=draft.recommendation,
        actions=draft.actions,
        timing=draft.timing,
        logic=draft.logic,
    )


def build_final_annotations(
    section: CanonicalSection,
    start: int,
    end: int,
    rec_number: int,
    config: Dict[str, Any],
    metrics: Dict[str, int],
) -> List[FinalAnnotation]:
    ann_cfg = config.get("annotation", {})
    use_joint = ann_cfg.get("use_joint_annotation_extraction", USE_JOINT_ANNOTATION_EXTRACTION)

    if not use_joint:
        rec_id = f"rec_{rec_number:03d}"
        return [
            build_legacy_final_annotation(
                section,
                start,
                end,
                rec_id,
                config,
                metrics=metrics,
            )
        ]

    # Resolve source and context once; all atomic annotations retain this context.
    evidence = evidence_for_offsets(section.items, start, end)
    context_limit = int(ann_cfg.get("supporting_context_chars", 700))
    context_bundle = structured_text_context(section, start, end, limit=context_limit)
    allowed_context = "\n".join(
        part for part in (
            context_bundle["section_heading"],
            context_bundle["supporting_before"],
            context_bundle["supporting_after"],
        ) if part
    )
    evidence_segments = list(context_bundle.get("evidence_segments", []))
    evidence_segments.extend(
        model_dump_jsonable(segment)
        for segment in document_alias_segments(
            config,
            "\n".join([section.text[start:end], allowed_context]),
        )
    )
    source_record = source_record_for_span(
        section,
        start,
        end,
        evidence,
        context_text=allowed_context,
    )
    source_span = source_record.text_span

    batch_result = call_joint_annotation_batch(config, section, start, end, metrics=metrics)
    batch_diagnostics = list(batch_result.diagnostics)
    structural_subject_events = apply_structural_table_subjects(
        batch_result.batch.annotations,
        source_span,
        allowed_context,
        evidence_segments,
    )
    drafts, normalization_events = normalize_annotation_drafts(
        batch_result.batch.annotations, source_span
    )
    drafts, reconciliation_events = consolidate_same_focus_drafts(
        drafts,
        source_span,
        allowed_context,
        evidence_segments,
    )
    batch_diagnostics.extend(structural_subject_events)
    batch_diagnostics.extend(normalization_events)
    batch_diagnostics.extend(reconciliation_events)

    reported_context_ids = set(batch_result.batch.coverage.context_only_segment_ids)
    coverage = reconcile_semantic_coverage(
        batch_result.batch.coverage,
        drafts,
        source_span,
        allowed_context,
        evidence_segments,
    )
    if (
        ann_cfg.get("semantic_coverage_enabled", True)
        and coverage.unresolved_segment_ids
        and ann_cfg.get("retry_uncovered_structural_groups", True)
    ):
        retry_ranges = semantic_coverage_retry_offsets(
            coverage,
            evidence_segments,
            start,
            end,
            int(ann_cfg.get("max_semantic_coverage_retries", 4)),
        )
        recovered_drafts: List[AnnotationDraft] = []
        for retry_start, retry_end in retry_ranges:
            metrics["semantic_coverage_retries"] = (
                metrics.get("semantic_coverage_retries", 0) + 1
            )
            try:
                retry_result = call_joint_annotation_batch(
                    config,
                    section,
                    retry_start,
                    retry_end,
                    metrics=metrics,
                    allow_split_recovery=False,
                )
                recovered_drafts.extend(retry_result.batch.annotations)
                reported_context_ids.update(
                    retry_result.batch.coverage.context_only_segment_ids
                )
                batch_diagnostics.extend(retry_result.diagnostics)
            except Exception as coverage_error:
                batch_diagnostics.append({
                    "kind": "semantic_coverage_retry",
                    "status": "failed",
                    "offsets": [retry_start, retry_end],
                    "error": str(coverage_error),
                })

        if recovered_drafts:
            recovered_subject_events = apply_structural_table_subjects(
                recovered_drafts,
                source_span,
                allowed_context,
                evidence_segments,
            )
            drafts, retry_normalization_events = normalize_annotation_drafts(
                [*drafts, *recovered_drafts], source_span
            )
            drafts, retry_reconciliation_events = consolidate_same_focus_drafts(
                drafts,
                source_span,
                allowed_context,
                evidence_segments,
            )
            batch_diagnostics.extend(recovered_subject_events)
            batch_diagnostics.extend(retry_normalization_events)
            batch_diagnostics.extend(retry_reconciliation_events)
        coverage = reconcile_semantic_coverage(
            SemanticCoverage(
                context_only_segment_ids=sorted(reported_context_ids)
            ),
            drafts,
            source_span,
            allowed_context,
            evidence_segments,
        )

    if not drafts:
        metrics["joint_empty_batches"] = metrics.get("joint_empty_batches", 0) + 1
        logging.warning(
            "Joint extraction returned no drafts for offsets %s-%s; using legacy fallback",
            start,
            end,
        )
        rec_id = f"rec_{rec_number:03d}"
        return [
            build_legacy_final_annotation(
                section,
                start,
                end,
                rec_id,
                config,
                metrics=metrics,
            )
        ]

    issues = _dedupe_issues(
        [
            *batch_result.issues,
            *validate_annotation_batch(
                drafts,
                source_span,
                allowed_context,
                evidence_segments=evidence_segments,
            ),
        ]
    )
    if issues:
        metrics["semantic_validation_failures"] += len(issues)
        logging.warning(
            "Joint annotation batch semantic validation failed: %s",
            "; ".join(issue.prompt_text() for issue in issues),
        )
        try:
            repaired_result = call_joint_annotation_batch(
                config,
                section,
                start,
                end,
                metrics=metrics,
                repair_drafts=drafts,
                repair_problems=issues,
            )
            drafts, issues = select_better_batch(
                drafts,
                repaired_result.batch.annotations,
                source_span,
                allowed_context,
                evidence_segments=evidence_segments,
                primary_external_issues=batch_result.issues,
                repaired_external_issues=repaired_result.issues,
            )
            repaired_subject_events = apply_structural_table_subjects(
                drafts,
                source_span,
                allowed_context,
                evidence_segments,
            )
            batch_diagnostics.extend(repaired_result.diagnostics)
            drafts, post_repair_normalization = normalize_annotation_drafts(
                drafts, source_span
            )
            drafts, post_repair_reconciliation = consolidate_same_focus_drafts(
                drafts,
                source_span,
                allowed_context,
                evidence_segments,
            )
            batch_diagnostics.extend(repaired_subject_events)
            batch_diagnostics.extend(post_repair_normalization)
            batch_diagnostics.extend(post_repair_reconciliation)
            coverage = reconcile_semantic_coverage(
                SemanticCoverage(
                    context_only_segment_ids=sorted(reported_context_ids)
                ),
                drafts,
                source_span,
                allowed_context,
                evidence_segments,
            )
        except Exception as repair_error:
            logging.warning(
                "Joint annotation repair call failed; retaining primary batch: %s",
                repair_error,
            )

    batch_diagnostics.append(semantic_coverage_event(coverage))

    if issues:
        metrics["unresolved_semantic_issues"] = (
            metrics.get("unresolved_semantic_issues", 0) + len(issues)
        )
        logging.warning(
            "Retaining evidence with speculative certainty; unresolved issues: %s",
            "; ".join(issue.prompt_text() for issue in issues),
        )

    results: List[FinalAnnotation] = []
    for index, draft in enumerate(drafts):
        apply_certainty_policy(
            draft,
            issues,
            source_span,
            allowed_context,
            annotation_index=index,
            evidence_segments=evidence_segments,
        )
        record_evidence = list(evidence)
        record_evidence.append(
            {
                "kind": "evidence_bundle",
                "segments": evidence_segments,
            }
        )
        focus_evidence = annotation_focus_evidence(draft, source_span, start)
        if focus_evidence:
            record_evidence.append(focus_evidence)
        validation_segments = _validation_segments(
            source_span,
            allowed_context,
            evidence_segments,
            clean_text(getattr(draft, "evidence_text", "")),
        )
        record_evidence.append(field_support_evidence(draft, validation_segments))
        focus_text = _draft_focus_text(draft)
        record_evidence.extend(
            diagnostic
            for diagnostic in batch_diagnostics
            if not diagnostic.get("annotation_focus")
            or normalize_semantic_text(str(diagnostic.get("annotation_focus")))
            == normalize_semantic_text(focus_text)
        )
        issue_evidence = semantic_issue_evidence(issues, index)
        if issue_evidence:
            record_evidence.append(issue_evidence)
        results.append(
            final_annotation_from_draft(
                f"rec_{rec_number + index:03d}",
                source_record,
                draft,
                record_evidence,
            )
        )

    return results


def build_final_annotation(
    section: CanonicalSection,
    start: int,
    end: int,
    rec_number: int,
    config: Dict[str, Any],
    metrics: Dict[str, int],
) -> FinalAnnotation:
    """Compatibility wrapper for callers that still expect one record."""
    records = build_final_annotations(
        section,
        start,
        end,
        rec_number,
        config,
        metrics,
    )
    if not records:
        raise ValueError("Annotation extraction returned no records")
    return records[0]
