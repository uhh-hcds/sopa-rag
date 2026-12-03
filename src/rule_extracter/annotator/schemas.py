import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel, Field

try:
    from pydantic import ConfigDict
except ImportError:  # Pydantic v1
    ConfigDict = None  # type: ignore[assignment]


RecommendationType = Literal[
    "medication", "procedure", "diagnostic", "monitoring",
    "referral", "documentation", "triage", "classification",
    "contraindication", "supportive_care", "no_action", "other"
]
RecommendationStrength = Literal[
    "must", "should", "may", "must_not", "conditional", "unspecified"
]
RecommendationCertainty = Literal["definite", "conditional", "speculative"]
DocumentType = Literal["guideline", "sop"]
EvidenceRole = Literal["direct", "shared_rule", "inherited", "retrieval_context"]
SupportMode = Literal[
    "explicit", "structural_composition", "document_normalization",
    "uncertain_inference",
]
VisualCoverageRole = Literal["rule", "context_only", "administrative", "uncertain"]
VisualCoverageStatus = Literal[
    "new_annotation", "linked_to_existing", "context_only", "unresolved", "excluded"
]

ModelT = TypeVar("ModelT", bound=BaseModel)


class CandidateContext(BaseModel):
    subjects: List[str] = Field(
        default_factory=list,
        description=(
            "Explizit benannte Entitäten, auf die sich eine beschreibende Aussage "
            "bezieht, z. B. der Wirkstoff einer Eigenschaftstabelle, die Kategorie "
            "einer Klassifikationszeile oder der Gegenstand einer Definition. "
            "subjects beschreibt das Thema der Aussage und erzeugt keine Handlung. "
            "Ein Medikament gehört nur dann zusätzlich in actions.drugs, wenn es "
            "tatsächlich gegeben, fortgeführt, angepasst oder vermieden wird."
        ),
    )
    procedure: List[str] = Field(
        default_factory=list,
        description=(
            "Der klinische Eingriff, Test, Behandlungsprozess oder Versorgungskontext, "
            "während dessen die Empfehlung gilt. Nicht die angeordnete Handlung; diese "
            "gehört in actions.procedures. Reine Zeitangaben wie präoperativ, "
            "perioperativ, intraoperativ oder postoperativ gehören in timing."
        ),
    )
    patient_population: List[str] = Field(
        default_factory=list,
        description=(
            "Explizit genannte Patientengruppe, Risikogruppe, Altersgruppe, "
            "Krankheitsgruppe oder Versorgungssituation."
        ),
    )
    conditions: List[str] = Field(
        default_factory=list,
        description=(
            "Erkrankungen, Symptome, Risikofaktoren, Indikationen oder klinische "
            "Patientenzustände, die beschreiben, für wen oder welchen Zustand die "
            "Aussage gilt. Keine Ausführungsbedingung oder Verzweigung; diese gehört "
            "ausschließlich in logic.if."
        ),
    )
    diagnostic_criteria: List[str] = Field(
        default_factory=list,
        description=(
            "Kriterien zur Diagnose, Klassifikation, Stadieneinteilung oder "
            "Eignungsprüfung. Keine diagnostische Handlung."
        ),
    )
    thresholds: List[str] = Field(
        default_factory=list,
        description=(
            "Explizite numerische oder kategoriale Grenzwerte einschließlich Einheit "
            "und Vergleichszeichen, z. B. '> 150 Minuten' oder 'BIS 45-60'."
        ),
    )
    exclusions: List[str] = Field(
        default_factory=list,
        description=(
            "Explizite Ausnahmen, Ausschlusskriterien, Kontraindikationen oder "
            "Abbruchkriterien. Reine Präferenzen gehören nicht hierher."
        ),
    )


class CandidateRecommendation(BaseModel):
    type: RecommendationType = Field(
        default="other",
        description=(
            "Art der Aussage. medication für Arzneimittelhandlungen; procedure für "
            "konkrete klinische Maßnahmen; diagnostic für diagnostische Abklärung; "
            "monitoring für Überwachung; documentation für Dokumentationspflichten; "
            "classification für Definitionen/Taxonomien ohne Handlung; no_action für "
            "'nicht erforderlich' oder 'keine Gabe notwendig'; contraindication für "
            "explizite Verbote oder Kontraindikationen."
        ),
    )
    strength: RecommendationStrength = Field(
        default="unspecified",
        description=(
            "Normative Stärke: must = muss/obligat/eindeutiger Imperativ; "
            "should = soll/sollte/in der Regel; may = kann/ggf./eventuell; "
            "must_not = darf nicht/nicht verabreichen/kontraindiziert; "
            "conditional = bedingte Regel ohne stärkeres Modalverb; "
            "unspecified = rein beschreibende Aussage."
        ),
    )
    certainty: RecommendationCertainty = Field(
        default="speculative",
        description=(
            "Klarheit der Evidenz im Quelltext, nicht die Empfehlungsstärke: "
            "definite = vollständig und unmittelbar belegt; conditional = vollständig "
            "belegt, aber nur unter einer expliziten Bedingung oder durch einen klaren "
            "lokalen Strukturbezug gültig; speculative = nach Prüfung weiterhin "
            "unvollständig, mehrdeutig oder nicht sicher auflösbar."
        ),
    )


class CandidateActions(BaseModel):
    drugs: List[str] = Field(
        default_factory=list,
        description=(
            "Medikamente oder Wirkstoffklassen, die ausdrücklich verabreicht, "
            "fortgeführt, angepasst, reduziert, beendet, vermieden oder erwogen "
            "werden. Eine bloße Erwähnung als Ursache, Risikofaktor, Vortherapie "
            "oder Beispiel ist keine Medikamentenaktion."
        ),
    )
    doses: List[str] = Field(
        default_factory=list,
        description=(
            "Explizite Dosis, Konzentration, Dosisbereich oder Dosisanpassung "
            "einschließlich Einheit, z. B. '1 g', '0,125 %' oder '5-6 ml/kgKG'."
        ),
    )
    routes: List[str] = Field(
        default_factory=list,
        description=(
            "Explizite Applikationswege, z. B. 'i.v.', 'per os', 'epidural' "
            "oder 'inhalativ'."
        ),
    )
    durations: List[str] = Field(
        default_factory=list,
        description=(
            "Dauer einer Behandlung oder Maßnahme, z. B. 'über 24 h'. "
            "Relative Zeitpunkte gehören in timing."
        ),
    )
    frequencies: List[str] = Field(
        default_factory=list,
        description=(
            "Wiederholungsfrequenz oder Intervall, z. B. 'regelmäßig', "
            "'alle 15 Minuten' oder 'zweimal täglich'."
        ),
    )
    procedures: List[str] = Field(
        default_factory=list,
        description=(
            "Konkrete klinische Handlung, Untersuchung oder Intervention, die laut "
            "Zieltext durchgeführt werden soll. Der bloße thematische Kontext eines "
            "Eingriffs gehört in context.procedure."
        ),
    )
    monitoring: List[str] = Field(
        default_factory=list,
        description=(
            "Explizit zu überwachende Parameter, Untersuchungen oder Kontrollen, "
            "z. B. SpO2, EKG, NIBD, Vitalparameter oder arterielle Blutgase."
        ),
    )
    instruments: List[str] = Field(
        default_factory=list,
        description=(
            "Geräte, Katheter, Tuben oder andere Instrumente, die ausdrücklich "
            "für die Maßnahme verwendet werden."
        ),
    )
    preparation_steps: List[str] = Field(
        default_factory=list,
        description=(
            "Vorbereitende Handlung vor Eingriff, Anästhesie, Untersuchung "
            "oder Medikamentengabe."
        ),
    )
    other_actions: List[str] = Field(
        default_factory=list,
        description=(
            "Explizite Handlung, die in keine spezifischere Aktionskategorie passt, "
            "z. B. 'fortführen', 'erwägen', 'Rücksprache halten' oder "
            "'dokumentieren'. Nicht für Bedingungen, Timing oder Kontext verwenden."
        ),
    )


LogicOperator = Literal["condition", "all_of", "any_of", "not"]


class LogicExpression(BaseModel):
    """Recursive Boolean expression with explicit AND, OR and negation."""

    operator: LogicOperator = Field(
        "all_of",
        description=(
            "condition für genau eine belegte Bedingung; all_of wenn alle Operanden "
            "gelten müssen; any_of wenn mindestens ein Operand genügt; not nur für "
            "eine explizit negierte Bedingung oder einen verfolgten Nein-Zweig."
        ),
    )
    value: str = Field(
        "",
        description=(
            "Originalsprachliche Bedingung nur bei operator=condition. Bei allen "
            "anderen Operatoren leer lassen."
        ),
    )
    operands: List["LogicExpression"] = Field(
        default_factory=list,
        description=(
            "Unterausdrücke. condition hat keine Operanden; not genau einen; "
            "all_of/any_of enthalten die gemeinsam bzw. alternativ geltenden Ausdrücke."
        ),
    )


class CandidateLogic(BaseModel):
    if_: LogicExpression = Field(
        default_factory=lambda: LogicExpression(operator="all_of"),
        alias="if",
        description=(
            "Expliziter, verschachtelbarer Anwendbarkeitsausdruck. Eine leere "
            "all_of-Struktur bedeutet: keine Ausführungsbedingung extrahiert. "
            "Alternativen niemals als flache AND-Liste ausgeben."
        ),
    )
    unless: LogicExpression = Field(
        default_factory=lambda: LogicExpression(operator="any_of"),
        description=(
            "Expliziter, verschachtelbarer Ausnahme-/Override-Ausdruck. Eine leere "
            "any_of-Struktur bedeutet: keine Ausnahme extrahiert. Präferenzen wie "
            "'wenn möglich per os' sind keine unless-Bedingungen."
        ),
    )

    if ConfigDict is not None:
        model_config = ConfigDict(populate_by_name=True)
    else:  # Pydantic v1
        class Config:
            allow_population_by_field_name = True


def logic_expression_values(expression: Optional[LogicExpression]) -> List[str]:
    """Return condition leaves in deterministic source order."""
    if expression is None:
        return []
    if expression.operator == "condition":
        value = re.sub(r"\s+", " ", expression.value or "").strip()
        return [value] if value else []
    values: List[str] = []
    for operand in expression.operands:
        values.extend(logic_expression_values(operand))
    return values


def logic_expression_is_empty(expression: Optional[LogicExpression]) -> bool:
    return not logic_expression_values(expression)


def logic_expression_key(expression: Optional[LogicExpression]) -> Tuple[Any, ...]:
    """Hashable Boolean signature that preserves operator semantics."""
    if expression is None or logic_expression_is_empty(expression):
        return ("empty",)
    if expression.operator == "condition":
        return (
            "condition",
            re.sub(r"\s+", " ", expression.value or "").strip().casefold(),
        )
    return (
        expression.operator,
        tuple(logic_expression_key(operand) for operand in expression.operands),
    )


def condition_expression(value: str) -> LogicExpression:
    return LogicExpression(
        operator="condition",
        value=re.sub(r"\s+", " ", value or "").strip(),
    )


def normalize_logic_expression(
    expression: Optional[LogicExpression],
    *,
    empty_operator: Literal["all_of", "any_of"] = "all_of",
) -> LogicExpression:
    """Canonicalize a Boolean tree without changing its meaning."""
    if expression is None:
        return LogicExpression(operator=empty_operator)
    expression = model_validate(LogicExpression, model_dump_jsonable(expression))
    if expression.operator == "condition":
        return condition_expression(expression.value)

    normalized_operands: List[LogicExpression] = []
    seen: set[Tuple[Any, ...]] = set()
    for operand in expression.operands:
        normalized = normalize_logic_expression(operand)
        if logic_expression_is_empty(normalized):
            continue
        candidates = (
            normalized.operands
            if normalized.operator == expression.operator
            and expression.operator in {"all_of", "any_of"}
            else [normalized]
        )
        for candidate in candidates:
            key = logic_expression_key(candidate)
            if key in seen:
                continue
            seen.add(key)
            normalized_operands.append(candidate)

    if expression.operator == "not":
        return LogicExpression(
            operator="not",
            operands=normalized_operands[:1],
        )
    return LogicExpression(
        operator=expression.operator,
        operands=normalized_operands,
    )


def combine_logic_expressions(
    operator: Literal["all_of", "any_of"],
    expressions: List[LogicExpression],
) -> LogicExpression:
    return normalize_logic_expression(
        LogicExpression(operator=operator, operands=expressions),
        empty_operator=operator,
    )


if hasattr(LogicExpression, "model_rebuild"):
    LogicExpression.model_rebuild()
else:  # Pydantic v1
    LogicExpression.update_forward_refs(LogicExpression=LogicExpression)


class CandidateTiming(BaseModel):
    timing: List[str] = Field(
        default_factory=list,
        description=(
            "Explizite Startzeitpunkte, Deadlines, relative Zeitpunkte, "
            "Review-Zeitpunkte oder Zeitfenster, einschließlich präoperativ, "
            "perioperativ, intraoperativ und postoperativ, z. B. "
            "'vor Anästhesieeinleitung', 'etwa 30 Min. vor OP-Ende' oder "
            "'15 Minuten nach Beginn der ELV'."
        ),
    )


class SpanCandidate(BaseModel):
    text_span: str = Field(
        ...,
        description=(
            "Exakter, zusammenhängender und eigenständig verständlicher Quelltext "
            "aus CANONICAL CHUNK TEXT. Die Spanne enthält die vollständige klinische "
            "Logikeinheit einschließlich notwendiger Einleitung, Bedingung, Handlung, "
            "Timing, Endpunkt, Ausnahme und Negation. Keine Übersetzung, Paraphrase "
            "oder stille OCR-Korrektur."
        ),
        min_length=1,
    )


class SpanCandidateBatch(BaseModel):
    candidates: List[SpanCandidate] = Field(default_factory=list)


class EvidenceSegment(BaseModel):
    """Internal traceability unit; FinalAnnotation's public field layout is unchanged."""

    segment_id: str
    text: str
    role: EvidenceRole = "shared_rule"
    relationship: str = "same_rule"
    group_id: Optional[str] = None
    source_modality: str = "text"
    kind: str = "text"
    page: Optional[int] = None
    bbox: Optional[List[float]] = None
    canonical_offsets: Optional[Tuple[int, int]] = None
    item_id: Optional[str] = None
    scope_id: Optional[str] = None
    parent_id: Optional[str] = None
    related_item_ids: List[str] = Field(default_factory=list)
    table_id: Optional[str] = None
    row_index: Optional[int] = None
    row_header: Optional[str] = None
    column_headers: List[str] = Field(default_factory=list)
    list_id: Optional[str] = None
    list_level: Optional[int] = None
    raw_text: Optional[str] = None
    normalization_source: Optional[str] = None
    normalization_similarity: Optional[float] = None
    truncated: bool = False


class FieldSupport(BaseModel):
    """Evidence path for one extracted value, stored in the evidence sidecar."""

    field_path: str
    value: str
    evidence_segment_ids: List[str] = Field(default_factory=list)
    support_mode: SupportMode = "uncertain_inference"


class SemanticCoverage(BaseModel):
    """Internal completeness report; never embedded in FinalAnnotation."""

    reviewed_segment_ids: List[str] = Field(default_factory=list)
    covered_segment_ids: List[str] = Field(default_factory=list)
    context_only_segment_ids: List[str] = Field(default_factory=list)
    unresolved_segment_ids: List[str] = Field(default_factory=list)
    coverage_complete: bool = False


class VisualEvidenceCoverage(BaseModel):
    """Coverage accounting prevents visual units from vanishing or multiplying."""

    evidence_unit_id: str
    status: VisualCoverageStatus = "unresolved"
    annotation_ids: List[str] = Field(default_factory=list)
    reason: str = ""
    page: Optional[int] = None
    placeholder_id: Optional[str] = None
    evidence_unit: Optional[Dict[str, Any]] = Field(
        None,
        description="Internal payload moved into the deduplicated audit visual_units map.",
    )


FlowNodeRole = Literal[
    "question", "branch", "action", "no_action", "endpoint", "context"
]


class FlowNode(BaseModel):
    """One visible flowchart node. Paths are derived from nodes and edges in Python."""

    node_id: str
    text: str
    role: FlowNodeRole = "context"


class FlowEdge(BaseModel):
    """One directed connection; branch wording belongs on the edge label."""

    source_id: str
    target_id: str
    label: str = ""


class FlowPathPredicate(BaseModel):
    """One graph-derived decision that must survive in a descendant rule."""

    node_id: str = ""
    node_text: str
    edge_label: str = ""


class VisualTableCell(BaseModel):
    """One visible table cell bound to its column and optional unit."""

    column_header: str = Field(
        "",
        description=(
            "Vollständige sichtbare Spaltenüberschrift bzw. hierarchischer "
            "Spaltenpfad, zu dem der Zellwert gehört."
        ),
    )
    value: str = Field(
        "",
        description="Sichtbarer Zellwert in Originalsprache ohne Paraphrase.",
    )
    unit: str = Field(
        "",
        description="Unmittelbar zugehörige sichtbare Einheit, falls vorhanden.",
    )
    footnote_markers: List[str] = Field(
        default_factory=list,
        description="Direkt am Zellwert sichtbare Fußnotenmarker.",
    )


class VisualEvidenceUnit(BaseModel):
    evidence_unit_id: str = Field(
        "",
        description=(
            "Stabile ID der visuellen Evidenzeinheit. Bei der ersten Extraktion "
            "leer lassen, falls keine ID vorgegeben ist; spätere Konvertierungen "
            "müssen die vorgegebene ID unverändert referenzieren."
        ),
    )
    evidence_text: str = Field(
        "",
        description=(
            "Knappe, originalsprachliche Transkription der sichtbaren Beziehung. "
            "Keine englische Paraphrase."
        ),
    )
    evidence_type: str = Field(
        "visual_evidence",
        description=(
            "Evidence-Typ, z. B. table_row, row_column_relationship, "
            "flowchart_path, algorithm_branch, graph_threshold, chart_zone, "
            "checklist_item oder form_item."
        ),
    )
    source_modality: str = Field(
        "image",
        description="Tatsächlich verwendete Evidenzmodalität.",
    )
    path_nodes: List[str] = Field(
        default_factory=list,
        description=(
            "Nur intern: von Python aus flow_nodes und flow_edges abgeleitete "
            "vollständige Knoten-/Kantenfolge. Das Modell lässt dieses Feld leer."
        ),
    )
    path_predicates: List[FlowPathPredicate] = Field(
        default_factory=list,
        description=(
            "Nur intern: von Python abgeleitete Entscheidungen des vollständigen "
            "Pfads. Jede Entscheidung bindet den Text des Ausgangsknotens an die "
            "tatsächlich verfolgte Kantenbeschriftung. Das Modell lässt dieses Feld leer."
        ),
    )
    path_root_text: str = Field(
        "",
        description="Nur intern: Text des ersten Knotens eines abgeleiteten Pfads.",
    )
    path_terminal_text: str = Field(
        "",
        description=(
            "Nur intern: Text des letzten Knotens. Dient dazu, über mehrere "
            "Graph-/Tabelleneinheiten fortgesetzte Pfade deterministisch zu verbinden."
        ),
    )
    flow_nodes: List[FlowNode] = Field(
        default_factory=list,
        description=(
            "Für evidence_type=flowchart_graph: alle sichtbaren Knoten genau einmal. "
            "Keine vorab erzeugten Pfade."
        ),
    )
    flow_edges: List[FlowEdge] = Field(
        default_factory=list,
        description=(
            "Für evidence_type=flowchart_graph: alle gerichteten Verbindungen; "
            "Ja/Nein- oder andere Zweigtexte stehen in label."
        ),
    )
    root_node_ids: List[str] = Field(
        default_factory=list,
        description="Explizite Startknoten; leer lassen, wenn sie aus dem Graphen ableitbar sind.",
    )
    row_header: str = Field(
        "",
        description="Sichtbare Zeilenüberschrift in Originalsprache.",
    )
    row_path: List[str] = Field(
        default_factory=list,
        description=(
            "Hierarchischer Pfad aller für die Zeile geltenden sichtbaren "
            "Zeilenüberschriften, von außen nach innen. Bei einer einfachen "
            "Tabelle enthält er nur row_header."
        ),
    )
    column_headers: List[str] = Field(
        default_factory=list,
        description="Relevante sichtbare Spaltenüberschriften.",
    )
    row_cells: List[VisualTableCell] = Field(
        default_factory=list,
        description=(
            "Für Tabellenzeilen: explizite Zuordnung jedes relevanten Zellwerts "
            "zu seiner Spaltenüberschrift. Keine positionsbasierte Zuordnung "
            "dem nachfolgenden Konverter überlassen."
        ),
    )
    units: List[str] = Field(
        default_factory=list,
        description="Im Visual sichtbare Einheiten.",
    )
    caption_or_label: str = Field(
        "",
        description="Unmittelbar zugehörige Beschriftung oder Legende.",
    )
    footnotes: List[str] = Field(
        default_factory=list,
        description="Unmittelbar relevante sichtbare Fußnoten.",
    )
    context_note: str = Field(
        "",
        description="Unsicherheit oder notwendige Kontextnotiz; keine Spekulation.",
    )
    related_unit_ids: List[str] = Field(
        default_factory=list,
        description="IDs unmittelbar zusammengehöriger Header-, Zell-, Pfad- oder Fußnoteneinheiten.",
    )
    coverage_role: VisualCoverageRole = Field(
        "uncertain",
        description=(
            "rule für eine eigenständige klinische Regel; context_only für Header, "
            "Legende, Caption oder Fußnote ohne eigene Regel; administrative für "
            "auszuschließenden Inhalt; uncertain bei nicht sicherer Zuordnung."
        ),
    )
    structure_id: str = Field(
        "",
        description="Stabile Tabellen-, Diagramm-, Checklisten- oder Formularstruktur-ID.",
    )
    row_index: Optional[int] = Field(
        None,
        description="Sichtbarer bzw. zuverlässig ableitbarer Tabellenzeilenindex.",
    )
    category_id: str = Field(
        "",
        description="Stabile semantische Kategorie innerhalb derselben Struktur.",
    )
    derived_from_unit_id: str = Field(
        "",
        description="Nur intern: ID des Graphen, aus dem ein terminaler Pfad erzeugt wurde.",
    )


class VisualEvidenceBatch(BaseModel):
    evidence_units: List[VisualEvidenceUnit] = Field(default_factory=list)


class VisualAnnotationDraft(BaseModel):
    evidence_text: str = Field(
        "",
        description=(
            "Kleinste vollständige und eigenständig verständliche direkte visuelle "
            "Evidenzphrase oder Pfad-/Zeilenbeziehung, die die Annotation trägt."
        ),
    )
    source_modality: str = Field(
        "image",
        description=(
            "image oder image+text_context. text_context allein ist für eine "
            "visuelle Annotation unzulässig."
        ),
    )
    evidence_unit_ids: List[str] = Field(
        default_factory=list,
        description=(
            "IDs aller strukturierten visuellen Evidenzeinheiten, die diese "
            "Annotation tragen. Kontext-only-Einheiten nur bei echter Strukturbeziehung."
        ),
    )
    summary: str = Field(
        ...,
        min_length=20,
        max_length=800,
        description=(
            "Eigenständige, vollständig deutsche klinische Zusammenfassung für "
            "ärztliche Reviewer. Sie erklärt die Bedeutung dieser Annotation im "
            "unmittelbaren SOP-/Visual-Kontext und verbindet ausschließlich belegte "
            "Bedingungen, Handlung oder Klassifikation, Parameter, Timing und Ausnahmen."
        ),
    )
    context: CandidateContext = Field(default_factory=CandidateContext)
    recommendation: CandidateRecommendation = Field(
        default_factory=CandidateRecommendation
    )
    actions: CandidateActions = Field(default_factory=CandidateActions)
    timing: List[str] = Field(
        default_factory=list,
        description=(
            "Explizite zeitliche Steuerung der Handlung. Keine bloßen Schwellenwerte."
        ),
    )
    logic: CandidateLogic = Field(default_factory=CandidateLogic)


class AnnotationDraft(BaseModel):
    summary: str = Field(
        "",
        max_length=800,
        description=(
            "Eigenständige, vollständig deutsche klinische Zusammenfassung für "
            "ärztliche Reviewer. Sie erklärt die Bedeutung dieser Annotation im "
            "unmittelbaren SOP-Kontext und verbindet ausschließlich belegte "
            "Bedingungen, Handlung oder Klassifikation, Parameter, Timing und Ausnahmen."
        ),
    )
    context: CandidateContext = Field(default_factory=CandidateContext)
    recommendation: CandidateRecommendation = Field(
        default_factory=CandidateRecommendation
    )
    actions: CandidateActions = Field(default_factory=CandidateActions)
    timing: List[str] = Field(
        default_factory=list,
        description=(
            "Explizite zeitliche Steuerung, einschließlich präoperativ, "
            "perioperativ, intraoperativ, postoperativ, vor, während, nach, "
            "bis zu einem Zeitpunkt, Dauerendpunkten sowie konkrete Zeitfenster."
        ),
    )
    logic: CandidateLogic = Field(default_factory=CandidateLogic)


class VisualAnnotationBatch(BaseModel):
    annotations: List[VisualAnnotationDraft] = Field(default_factory=list)
    coverage: SemanticCoverage = Field(default_factory=SemanticCoverage)


class SourceLocation(BaseModel):
    """One normalized source rectangle on one 1-based PDF page."""

    page: int
    bbox: List[float]


class SourceRecord(BaseModel):
    document_id: str
    document_type: DocumentType
    section: str
    text_span: str
    offsets: Optional[Tuple[int, int]] = None
    modality: Optional[str] = None
    page: Optional[int] = None
    bbox: Optional[List[float]] = None
    # ``page``/``bbox`` remain the primary locator for backward compatibility.
    # ``locations`` carries every fragment when one annotation spans pages.
    locations: List[SourceLocation] = Field(default_factory=list)
    visual_type: Optional[str] = None
    image_path: Optional[str] = None
    page_snapshot_path: Optional[str] = None
    caption_or_label: Optional[str] = None
    context_text: Optional[str] = None


class MedicalTagGroup(BaseModel):
    """One populated clinical field rendered as a labelled group of UI tags."""

    field: str
    label: str
    values: List[str] = Field(default_factory=list)


class AnnotationDisplay(BaseModel):
    """Derived presentation data; never used as the clinical source of truth."""

    summary: str = ""
    medical_tags: List[MedicalTagGroup] = Field(default_factory=list)


class FinalAnnotation(BaseModel):
    id: str
    source: SourceRecord
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    context: CandidateContext
    recommendation: CandidateRecommendation
    actions: CandidateActions
    timing: List[str]
    logic: CandidateLogic
    display: AnnotationDisplay = Field(default_factory=AnnotationDisplay)


@dataclass
class TextItem:
    text: str
    raw_text: Optional[str] = None
    normalization_source: Optional[str] = None
    normalization_similarity: Optional[float] = None
    page: Optional[int] = None
    bbox: Optional[List[float]] = None
    start: Optional[int] = None
    end: Optional[int] = None
    item_id: Optional[str] = None
    kind: str = "text"
    blob_index: Optional[int] = None
    table_id: Optional[str] = None
    row_index: Optional[int] = None
    column_index: Optional[int] = None
    row_header: Optional[str] = None
    column_headers: List[str] = field(default_factory=list)
    list_id: Optional[str] = None
    list_level: Optional[int] = None
    parent_id: Optional[str] = None
    scope_id: Optional[str] = None
    section_path: List[str] = field(default_factory=list)
    related_item_ids: List[str] = field(default_factory=list)


@dataclass
class RawSection:
    document_id: str
    document_type: str
    section: str
    items: List[TextItem] = field(default_factory=list)


@dataclass
class CanonicalSection:
    document_id: str
    document_type: str
    section: str
    text: str
    items: List[TextItem]


@dataclass
class SectionChunk:
    section: CanonicalSection
    chunk_index: int
    start: int
    end: int
    text: str


@dataclass
class VisualPlaceholder:
    document_id: str
    document_type: str
    document_name: str
    page: Optional[int]
    bbox: Optional[List[float]]
    section: str
    caption_or_label: str
    placeholder_text: str
    placeholder_path: str
    visual_type: str
    local_text_before: str
    local_text_after: str
    same_section_text: str
    blob_index: int = 0
    placeholder_id: str = ""
    table_id: Optional[str] = None
    parent_id: Optional[str] = None
    section_path: List[str] = field(default_factory=list)
    related_text_segments: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class VisualContextBundle:
    placeholder: VisualPlaceholder
    visual_path: Path
    page_snapshot_path: Optional[Path]


def model_validate(model: Type[ModelT], data: Any) -> ModelT:
    if hasattr(model, "model_validate"):
        return model.model_validate(data)
    return model.parse_obj(data)  # type: ignore[attr-defined]


def model_dump_jsonable(model: BaseModel) -> Dict[str, Any]:
    # EXCLUDE NONE FALSE: This forces Pydantic to print `"image_path": null`
    # instead of quietly deleting the key from the output dictionary.
    if hasattr(model, "model_dump"):
        return model.model_dump(by_alias=True, mode="json", exclude_none=False)
    return model.dict(by_alias=True, exclude_none=False)  # type: ignore[attr-defined]

def pydantic_json_schema(model: Type[BaseModel]) -> Dict[str, Any]:
    if hasattr(model, "model_json_schema"):
        return model.model_json_schema()
    return model.schema()  # type: ignore[attr-defined]


PUBLIC_ANNOTATION_FIELDS = (
    "id", "source", "evidence", "context", "recommendation", "actions",
    "timing", "logic", "display",
)
PUBLIC_DRAFT_FIELDS = (
    "summary", "context", "recommendation", "actions", "timing", "logic",
)
MOJIBAKE_RE = re.compile(r"(?:\u00c3.|\u00c2.|\u00e2\u20ac|\ufffd)")


def assert_public_schema_contract() -> None:
    """Fail early if internal tracking accidentally leaks into public models."""
    annotation_fields = tuple(
        (getattr(FinalAnnotation, "model_fields", None) or FinalAnnotation.__fields__).keys()
    )
    draft_fields = tuple(
        (getattr(AnnotationDraft, "model_fields", None) or AnnotationDraft.__fields__).keys()
    )
    if annotation_fields != PUBLIC_ANNOTATION_FIELDS:
        raise RuntimeError(
            f"FinalAnnotation contract changed: {annotation_fields!r}; "
            f"expected {PUBLIC_ANNOTATION_FIELDS!r}"
        )
    if draft_fields != PUBLIC_DRAFT_FIELDS:
        raise RuntimeError(
            f"AnnotationDraft contract changed: {draft_fields!r}; "
            f"expected {PUBLIC_DRAFT_FIELDS!r}"
        )

    schema_text = json.dumps(
        {
            "annotation": pydantic_json_schema(FinalAnnotation),
            "draft": pydantic_json_schema(AnnotationDraft),
            "visual": pydantic_json_schema(VisualAnnotationDraft),
        },
        ensure_ascii=False,
    )
    if MOJIBAKE_RE.search(schema_text):
        raise RuntimeError("Corrupted UTF-8 text in annotation schemas")
