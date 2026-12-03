# Annotator pipeline and schema

The annotator converts a structurally parsed clinical SOP or guideline into
atomic, source-grounded clinical annotations. It runs independent text and
visual lanes sequentially, reconciles their results, then produces three
outputs:

1. a compact annotation file for doctors, UI, retrieval, and RAG;
2. a normalized evidence/audit sidecar;
3. a rejected/diagnostic sidecar.

For a historical implementation-change inventory captured on 2026-08-13, see
[`CHANGES_FROM_MAIN.md`](CHANGES_FROM_MAIN.md). It is a dated comparison
snapshot, not a description of the current Git branch state.

## Methodology

The implementation combines LLM extraction with deterministic structural and
validation controls:

1. **Preserve structure before generation.** Parser-owned sections, item
   ancestry, table coordinates, canonical offsets, pages, and bboxes are the
   source model. Optional native-PDF text sanitation may correct text, but it
   does not replace converter-owned structure or geometry.
2. **Identify evidence before assigning clinical fields.** The text lane first
   selects exact source spans and expands them to complete rule units. The
   visual lane first extracts typed evidence units, table relationships, and
   flowchart graphs. Only then are those units converted into annotations.
3. **Decompose into atomic statements.** One source rule may produce multiple
   records, but each final record must describe one clinical statement with its
   own direct evidence focus.
4. **Use Python for enforceable semantics.** Exact-span alignment, structural
   expansion, flowchart path derivation, table-row isolation, normalization,
   grounding checks, coverage accounting, deduplication, and source-coordinate
   projection are deterministic code paths around the model calls.
5. **Prefer traceable degradation over silent completion.** Truncated batches
   receive bounded retries and may preserve only fully parsed items. Remaining
   ambiguity lowers certainty, stays in audit diagnostics, or moves a record to
   the rejected sidecar; unsupported clinical facts are not synthesized.
6. **Separate consumption from audit.** The public annotation is compact and
   retrieval-oriented. Full evidence, field support, validation, generation
   events, visual units, and coverage status are normalized into the audit
   sidecar and joined by annotation ID.

## Entry points

### Backend entry point

`main.run_backend_annotation(...)` is the normal end-to-end backend entry
point. It:

1. renders PDF pages and filters converter-extracted images into a temporary
   vision workspace;
2. loads `annotation_config.yaml`;
3. injects the temporary image/page paths and the original PDF path;
4. calls `pipeline.run_single_document(...)`;
5. atomically writes annotation, evidence, and rejected JSON files;
6. removes the recovery checkpoint and temporary workspace after success;
7. preserves the workspace after failure by default.

It returns the annotation payload, not the full `DocumentRunResult`.

### Core entry point

`pipeline.run_single_document(config, input_path, document_type)` operates on an
already converted input. `document_type` must be explicitly set to `"sop"` or
`"guideline"`.

It returns:

```python
DocumentRunResult(
    annotations=<list or configured root-key object>,
    evidence=<annotation-audit-v1 object>,
    rejected={"rejected": [...]},
    metrics={...},
)
```

Vision requires Docling JSON input. Markdown and text inputs use the text lane
only.

## Overall algorithm

The diagram shows the actual orchestration order. Rendering and final file
writes belong to `run_backend_annotation(...)`; `run_single_document(...)`
starts at parsing and returns in-memory payloads.

```mermaid
flowchart TD
    A[PDF + Docling JSON] --> B[Render page snapshots and collect image cutouts]
    B --> C[Parse structural sections and canonical text]
    C --> D[Text lane]
    D --> D1[Chunk and select candidate rule spans]
    D1 --> D2[Expand to complete structural rule units]
    D2 --> D3[Extract atomic annotation batches]
    D3 --> D4[Normalize, validate, repair, and coverage-check]
    D4 --> E{Vision enabled and input is Docling JSON?}
    E -->|yes| E0[Discover visual placeholders]
    E -->|no| F[Reconcile text and visual annotations]
    E0 --> E1[Extract structured visual evidence units]
    E1 --> E2[Derive table semantics and flowchart paths]
    E2 --> E3[Convert evidence units to annotation drafts]
    E3 --> E4[Review, repair, and coverage-check]
    E4 --> F
    F --> G[Attach reviewer display data]
    G --> H[Build bounded public evidence]
    H --> I[Build normalized audit sidecar]
    I --> J[Quarantine records without source coordinates]
    J --> K[Write recovery checkpoint when configured]
    K --> L[Backend atomically writes enabled final outputs]
```

## Parsing and canonical document model

`document_parser.py` accepts:

- Docling JSON with pages and blobs;
- Markdown;
- plain text.

For JSON, the parser retains page numbers, normalized bounding boxes, blob and
parent IDs, section hierarchy, lists, table IDs, rows, row headers, and column
headers. Tables can be decomposed into independently addressable header/row
items. Repeated representations of the same table content can be suppressed.

When `parser.sanitize_with_pdf_text` is enabled and `source_pdf_path` is set,
the parser compares converter text with the native PDF text found in the same
bbox. Native text is accepted only with sufficient similarity, token overlap,
and a sane length ratio. Any accepted correction keeps the converter text and
normalization metadata in the internal evidence. Repeated page-margin headers
and footers can be removed.

Parsing stops when a configured `parser.stop_at_section_titles` title is
encountered. The default is `Literaturverzeichnis`, preventing bibliography
text and visuals from entering annotation work.

Each `RawSection` becomes a `CanonicalSection`. Its text is a stable join of
ordered `TextItem`s, and every item receives exact canonical `start` and `end`
offsets. Those offsets connect LLM-selected text back to page/bbox evidence.

## Text lane

### 1. Section filtering and chunking

Numeric section headings can be skipped, very short sections are rejected, and
long sections are split with overlap. Chunk boundaries prefer parsed item
boundaries so a list item or table row is less likely to be cut in half.

### 2. Candidate span selection

The LLM returns `SpanCandidateBatch`. Each candidate must be an exact substring
of the canonical chunk. A candidate is expanded, within
`rule_expansion_max_chars`, to include structurally connected conditions,
actions, timing, exceptions, list introductions, or table context.

If the model returns no spans, the pipeline may fall back to exact parser-owned
`list_item` or `table_row` units. It does not convert arbitrary prose merely
because span selection returned an empty list.

### 3. Structured evidence context

For a selected rule unit, `prompts.structured_text_context()` creates bounded
`EvidenceSegment`s for:

- the section heading;
- direct target items;
- structurally shared or inherited items;
- nearby supporting text;
- table/list relationships;
- document-wide abbreviation definitions when relevant.

Each segment has a stable ID and may carry canonical offsets, page/bbox,
item/scope/parent IDs, row/column metadata, and normalization provenance.

### 4. Atomic joint extraction

The main extraction call returns `_AnnotationDraftBatch`. One rule unit may
produce several atomic annotations. Each atomic draft has:

- a direct `evidence_text` phrase;
- a German reviewer `summary`;
- `context`, `recommendation`, `actions`, `timing`, and `logic`;
- batch-level `SemanticCoverage`.

The legacy one-field-at-a-time extraction path remains available when
`use_joint_annotation_extraction` is disabled or a joint batch is empty.

### 5. Normalization, validation, and repair

Python normalizes common model errors without adding new clinical facts. It can
remove duplicate values, relocate a value only between explicitly compatible
fields, split mixed action/no-action drafts, normalize Boolean trees, inherit a
structural table subject, and consolidate compatible drafts with the same
focus.

Validation checks that every value is supported by eligible evidence and that
recommendation type, strength, certainty, action fields, timing, thresholds,
negation, exclusions, and Boolean structure agree with the source. Field
support is recorded with one of four modes:

- `explicit`
- `structural_composition`
- `document_normalization`
- `uncertain_inference`

Coverage reconciliation accounts for reviewed, covered, context-only, and
unresolved segments. Unresolved structural groups can receive targeted retry
calls. If semantic issues remain, a repair call is compared with the original;
the better grounded batch wins. Persistent issues are retained in audit data
and normally force `recommendation.certainty` to `speculative`.

## Visual lane

### 1. Placeholder discovery

For Docling JSON, any blob exposing an image asset path through a supported path
field or Markdown image reference can become a `VisualPlaceholder`; it is not
restricted to blobs whose type is `picture` or `image`. A placeholder contains
its page/bbox, section, asset path, caption, inferred visual type, stable
placeholder ID, and related text segments. The pipeline resolves both the
extracted cutout and, when configured, its rendered page snapshot.

### 2. Evidence-first extraction

The vision model first returns `VisualEvidenceBatch`, not final clinical
annotations. Evidence may be paginated up to
`max_evidence_pages_per_visual`. Every unit receives a stable ID and a coverage
role:

- `rule`: an independently annotatable clinical rule;
- `context_only`: header, caption, legend, or footnote;
- `administrative`: versioning or non-clinical material;
- `uncertain`: not safely classified yet.

Table units explicitly bind row hierarchy and each cell to its column, unit,
and footnote markers. This avoids relying on cell position during later
conversion.

Flowcharts are extracted as nodes and directed edges. Model-authored paths are
not trusted as complete. Python derives bounded root-to-terminal paths and the
decision predicates carried by each edge. Related graph fragments can be
composed through matching continuation anchors.

### 3. Evidence conversion and review

Evidence units are converted in small structural batches. Table rows are kept
atomic; a draft that references multiple semantic rows is rejected and retried
row by row. Uncovered rule units receive another conversion attempt with their
related context units.

Visual drafts then receive the same grounding and certainty review as text,
plus checks for valid unit IDs, image-backed modality, table-row completeness,
and complete flowchart ancestry. Text-only, context-only, and incomplete-path
visual drafts are suppressed.

If no converted visual draft survives for a placeholder and
`preserve_unresolved_evidence` is enabled, its `rule` units can become
conservative `speculative` annotations, up to the per-visual annotation limit.
This fallback preserves visible statements without inventing action semantics;
it is not applied unit-by-unit when other drafts for that placeholder already
survive.

Every visual unit is finally marked as one of:

- `new_annotation`
- `linked_to_existing`
- `context_only`
- `excluded`
- `unresolved`

## Text/visual reconciliation

`pipeline.merge_annotations()` does not merge records based on one loose text
score. It considers:

- document and section identity;
- atomic source text and focus offsets;
- statement mode: directive, prohibition, no-action, or descriptive;
- recommendation-type compatibility;
- core drugs, procedures, or monitoring targets;
- conflicting doses, durations, frequencies, or timing;
- table structure and row identity;
- shared visual evidence-unit IDs;
- semantic validation state and certainty.

When two records are duplicates, the higher-quality record is preferred. Only
values with explicit field support or demonstrable grounding can be copied
from the other record. Unlike recursive Boolean trees are never blindly
unioned. Visual coverage is updated to `linked_to_existing` when visual
evidence is absorbed by an existing text annotation.

## Output projection

Before serialization, the pipeline:

1. attaches reviewer display data;
2. deduplicates full provenance into the audit sidecar;
3. replaces each annotation's internal evidence with a bounded public view;
4. narrows source text and coordinates to the atomic annotation focus;
5. moves records without valid page/bbox coordinates to the rejected sidecar;
6. writes a recovery checkpoint before asserting final coordinate invariants
   when `output.recovery_checkpoint_path` is configured (the backend wrapper
   configures it automatically).

`output.root_key` can wrap the public list under a configured key. Without it,
the annotation payload is a JSON array.

## Public annotation schema

The exact top-level field order is guarded by `assert_public_schema_contract()`:

```text
id, source, evidence, context, recommendation, actions, timing, logic, display
```

### example annotation

The following illustrative record shows the final public shape. It uses a
`classification` because the source describes a clinical risk but does not
order an action. Empty arrays mean that the source did not provide a supported
value for that field; they are not placeholders for missing data.

```json
{
  "id": "rec_001",
  "source": {
    "document_id": "example.pdf",
    "document_type": "sop",
    "section": "1 Ziel und Zweck",
    "text_span": "Eine Steroidtherapie oberhalb der Cushing-Schwelle erhöht perioperativ das Risiko einer akuten Nebennierenrindeninsuffizienz.",
    "offsets": [0, 125],
    "modality": "text",
    "page": 1,
    "bbox": [0.11, 0.20, 0.96, 0.29],
    "locations": [
      {"page": 1, "bbox": [0.11, 0.20, 0.96, 0.29]}
    ],
    "visual_type": null,
    "image_path": null,
    "page_snapshot_path": null,
    "caption_or_label": null,
    "context_text": null
  },
  "evidence": [
    {
      "kind": "text",
      "segment_id": "rec_001:focus",
      "canonical_text": "Eine Steroidtherapie oberhalb der Cushing-Schwelle erhöht perioperativ das Risiko einer akuten Nebennierenrindeninsuffizienz.",
      "role": "direct",
      "relationship": "annotation_focus",
      "source_modality": "text",
      "page": 1,
      "bbox": [0.11, 0.20, 0.96, 0.29],
      "canonical_offsets": [0, 125]
    },
    {
      "kind": "retrieval_text",
      "text": "Section: 1 Ziel und Zweck\nClinical summary: Eine Steroidtherapie oberhalb der Cushing-Schwelle ist perioperativ mit einem erhöhten Risiko einer akuten Nebennierenrindeninsuffizienz verbunden.\nRecommendation: type=classification; strength=unspecified; certainty=definite",
      "derived_from_segment_ids": ["rec_001:focus"],
      "embedding_input": true,
      "verbatim_source": false
    },
    {
      "kind": "traceability",
      "annotation_id": "rec_001",
      "audit_join_key": "rec_001",
      "evidence_segment_ids": ["rec_001:focus"],
      "visual_unit_ids": [],
      "validation_status": "verified",
      "issue_codes": [],
      "retrieval_text_sha256": "<SHA-256 of the retrieval text>"
    }
  ],
  "context": {
    "subjects": ["Steroidtherapie oberhalb der Cushing-Schwelle"],
    "procedure": [],
    "patient_population": [],
    "conditions": ["Steroidtherapie oberhalb der Cushing-Schwelle"],
    "diagnostic_criteria": [],
    "thresholds": [],
    "exclusions": []
  },
  "recommendation": {
    "type": "classification",
    "strength": "unspecified",
    "certainty": "definite"
  },
  "actions": {
    "drugs": [],
    "doses": [],
    "routes": [],
    "durations": [],
    "frequencies": [],
    "procedures": [],
    "monitoring": [],
    "instruments": [],
    "preparation_steps": [],
    "other_actions": []
  },
  "timing": ["perioperativ"],
  "logic": {
    "if": {"operator": "all_of", "value": "", "operands": []},
    "unless": {"operator": "any_of", "value": "", "operands": []}
  },
  "display": {
    "summary": "Eine Steroidtherapie oberhalb der Cushing-Schwelle ist perioperativ mit einem erhöhten Risiko einer akuten Nebennierenrindeninsuffizienz verbunden.",
    "medical_tags": [
      {
        "field": "context.subjects",
        "label": "Subjects",
        "values": ["Steroidtherapie oberhalb der Cushing-Schwelle"]
      },
      {
        "field": "context.conditions",
        "label": "Clinical conditions",
        "values": ["Steroidtherapie oberhalb der Cushing-Schwelle"]
      },
      {"field": "timing", "label": "Timing", "values": ["perioperativ"]},
      {
        "field": "recommendation.type",
        "label": "Recommendation type",
        "values": ["classification"]
      },
      {
        "field": "recommendation.strength",
        "label": "Strength",
        "values": ["unspecified"]
      },
      {
        "field": "recommendation.certainty",
        "label": "Certainty",
        "values": ["definite"]
      }
    ]
  }
}
```

The SHA-256 value above is intentionally abbreviated. A real pipeline output
contains the complete 64-character digest.

### `FinalAnnotation`

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Stable run-local ID such as `rec_001`; also the audit join key |
| `source` | `SourceRecord` | Document identity, atomic source span, modality, and locators |
| `evidence` | object array | Bounded public evidence, retrieval text, and traceability |
| `context` | `CandidateContext` | Entity and clinical applicability context |
| `recommendation` | `CandidateRecommendation` | Statement type, normative strength, and evidence certainty |
| `actions` | `CandidateActions` | Concrete medication/procedure/monitoring action fields |
| `timing` | string array | Explicit temporal control of the rule |
| `logic` | `CandidateLogic` | Recursive applicability and exception expressions |
| `display` | `AnnotationDisplay` | Derived reviewer summary and UI tag groups |

### `SourceRecord`

| Field | Type | Notes |
| --- | --- | --- |
| `document_id` | string | Converter/document identifier |
| `document_type` | `sop` or `guideline` | Explicit caller-provided type |
| `section` | string | Canonical section title |
| `text_span` | string | Bounded, self-contained source evidence for this annotation |
| `offsets` | `[start, end]` or null | Canonical offsets when representable as one range |
| `modality` | string or null | Usually `text`, `image`, or `image+text_context` |
| `page` | integer or null | Primary 1-based PDF page |
| `bbox` | number array or null | Primary normalized `[x1, y1, x2, y2]` rectangle |
| `locations` | `SourceLocation[]` | All page/bbox fragments when evidence spans multiple rectangles/pages |
| `visual_type` | string or null | Table, flowchart, chart, image, etc. |
| `image_path` | string or null | Resolved cutout path for visual evidence |
| `page_snapshot_path` | string or null | Rendered page used as bounded visual context |
| `caption_or_label` | string or null | Direct visual label/caption |
| `context_text` | string or null | Cleared in the final compact projection; full context remains in audit data |

`SourceLocation` contains only `page` and `bbox`.

### `CandidateContext`

All fields are string arrays.

| Field | Meaning |
| --- | --- |
| `subjects` | Entity described by a property, definition, category, or non-action statement |
| `procedure` | Clinical procedure or care context in which the rule applies |
| `patient_population` | Explicit patient, risk, age, disease, or care group |
| `conditions` | Clinical diseases, symptoms, risks, indications, or patient states |
| `diagnostic_criteria` | Diagnosis, classification, staging, or eligibility criteria |
| `thresholds` | Numeric or categorical cutoffs with units/comparators |
| `exclusions` | Explicit exclusions, contraindications, abort criteria, or exceptions |

An execution trigger belongs in `logic.if`, not `context.conditions`. An
ordered clinical act belongs in `actions`, not `context`.

### `CandidateRecommendation`

These three tags answer different questions:

- `type`: what kind of clinical statement is this?
- `strength`: how strongly does the source direct the reader?
- `certainty`: how clearly and completely does the available evidence support
  the extracted record?

#### `recommendation.type`

| Value | Meaning |
| --- | --- |
| `medication` | Give, continue, change, reduce, stop, avoid, or consider a drug or drug class. |
| `procedure` | Perform a concrete clinical intervention, treatment step, positioning, or other procedure. |
| `diagnostic` | Perform a diagnostic test or work-up. A diagnostic criterion with no ordered test belongs in `context.diagnostic_criteria` and is normally a `classification`. |
| `monitoring` | Repeatedly observe, measure, or check a parameter, laboratory value, vital sign, or clinical course. |
| `referral` | Refer, transfer, consult, or escalate to another clinician, service, or care setting. |
| `documentation` | Record, document, sign, or otherwise preserve specified clinical information. |
| `triage` | Assign urgency, priority, pathway, or disposition based on clinical findings. |
| `classification` | A descriptive statement without an ordered action: for example a definition, property, risk relationship, category, taxonomy, staging statement, or table fact. It does **not** have to be a formal classification system. If the source orders a measure, use the corresponding action type instead. |
| `contraindication` | An explicit prohibition or statement that an intervention is contraindicated. |
| `supportive_care` | A supportive, non-causal care measure that is not more accurately represented as medication, procedure, or monitoring. |
| `no_action` | The source explicitly says that an action is unnecessary or not required. This is different from `contraindication`: “not needed” is not the same as “must not be done.” |
| `other` | Fallback only when no more specific type fits. |

The type describes the statement, not merely the medical noun it contains. A
sentence about a drug's property can be `classification`; it becomes
`medication` only when it directs a drug action.

#### `recommendation.strength`

| Value | Meaning and typical source wording |
| --- | --- |
| `must` | Mandatory instruction: “muss”, “obligat”, “ist durchzuführen”, or an unambiguous imperative. |
| `should` | Recommended/default action: “soll”, “sollte”, or an unmodalized action in a clear SOP checklist or instruction structure. |
| `may` | Optional/permitted action: “kann”, “darf”, “ggf.”, “eventuell”, or “kann erwogen werden”. |
| `must_not` | Explicit prohibition: “darf nicht”, “nicht verabreichen”, or “kontraindiziert”. |
| `conditional` | A rule applies only under an explicit condition and the wording contains no stronger modal verb. The condition must also appear in `logic.if`. |
| `unspecified` | No normative force is stated, as is typical for a descriptive `classification`. |

#### `recommendation.certainty`

| Value | Meaning |
| --- | --- |
| `definite` | The record is completely and directly supported without an unresolved consistency problem. |
| `conditional` | The record is completely supported, but is valid only under an explicit condition/branch or a clear local structural relationship such as a table header. |
| `speculative` | Review or repair still found incomplete, ambiguous, contradictory, or unsafe-to-resolve evidence. It never authorizes invented values. |

Certainty describes evidence clarity, not recommendation strength. A mandatory
conditional rule can therefore have `strength: "must"` and
`certainty: "conditional"`. Conversely, a directly supported descriptive fact
can have `type: "classification"`, `strength: "unspecified"`, and
`certainty: "definite"`.

### `CandidateActions`

All fields are string arrays containing original-language, source-supported
values.

| Field | Meaning |
| --- | --- |
| `drugs` | Drugs or drug classes that are actually given, continued, changed, reduced, stopped, avoided, or considered. A drug mentioned only as history, risk factor, or example does not belong here. |
| `doses` | Dose, concentration, dose range, or dose adjustment, including units. |
| `routes` | Administration route, such as `i.v.`, `per os`, epidural, or inhaled. |
| `durations` | Duration of a treatment or measure, such as “über 24 h”. |
| `frequencies` | Repetition frequency or interval, such as “alle 15 Minuten” or “zweimal täglich”. |
| `procedures` | Concrete action, examination, intervention, or treatment step to perform. The procedure in which another rule applies belongs in `context.procedure`. |
| `monitoring` | Parameter, examination, or control to monitor, such as SpO2, EKG, blood pressure, or blood gases. |
| `instruments` | Device, catheter, tube, or other instrument explicitly used for the action. |
| `preparation_steps` | Preparatory action before a procedure, anaesthesia, examination, or medication administration. |
| `other_actions` | Explicit action not represented by a more specific field, such as continuing, considering, consulting, or documenting. Conditions and timing do not belong here. |

`timing` is a separate string array for start times, deadlines, relative
moments, review points, and time windows, such as “vor
Anästhesieeinleitung”, “postoperativ”, or “30 Minuten vor OP-Ende”. A treatment
duration belongs in `actions.durations`; a repeat interval belongs in
`actions.frequencies` and may additionally appear in `timing` when it controls
the workflow.

### Recursive logic

`CandidateLogic` has `if` and `unless`, each a `LogicExpression`:

| Field | Type | Meaning |
| --- | --- | --- |
| `operator` | `condition`, `all_of`, `any_of`, or `not` | Boolean operation |
| `value` | string | Used only by `condition` |
| `operands` | `LogicExpression[]` | Empty for `condition`, one for `not`, many for AND/OR |

Example: perform a rule for adults when either criterion A or B applies, except
when contraindication C is present:

```json
{
  "if": {
    "operator": "all_of",
    "value": "",
    "operands": [
      {"operator": "condition", "value": "Erwachsene", "operands": []},
      {
        "operator": "any_of",
        "value": "",
        "operands": [
          {"operator": "condition", "value": "Kriterium A", "operands": []},
          {"operator": "condition", "value": "Kriterium B", "operands": []}
        ]
      }
    ]
  },
  "unless": {
    "operator": "condition",
    "value": "Kontraindikation C",
    "operands": []
  }
}
```

No condition is represented by an empty `all_of` for `if` and an empty
`any_of` for `unless`.

### Public `evidence`

The public array is deliberately bounded. It can contain:

- `text`: canonical source/support segment with stable ID, role,
  relationship, modality, and optional locators;
- `image` or `image+text_context`: visual locator and evidence-unit IDs;
- `retrieval_text`: deterministic self-contained text marked
  `embedding_input: true` and `verbatim_source: false`;
- `traceability`: annotation/audit join key, selected segment and visual-unit
  IDs, validation state, issue codes, and the retrieval-text SHA-256.

`kind` is the discriminator that tells a consumer which fields are available.
The fields of a `text` item are:

| Field | Meaning |
| --- | --- |
| `kind` | `text` for a canonical text evidence segment. |
| `segment_id` | Stable evidence ID used to join to the audit sidecar. |
| `canonical_text` | Source or supporting text in canonical document form. |
| `role` | `direct` for the annotation focus; `shared_rule` for text shared by the same rule; `inherited` for a structurally inherited parent/header; `retrieval_context` for bounded explanatory retrieval context. |
| `relationship` | How the segment relates to the rule, for example `annotation_focus`, `same_rule`, or `document_alias`. |
| `source_modality` | Modality from which the segment came, normally `text`. |
| `page`, `bbox` | Optional 1-based PDF page and normalized source rectangle. |
| `canonical_offsets` | Optional `[start, end]` range in the canonical section text. |
| `support_for` | Optional structured field paths supported by this public context segment. |

An `image` or `image+text_context` item can contain `page`, `bbox`,
`image_path`, `page_snapshot_path`, `caption_or_label`, `placeholder_text`, and
`evidence_unit_ids`. `image` means that the visible asset is the evidence;
`image+text_context` means that the asset was interpreted with bounded related
text. `evidence_unit_ids` join the item to normalized visual units in the audit
sidecar.

A `retrieval_text` item contains the deterministic `text`, its
`derived_from_segment_ids`, `embedding_input: true`, and
`verbatim_source: false`. It is a self-contained embedding/RAG projection and
must not be presented as a verbatim quotation.

A `traceability` item contains:

| Field | Meaning |
| --- | --- |
| `annotation_id`, `audit_join_key` | The public annotation ID and audit-sidecar join key; currently both equal `FinalAnnotation.id`. |
| `evidence_segment_ids` | Public text segment IDs supporting the record. |
| `visual_unit_ids` | Visual evidence units supporting the record. |
| `validation_status` | `verified` when no semantic issue codes remain; otherwise `review_required`. |
| `issue_codes` | Machine-readable unresolved validation issue codes. |
| `retrieval_text_sha256` | Integrity digest of the deterministic retrieval text. |

Full inherited context, normalization events, repair history, and validation
diagnostics are not duplicated here; they live in the audit sidecar.

### `AnnotationDisplay`

- `summary`: grounded German clinical narrative generated with the annotation.
- `medical_tags`: populated clinical fields represented as
  `{field, label, values}` groups for the reviewer UI.

The display object is derived presentation data. The clinical source of truth
remains `context`, `recommendation`, `actions`, `timing`, and `logic`.

Each medical-tag object has:

| Field | Meaning |
| --- | --- |
| `field` | Stable machine-readable path to the structured source field, for example `actions.drugs`. |
| `label` | Human-readable UI heading, for example `Drugs`. |
| `values` | Values displayed as tags under that heading. These copy the structured field; they are not a second extraction. |

Only populated context/action/timing fields and non-empty logic expressions
become tag groups. The three recommendation groups are always included. The
current field-to-label mapping is:

| UI label | Structured field | What the tags contain |
| --- | --- | --- |
| `Subjects` | `context.subjects` | Described entities or topics |
| `Procedure context` | `context.procedure` | Procedure/care setting in which the statement applies |
| `Patient population` | `context.patient_population` | Explicit patient or risk group |
| `Clinical conditions` | `context.conditions` | Diseases, symptoms, risks, indications, or patient states |
| `Diagnostic criteria` | `context.diagnostic_criteria` | Diagnosis, classification, staging, or eligibility criteria |
| `Thresholds` | `context.thresholds` | Numeric or categorical cutoffs |
| `Exclusions` | `context.exclusions` | Explicit exclusions, contraindications, or abort criteria |
| `Drugs` | `actions.drugs` | Drug actions |
| `Doses` | `actions.doses` | Doses or concentrations |
| `Routes` | `actions.routes` | Administration routes |
| `Durations` | `actions.durations` | Treatment durations |
| `Frequencies` | `actions.frequencies` | Repeat frequencies or intervals |
| `Clinical procedures` | `actions.procedures` | Actions or interventions to perform |
| `Monitoring` | `actions.monitoring` | Parameters or checks to monitor |
| `Instruments` | `actions.instruments` | Devices or instruments to use |
| `Preparation` | `actions.preparation_steps` | Preparatory actions |
| `Other actions` | `actions.other_actions` | Actions without a more specific action field |
| `Timing` | `timing` | Temporal control of the rule |
| `IF` | `logic.if` | Human-readable Boolean applicability expression |
| `UNLESS` | `logic.unless` | Human-readable Boolean exception/override expression |
| `Recommendation type` | `recommendation.type` | One statement-type value from the glossary above |
| `Strength` | `recommendation.strength` | One normative-strength value from the glossary above |
| `Certainty` | `recommendation.certainty` | One evidence-clarity value from the glossary above |

## Internal extraction schemas

These models support generation and auditing but are not embedded wholesale in
the final public annotation.

### `EvidenceSegment`

An evidence segment contains:

- identity: `segment_id`, optional `group_id`;
- content: `text`, optional `raw_text`;
- semantics: `role`, `relationship`, `source_modality`, `kind`;
- locators: `page`, `bbox`, `canonical_offsets`;
- document structure: `item_id`, `scope_id`, `parent_id`,
  `related_item_ids`, table/list fields;
- normalization provenance: source, similarity, and `truncated`.

Evidence roles are `direct`, `shared_rule`, `inherited`, and
`retrieval_context`.

### `FieldSupport`

`FieldSupport` maps one exact `{field_path, value}` to
`evidence_segment_ids` and a `support_mode`. This is the basis for grounded
merge behavior and audit review.

### `SemanticCoverage`

Coverage records `reviewed_segment_ids`, `covered_segment_ids`,
`context_only_segment_ids`, `unresolved_segment_ids`, and
`coverage_complete`.

### Visual evidence models

`VisualEvidenceUnit` can contain:

- stable and structural IDs;
- evidence text/type/modality;
- table row path, row header/index, column headers, and explicit cells;
- units, footnotes, caption, related unit IDs, and category;
- a flowchart node/edge graph;
- Python-derived path nodes, predicates, root, terminal, and source graph ID;
- a coverage role.

`VisualTableCell` binds `column_header`, `value`, `unit`, and footnote markers.
`FlowNode` contains `node_id`, `text`, and role. `FlowEdge` contains source,
target, and edge label. `FlowPathPredicate` retains the decision node plus the
chosen edge label.

## Audit sidecar schema (`annotation-audit-v1`)

The sidecar root is:

```json
{
  "schema_version": "annotation-audit-v1",
  "annotations": {},
  "evidence_segments": {},
  "visual_units": {},
  "generation_events": {},
  "visual_coverage": [],
  "document_aliases": [],
  "metrics": {}
}
```

### `annotations[annotation_id]`

Each annotation index entry contains:

- `annotation_id`
- `focus_segment_ids`
- `evidence_segment_ids`
- `public_evidence_segment_ids`
- `field_support`
- `validation: {status, issue_codes, issues}`
- `visual_unit_ids`
- `generation_event_ids`
- `retrieval_text_sha256`

The public annotation `id` is the join key. Segment, visual-unit, and generation
event payloads are stored once in their corresponding root maps.

### `visual_coverage`

Each compact coverage item contains the evidence-unit ID, final status, linked
annotation IDs, reason, page, and placeholder ID. The full evidence-unit
payload is deduplicated into `visual_units`.

### `metrics`

The audit-sidecar metrics snapshot includes processed spans, primary and repair
calls, parse/semantic failures, unresolved issues,
truncation/retry/split/partial recovery counts, coverage retries, zero-span
structural fallbacks, and visual coverage totals.

## Rejected sidecar

The rejected payload has one root key:

```json
{"rejected": [...]}
```

Entries are diagnostics rather than one fixed Pydantic model. Common reasons
include skipped/short sections, unaligned or empty span batches, schema parse
failures, missing visual assets, incomplete visual stages, suppressed
context-only/incomplete-path visual drafts, unresolved visual evidence units,
and unresolved final source coordinates.

## Retry, recovery, and durability

- Structured batches require complete top-level wrappers.
- Token truncation triggers one bounded larger-token retry.
- Text annotation batches can split the rule range and combine complete
  sub-batches.
- Complete typed items may be recovered from a partial response, but the batch
  is marked incomplete in diagnostics.
- Visual extraction and conversion have their own bounded retries and partial
  recovery paths.
- Semantic coverage retries target only unresolved structural groups/units.
- When `output.recovery_checkpoint_path` is configured, a recovery checkpoint
  containing all three outputs and metrics is written before the last
  coordinate assertion.
- `run_backend_annotation(...)` replaces each enabled final JSON file
  atomically. The core `run_single_document(...)` function only returns
  in-memory payloads.

## Configuration map

| Section | Controls |
| --- | --- |
| `llm` | API, model, structured-output mode, temperature, token budget, timeout, JSON fallback, thinking |
| `annotation` | chunking, atomic record limits, span expansion, summaries, semantic coverage, retries, legacy field extraction |
| `parser` | stop sections, PDF sanitation thresholds, boilerplate margins, blob types, structure/table preservation |
| `vision` | enablement, paths, evidence/annotation/path limits, conversion batches, retries, repairs, unresolved preservation |
| `output` | sidecar writing, failed-workspace policy, public evidence mode, audit version, optional root key/checkpoint |
| `logging` | log level and canonical preview size |

### Current configuration caveats

- The `annotation.contextual_summaries_enabled`,
  `annotation.require_contextual_summaries`, and `annotation.summary_*` keys are
  declared but not read by the current Python implementation. Atomic text and
  visual response schemas currently require a 20-800 character summary.
- `parser.preserve_structural_metadata` is declared but not read; structural
  metadata is currently preserved unconditionally.
- `vision.semantic_coverage_enabled` is declared but not read; visual semantic
  coverage accounting currently always runs. The separate
  `annotation.semantic_coverage_enabled` switch does control text coverage
  retries.
- `output.annotation_evidence_mode: direct_only` is treated as a legacy alias
  for the bounded self-contained public projection. Both accepted values use
  the same current projection code.
- Coordinate quarantine runs after the audit-sidecar metrics snapshot is
  created. Consequently, `DocumentRunResult.metrics` and a configured recovery
  checkpoint include `coordinate_rejections`, and the rejected sidecar contains
  the affected records, but `evidence["metrics"]` currently omits that late
  counter.

## Module map

| Module | Responsibility |
| --- | --- |
| `main.py` | Backend preprocessing, output writing, and workspace lifecycle |
| `pipeline.py` | End-to-end orchestration, cross-modal merge, display, public/audit projection |
| `document_parser.py` | Structural parsing, canonical offsets, tables, and PDF sanitation |
| `text_annotation.py` | Text extraction, normalization, validation, repair, and field support |
| `visual_annotation.py` | Visual evidence extraction, graph/table semantics, conversion, review, and coverage |
| `prompts.py` | Prompt policies and structured text/visual message construction |
| `schemas.py` | Public Pydantic models, internal evidence models, and logic helpers |
| `llm.py` | HTTP calls, structured-output application, parsing, and truncation recovery |
| `config.py` | YAML loading and LLM/vision/retry setting resolution |

## Important invariants

- Clinical values must be supported by eligible evidence.
- One final record represents one atomic clinical statement.
- Source pages are 1-based and bboxes are normalized rectangles.
- Every accepted annotation has a resolvable primary source coordinate.
- Boolean AND/OR/NOT meaning must survive normalization and reconciliation.
- A table row cannot silently inherit the meaning of a sibling row.
- A flowchart action must retain its full decision ancestry.
- Context-only visual units do not become standalone clinical rules.
- Public evidence stays bounded; full traceability stays in the sidecar.
- `display` is presentation-only and never overwrites clinical fields.
