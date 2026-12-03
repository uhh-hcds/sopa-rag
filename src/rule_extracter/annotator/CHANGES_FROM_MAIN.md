# Annotator changes from `main`

This document compares the current working-tree version of
`src/rule_extracter/annotator` with the same directory on the local `main`
branch.

## Comparison baseline

- `main`: `5a99ce69b1342a2ea929aee4230fecfbeda00a62`
- current branch `HEAD`: `35cb0d2dabc65a7ebbfe2a84cd92b2296231d957`
- implementation comparison command: `git diff main -- src/rule_extracter/annotator`,
  with the two documentation files created by this task excluded from statistics
- comparison date: 2026-08-13
- scope: committed branch changes plus the uncommitted annotator changes that
  were present on that date

Before these two README files were added, the directory contained the same 11
implementation/configuration files on both sides. Ten files changed;
`__init__.py` did not. That implementation/configuration diff is 10,333
insertions and 604 deletions.

| File | Added | Removed | Current purpose |
| --- | ---: | ---: | --- |
| `annotation_config.yaml` | 60 | 2 | Runtime policy and limits |
| `config.py` | 31 | 3 | Base, vision, and retry settings |
| `document_parser.py` | 848 | 18 | Structural parsing and PDF-text sanitation |
| `llm.py` | 236 | 31 | Structured LLM calls and truncated-batch recovery |
| `main.py` | 63 | 21 | Backend preprocessing, durable output, and cleanup |
| `pipeline.py` | 1,857 | 93 | Document orchestration, reconciliation, and output projection |
| `prompts.py` | 899 | 94 | Text/visual extraction and repair instructions |
| `schemas.py` | 525 | 30 | Public models plus internal evidence/coverage models |
| `text_annotation.py` | 3,156 | 197 | Atomic text extraction, validation, repair, and provenance |
| `visual_annotation.py` | 2,658 | 115 | Structured visual extraction, graph/table handling, and coverage |
| `__init__.py` | 0 | 0 | Package exports; unchanged |

## Architectural change

On `main`, the annotator followed a comparatively direct path: parse text,
ask for candidate spans, extract one annotation per span, run a simpler visual
pass, deduplicate primarily by annotation signature, and write annotations plus
loosely structured evidence.

The current implementation is a provenance-aware, multi-stage pipeline:

1. Preserve document structure and optionally reconcile converter text with the
   native PDF text layer.
2. Expand candidate spans into complete rule units and allow one rule unit to
   produce multiple atomic annotations.
3. Track every supporting segment and every extracted field's evidence path.
4. Validate, normalize, repair, and coverage-check text and visual batches.
5. Represent visual tables explicitly and derive flowchart paths
   deterministically from node/edge graphs.
6. Reconcile text and visual records using source, action, structural, and
   evidence signals.
7. Project a bounded doctor/RAG-facing annotation while moving full provenance
   into a deduplicated audit sidecar.
8. Preserve partial work through bounded retries, partial-batch recovery,
   atomic file writes, and a recovery checkpoint.

## File-by-file inventory

### `annotation_config.yaml`

Changed defaults:

- Increased `llm.timeout_seconds` from 180 to 300.
- Reduced `annotation.min_section_chars` from 30 to 5.

Added text-annotation controls:

- `max_annotations_per_rule_unit`: sets the requested maximum number of atomic
  records from one source rule.
- `rule_expansion_max_chars`: bounds structural span expansion.
- `supporting_context_chars`: bounds inherited/neighboring context.
- `contextual_summaries_enabled`, `require_contextual_summaries`, and the
  `summary_*` settings declare intended controls for German reviewer summaries.
  They are not currently read by Python; text and visual atomic response models
  require 20-800 character summaries regardless of these values.
- `semantic_coverage_enabled`, `retry_uncovered_structural_groups`, and
  `max_semantic_coverage_retries`: account for and retry unconverted structural
  evidence.
- `batch_retry_token_multiplier` and `batch_retry_max_tokens`: permit one
  bounded token-budget retry without relaxing schema validation.

Added parser controls:

- `stop_at_section_titles` stops both text and visual work at the bibliography.
- `sanitize_with_pdf_text` and `pdf_text_*` settings enable conservative native
  PDF text reconciliation.
- `boilerplate_*` settings detect repeated page headers and footers.
- `preserve_structural_metadata` documents the intended structural behavior,
  but is not currently read; the parser preserves list, parent, scope, table,
  row, and column relationships unconditionally.
- `decompose_tables` emits table rows as addressable text units.
- `suppress_duplicate_table_children` avoids double-emitting a table and its
  already represented children.
- `content_blob_types` explicitly admits text, lists, tables, footnotes,
  captions, table cells, and table rows.

Added output controls:

- `preserve_failed_workspace` retains rendered inputs after failed runs.
- `annotation_evidence_mode` documents the compact public evidence mode.
  `direct_only` is accepted as a backward-compatible alias for the bounded,
  self-contained projection.
- `audit_schema_version` versions the evidence sidecar.

Added visual controls:

- Separate limits for annotations, evidence units, evidence pagination,
  conversion batch size, and flowchart paths.
- Coverage checking and retries for unconverted evidence units. The visual
  `semantic_coverage_enabled` key is currently not consulted, so visual
  coverage accounting always runs.
- Required structured evidence by default, semantic repair, bounded retry token
  settings, and preservation of unresolved evidence.

### `config.py`

- Added `batch_retry_settings()`. It copies the original call settings and only
  raises `max_tokens`, bounded by the configured multiplier and maximum. It
  deliberately does not weaken the response schema or batch-completeness
  requirement.
- Kept base and vision setting resolution compatible with `main`.
- Cleaned whitespace and added the missing final newline.

### `document_parser.py`

The parser changed from mostly flattening converter blobs to preserving a
canonical structural document model.

Identity and structure:

- Added helpers for optional integers, blob IDs, parent IDs, and table IDs.
- `TextItem` construction now carries kind, blob index, item/parent/scope IDs,
  related item IDs, section paths, list hierarchy, and table row/column
  metadata.
- Headers can start sections while explicit `sectionTitle` values remain
  respected.
- Configured stop-section titles terminate parsing; markdown/text inputs now
  receive the same stop-title policy.
- A conservative detector promotes a plain text blob to an orphaned list row
  only when it is geometrically and structurally bracketed by list items.

PDF sanitation:

- Added `PdfTextSanitizer`, which reads the native PDF text layer with PyMuPDF
  when enabled and when `source_pdf_path` is available.
- Converter structure and bounding boxes remain authoritative. Native text
  replaces converter text only when sequence similarity, token overlap, and
  length-ratio checks pass.
- Repeated margin text can be suppressed as running header/footer boilerplate.
- Accepted corrections retain `raw_text`, normalization source, and similarity
  for the audit trail.
- Sanitation failure is non-fatal and falls back to converter text.

Tables and canonical text:

- Added support for multiple converter cell/row layouts and row/column index
  spellings.
- Tables can be decomposed into `table_header` and `table_row` `TextItem`s with
  stable IDs, row headers, and explicit column headers.
- Duplicate child blobs can be suppressed when their content is already
  represented by the parent table.
- Canonical section construction continues to assign exact offsets, now while
  retaining the richer structure and normalization metadata.

### `llm.py`

- Added `TruncatedLLMResponseError` and `IncompleteBatchError`; the latter can
  carry a partially recovered typed batch.
- Added batch-model introspection and recovery of complete inner Pydantic items
  from an otherwise truncated or malformed response.
- Batch responses now require their top-level wrapper (`annotations`,
  `candidates`, or `evidence_units`) when strict completeness is enabled.
- JSON coercion became more conservative: a missing one-field wrapper is added
  only when the returned object clearly resembles one item.
- Added migration of old certainty values: `probable` becomes `conditional` and
  `unclear` becomes `speculative`.
- Text and structured-vision calls inspect `finish_reason`; `length` and
  `max_tokens` are no longer silently accepted as complete batches.
- Raw vision calls can reject truncation explicitly.
- Parse and truncation failures now log useful response diagnostics while
  preserving the existing HTTP session pooling and structured-output modes.

### `main.py`

- Added `_atomic_write_json()`: writes to a sibling temporary file, flushes and
  `fsync`s it, then replaces the destination atomically.
- The backend now passes the source PDF path to the parser for optional native
  text sanitation.
- It configures a per-document recovery checkpoint path.
- Annotation, evidence, and rejected outputs are written atomically.
- A successful run removes its checkpoint and temporary rendered workspace.
- A failed run preserves the workspace by default, or deletes it only when
  configured to do so.
- Updated the local validation example to a different guideline and matching
  output/log filenames.

### `pipeline.py`

This file grew from basic orchestration and signature deduplication into the
document-level control plane.

Input and candidate handling:

- Validates the public schema contract and configuration at startup.
- Extracts document-wide long-form/abbreviation alias pairs for grounded value
  normalization and the audit sidecar.
- Uses structural chunks and strict span batches with bounded retry and partial
  recovery.
- Expands LLM spans to complete list/table rule units.
- If a span batch is empty, parser-labelled list items and table rows may be
  processed as a conservative zero-span fallback; ordinary prose is not.
- Tracks detailed text, retry, repair, coverage, visual, and coordinate metrics.

Reconciliation:

- Replaced exact-signature-only deduplication with source similarity, focus
  offsets, action similarity, statement mode, recommendation compatibility,
  table-row identity, and shared visual-unit signals.
- Prevents merging sibling table rows and records with conflicting dose,
  duration, frequency, or timing qualifiers.
- Chooses a preferred record by validation state, certainty, specificity, and
  modality, then adds only values proven by field support or grounding.
- Preserves recursive Boolean meaning rather than unioning incompatible logic
  trees.
- Updates visual coverage when a visual annotation merges into text.

Public projection and audit output:

- Added bounded public evidence containing direct focus plus only the context
  needed to interpret it.
- Added deterministic `retrieval_text` for embedding/RAG and a traceability
  record with hashes and audit join IDs.
- Added source-location calculation from atomic focus segments, including
  multi-fragment `locations`.
- Annotations with unresolved page/bbox coordinates are quarantined into the
  rejected output instead of aborting and erasing the entire run.
- Added reviewer `display.summary` preservation and derived medical-tag groups.
- Added a normalized audit sidecar with annotation indexes, deduplicated
  evidence segments, visual units, generation events, visual coverage, document
  aliases, and metrics.
- Added recovery-checkpoint writing before the final coordinate invariant.

### `prompts.py`

All prompt families were tightened around atomicity, structure, grounding, and
coverage.

- Added an explicit text batch target with multiple atomic annotations plus a
  semantic coverage report.
- Added contextual-summary rules requiring a standalone German clinical
  summary grounded in the same rule evidence.
- Span selection now asks for the full self-contained clinical logic unit,
  including conditions, negation, timing, endpoints, and exceptions.
- Added structured text context construction: section heading, direct rule,
  nearby supporting segments, structure relationships, stable segment IDs, and
  bounded context selection.
- Joint and field prompts now distinguish subjects, clinical context,
  conditions, action fields, timing, thresholds, preferences, exclusions, and
  nested Boolean logic more explicitly.
- Added batch text extraction and semantic repair prompts.
- Visual prompts now require stable evidence-unit references, table row/cell
  mappings, coverage roles, and complete graph nodes/edges instead of trusting
  model-authored paths.
- Added visual evidence continuation, evidence-to-annotation conversion, and
  semantic repair prompts.
- Page snapshots are treated as bounded layout context, not permission to
  extract unrelated page content.

### `schemas.py`

Public clinical schema changes:

- Added `context.subjects` for the entity described by a non-action statement.
- Changed certainty values from `definite | probable | unclear` to
  `definite | conditional | speculative`.
- Replaced flat `logic.if` and `logic.unless` string lists with recursive
  `LogicExpression` trees supporting `condition`, `all_of`, `any_of`, and
  `not`.
- Added logic normalization, deduplication, empty checks, leaf extraction, and
  combination helpers.
- Added `summary` to drafts and `display` to final annotations.
- Added `SourceRecord.locations` so a source can retain more than one page/bbox
  fragment while `page`/`bbox` remain the primary backward-compatible locator.
- Expanded descriptions for timing, complete spans, and semantic field
  boundaries.

Internal provenance and coverage models:

- Added `EvidenceSegment`, `FieldSupport`, `SemanticCoverage`, and
  `VisualEvidenceCoverage`.
- Added flowchart graph models (`FlowNode`, `FlowEdge`, and
  `FlowPathPredicate`).
- Added `VisualTableCell` and expanded `VisualEvidenceUnit` with IDs, table
  hierarchy, explicit cells, graph data, derived path fields, relationships,
  structure/category IDs, and coverage roles.
- Visual drafts now require evidence-unit IDs and a reviewer summary; visual
  batches include semantic coverage.
- Expanded `TextItem` and `VisualPlaceholder` structural metadata.
- Added a public-contract assertion that checks exact top-level field order and
  rejects mojibake in generated schemas.

### `text_annotation.py`

The former single-record extractor is now an atomic batch extraction and
semantic quality pipeline.

Segmentation and context:

- Chunk boundaries prefer parsed items rather than arbitrary characters.
- Candidate spans can expand across connected list/table items into a complete
  rule unit, within a configured bound.
- Evidence extraction retains normalized/raw text, locators, and structural
  metadata.
- Structured context separates direct, shared, inherited, retrieval-only,
  section, table, list, and document-alias evidence.

Atomic extraction and normalization:

- One source rule can yield several `_AtomicAnnotationDraft`s, each with direct
  `evidence_text` and a required summary.
- Added deterministic normalization for field placement, invalid values,
  duplicated logic, temporal values, generic drug references, mixed action and
  no-action statements, prohibitions, and other common model confusions.
- Added structural table-subject inheritance and consolidation of compatible
  drafts that describe the same atomic focus.

Grounding and validation:

- Added field-by-field support mapping with support modes `explicit`,
  `structural_composition`, `document_normalization`, and
  `uncertain_inference`.
- Added semantic checks for actionability, negation/prohibition, recommendation
  type/strength, timing versus duration/threshold, condition placement,
  Boolean structure, summary/evidence grounding, and completeness.
- Added semantic coverage reconciliation so every reviewed segment is covered,
  declared context-only, or reported unresolved.
- Added targeted retries for uncovered structural groups.
- Added repair calls and evidence-based comparison of the original and repaired
  batches; a repair is accepted only when it improves grounded quality.
- Unresolved issues lower certainty to `speculative` and are retained in audit
  evidence rather than silently discarded.

Recovery and output construction:

- Strict batch calls retry with a bounded larger token budget, then split the
  rule range or retain only completely parsed items when possible.
- Added per-annotation focus evidence, field-support records, coverage events,
  normalization events, and semantic-validation diagnostics.
- `build_final_annotations()` now returns all atomic records; the old singular
  function remains as a compatibility wrapper returning the first.
- The legacy per-field extraction path remains available when joint extraction
  is disabled or returns no drafts.

### `visual_annotation.py`

The visual pass changed from direct image-to-annotation conversion into a
structured evidence-first pipeline.

Discovery and context:

- Visual placeholders now carry stable IDs, structure/parent IDs, section
  paths, and related text segments.
- Visual discovery respects parser stop-section titles.
- Related text context is selected structurally and spatially rather than using
  only broad nearby text.

Structured evidence:

- Visual evidence extraction has strict wrapper/truncation handling, bounded
  retry, partial recovery, pagination, stable ID assignment, and coverage-role
  classification.
- Table evidence binds row paths, row headers, column headers, cell values,
  units, and footnotes explicitly.
- Conversion isolates semantic table rows and retries any draft that merges
  multiple rows.
- Flowcharts are extracted as nodes and directed edges. Python derives bounded
  terminal paths and path predicates, rejects model-authored incomplete paths,
  and composes continuations across related graph fragments.

Conversion, review, and coverage:

- Evidence units are converted to annotation drafts in small structural
  batches; uncovered rule units are retried with their related context.
- A direct visual-annotation fallback is available only when structured visual
  evidence is not required.
- Draft review applies the same text semantic validation and certainty policy,
  plus visual grounding, unit-reference, table-row, modality, and full
  flowchart-ancestry checks.
- Text-context-only, context-only, and incomplete-flowchart annotations are
  suppressed.
- Unresolved clinical rule evidence can be preserved as a conservative
  speculative annotation without inventing action semantics.
- Every visual evidence unit ends as `new_annotation`, `linked_to_existing`,
  `context_only`, `excluded`, or `unresolved`; unresolved units are also sent to
  the rejected sidecar.

## Compatibility and externally visible differences

- Final annotations add `display` and source `locations`.
- `context` adds `subjects`.
- `recommendation.certainty` uses new values; legacy LLM responses are migrated
  during parsing, but downstream consumers must accept the new serialized
  values.
- `logic.if` and `logic.unless` are objects, not arrays. This is the largest
  downstream schema migration.
- Public evidence is now intentionally bounded and contains derived
  `retrieval_text` and `traceability` items. Full provenance belongs in the
  evidence sidecar.
- The sidecar format changed to `annotation-audit-v1` and is normalized around
  annotation IDs, evidence segment IDs, visual unit IDs, and generation event
  IDs.
- Records without a resolvable 1-based page and normalized bbox are rejected at
  the final boundary.
- Backend output writes are atomic, failed preprocessing workspaces are
  recoverable by default, and successful runs clean them up.

## Uncommitted annotator changes included in this comparison

At comparison time, the working tree contained an additional 216 insertions and
24 deletions beyond `HEAD` in five annotator files:

- `annotation_config.yaml`: bibliography stopping and failed-workspace
  preservation defaults.
- `document_parser.py`: shared stop-title handling for JSON and markdown/text.
- `main.py`: atomic outputs, recovery checkpoint wiring, and conditional
  workspace cleanup.
- `pipeline.py`: per-record coordinate quarantine and recovery checkpoint
  emission.
- `visual_annotation.py`: visual discovery now honors parser stop titles.

These changes are part of the current behavior documented here.
