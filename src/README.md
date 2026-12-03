# Source Pipeline

`src/` contains the backend processing code that turns an uploaded PDF into UI-ready annotations, evidence, logs, and highlighted page images.

The central file is:

```text
src/orchestrator.py
```

The orchestrator is called by `main.py` after a user uploads a PDF from the dashboard. It connects all backend pipeline parts in one ordered flow.

## End-to-End Flow

```text
UI upload
  |
  v
main.py
  |-- saves PDF to uploads/
  |-- inserts documents row with status = processing
  `-- starts background task
        |
        v
src/orchestrator.py
  |-- registers PDF in pdf_documents
  |-- calls src/converter/pdf_to_json_md.py
  |-- calls src/rule_extracter/annotator/main.py
  |-- syncs annotated JSON into ai_annotations
  |-- calls app/pdf_highlighter.py logic
  |-- saves highlight summary path in pdf_documents
  `-- marks documents.status = processed
```

If any stage fails, the orchestrator marks the document as `failed` and writes the traceback to `audit_logs`.

## Orchestrator Stages

### 1. PDF Registration

The upload route in `main.py` saves the raw PDF and creates a `documents` row. The orchestrator then creates or updates the matching `pdf_documents` row.

```text
uploads/
`-- <document_key>.pdf
```

Database effects:

```text
documents
`-- id = <document_key>, status = processing

pdf_documents
`-- document_id = <document_key>
    pdf_name
    pdf_path
    pdf_type
    is_deleted = 0
```

### 2. PDF Conversion

The orchestrator calls:

```text
src/converter/pdf_to_json_md.py
```

This converts the PDF into Docling-style JSON/Markdown and extracts images.

```text
data/conversion_output/
|-- <document_key>.json
|-- <document_key>.md
`-- images/
    `-- <document_key>/
        |-- p001_img001.png
        |-- p001_img002.png
        `-- ...
```

After conversion succeeds, `pdf_documents.converted_json_path` is saved.

### 3. Rule Extraction

The orchestrator calls the backend annotation entrypoint:

```text
src/rule_extracter/annotator/main.py
```

Specifically, it calls `run_backend_annotation(...)` and passes:

```text
pdf_path
converted_json_path
docling_output_dir
annotated_json_path
evidence_json_path
rejected_json_path
annotation_log_path
document_type
```

The rule extractor writes:

```text
annotated/
|-- annotation/
|   `-- <document_key>.json
|-- evidence/
|   `-- <document_key>.json
|-- rejected/
|   `-- <document_key>.json
`-- log/
    `-- <document_key>.log
```

Meaning of each file:

```text
annotation/<document_key>.json
`-- final extracted rules in structured JSON

evidence/<document_key>.json
`-- bounding boxes and source evidence for each rule

rejected/<document_key>.json
`-- candidates or sections that were skipped/rejected

log/<document_key>.log
`-- rule extraction log, warnings, validation repair attempts, final counts
```

After these files exist, the orchestrator saves their paths in `pdf_documents`.

### 4. Database Sync

The UI does not read `annotated/annotation/*.json` directly. It reads from SQLite.

So after rule extraction, the orchestrator imports the generated annotations into:

```text
ai_annotations
```

For each extracted rule, the orchestrator stores:

```text
id = <document_key>_<annotation_id>
document_id = <document_key>
recommendation_type
annotation_data
evidence_data
```

This is what `/api/documents/{doc_id}/annotations` returns to the frontend.

### 5. Highlight Generation

After the annotation JSON and evidence JSON are synced, the orchestrator generates highlighted PDF/page outputs using the same core logic as:

```bash
python -m app.cli highlight-document \
  --annotated-dir annotated \
  --document-key <document_key> \
  --pdf uploads/<document_key>.pdf \
  --output-dir outputs/annotations_highlights
```

The output tree is:

```text
outputs/annotations_highlights/
`-- <document_key>/
    |-- highlighted_recommendations.json
    `-- rec/
        `-- <annotation_id>/
            |-- <pdf>_<annotation_id>_highlighted.pdf
            |-- <pdf>_<annotation_id>_page_001.png
            `-- <pdf>_<annotation_id>_highlight.json
```

The most important file is:

```text
outputs/annotations_highlights/<document_key>/highlighted_recommendations.json
```

The UI reads this summary to map each annotation ID to its highlighted page images.

After highlight generation succeeds, the orchestrator saves:

```text
pdf_documents.highlight_summary_path
```

## Complete Output Tree For One Uploaded PDF

For `document_key = 4_test`, a successful run creates:

```text
uploads/
`-- 4_test.pdf

data/conversion_output/
|-- 4_test.json
|-- 4_test.md
`-- images/
    `-- 4_test/
        `-- ... extracted images ...

annotated/
|-- annotation/
|   `-- 4_test.json
|-- evidence/
|   `-- 4_test.json
|-- rejected/
|   `-- 4_test.json
`-- log/
    `-- 4_test.log

outputs/annotations_highlights/
`-- 4_test/
    |-- highlighted_recommendations.json
    `-- rec/
        |-- rec_001/
        |   |-- 4_test_rec_001_highlighted.pdf
        |   |-- 4_test_rec_001_page_001.png
        |   `-- 4_test_rec_001_highlight.json
        |-- rec_002/
        |   `-- ...
        `-- ...
```

## Database Fields In `pdf_documents`

`pdf_documents` is the pipeline bookkeeping table. It stores paths only after files exist.

```text
pdf_documents
|-- document_id
|-- pdf_name
|-- pdf_path
|-- pdf_type
|-- converted_json_path
|-- annotated_json_path
|-- evidence_json_path
|-- rejected_json_path
|-- annotation_log_path
|-- highlight_summary_path
`-- is_deleted
```

`is_deleted` mirrors `documents.is_deleted` when the user deletes a document in the UI.

## Runtime Configuration

The rule extractor uses:

```text
src/rule_extracter/annotator/annotation_config.yaml
```

This file is ignored by git because it is environment-specific. On the LT server, it should point to the OpenAI-compatible VLM endpoint.

Current port split:

```text
VLM/model server: http://127.0.0.1:8000/v1/chat/completions
FastAPI UI:       http://127.0.0.1:8080
```

## Common Issues

### Highlights Not Yet Generated

This means the UI found evidence bounding boxes but did not find usable highlight images in:

```text
outputs/annotations_highlights/<document_key>/highlighted_recommendations.json
```

For new uploads, the orchestrator should create this automatically. For older documents, run:

```bash
python generate_highlights.py
```

`generate_highlights.py` skips documents that already have usable highlight outputs.


### Semantic Validation Warnings

Warnings like this are quality-control warnings from the rule extractor:

```text
explicit timing is present but timing is empty
```

They mean the model selected text containing timing/frequency information but returned incomplete structured JSON. The extractor tries to repair the candidate. If repair fails, the candidate is rejected or excluded. These warnings do not necessarily mean the whole pipeline failed.
