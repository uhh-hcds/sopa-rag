# Chatbot Ground Truth Evaluation

This module tests the clinical chatbot against the semester ground-truth Q&A file:

```text
data/ground_truth/rag_ground_truth_qa.xlsx
```

It is meant for systematic testing before UKE doctors review the final chatbot.

Implementation-level documentation lives in:

- `src/chatbot/README.md` for the runtime chatbot.
- `src/chatbot_eval/README.md` for the evaluation runner and reports.

## What It Tests

For every Q&A row, the runner:

1. reads the question and expected answer from the Excel file,
2. retrieves context from the chatbot index built from `rag_export_ready`,
3. optionally calls the configured model endpoint,
4. stores the chatbot answer and citations,
5. calculates lightweight automatic metrics,
6. writes JSON, CSV, Markdown, and visual PDF report outputs.

The automatic metrics are only triage signals. Final clinical correctness should still be reviewed manually.

## Command

From the repository root:

```bash
python -m src.chatbot_eval.runner \
  --ground-truth data/ground_truth/rag_ground_truth_qa.xlsx \
  --db uke_database.db \
  --output outputs/chatbot_eval \
  --top-k 8
```

On the university GPU setup, pass the active model endpoint explicitly:

```bash
CHATBOT_API_URL="http://ltgpu3:8001/v1/chat/completions" \
CHATBOT_MODEL="medgemma-4b" \
python -m src.chatbot_eval.runner \
  --ground-truth data/ground_truth/rag_ground_truth_qa.xlsx \
  --db uke_database.db \
  --output outputs/chatbot_eval \
  --top-k 8
```

For a quick check without calling the model:

```bash
python -m src.chatbot_eval.runner \
  --ground-truth data/ground_truth/rag_ground_truth_qa.xlsx \
  --db uke_database.db \
  --output outputs/chatbot_eval \
  --limit 10 \
  --retrieval-only
```

## Outputs

Each run creates a timestamped folder:

```text
outputs/chatbot_eval/run_YYYYMMDD_HHMMSS/
```

Inside it:

| File | Purpose |
|---|---|
| `results.json` | Full structured result for every question. |
| `results.csv` | Spreadsheet-friendly table with answers, citations, metrics, and blank manual review columns. |
| `summary.json` | Aggregate metrics for the run. |
| `report.md` | Human-readable summary with weakest cases and errors. |
| `report.pdf` | One-page visual report with circular score indicators for presentation/review. |

## Metrics

| Metric | Meaning |
|---|---|
| `auto_citation_accuracy` | Whether citations match the expected document and page. |
| `auto_grounding_score` | Whether the answer is cited or safely says no information was found. |
| `auto_retrieval_hit` | Whether retrieval found the expected document/page before generation. |
| `auto_retrieval_score` | Numeric form of `auto_retrieval_hit`, used in the RAG reliability score. |
| `auto_retrieval_issue` | Likely reason when retrieval did not return the expected document/page. |
| `auto_rag_reliability_score` | Primary automatic score: average of retrieval score, citation accuracy, and grounding score. |
| `auto_overall_score` | Same as `auto_rag_reliability_score` for backward compatibility with older reports. |

The score focuses on the core RAG requirements: retrieving the expected
annotation context, citing the right source, and staying grounded in the
approved RAG content.

The chatbot also returns retrieved-source fallback citations. If the model
answers but does not format inline references reliably, the backend still
attaches the top retrieved annotation sources so the UI can display the
document, page, and annotation IDs used as supporting context. Model-selected
citations are marked with `citation_origin = "model"` and fallback sources with
`citation_origin = "retrieval_fallback"`.

The CSV also includes blank manual columns:

```text
manual_correctness
manual_completeness
manual_citation_accuracy
manual_hallucination_check
manual_notes
```

These are for human review and final reporting.

## Retrieval Miss Audit

When `auto_retrieval_hit` is false, the runner compares the ground-truth source metadata against `rag_export_ready` and adds diagnostic columns:

| Column | Meaning |
|---|---|
| `expected_doc_in_rag` | Whether the expected document exists in the RAG-ready view. |
| `expected_page_in_rag` | Whether the expected document/page has at least one eligible annotation. |
| `expected_section_in_rag` | Whether a similar section label exists in that document. |
| `best_expected_text_overlap` | Best token overlap between the expected answer and eligible annotations in the same document. |
| `best_matching_annotation_id` | Closest eligible annotation found in the expected document. |
| `best_matching_annotation_page` | Page of that closest eligible annotation. |

This is useful for separating likely ground-truth issues from retrieval-ranking issues.

## Important Assumption

The runner uses the same chatbot indexing contract as the UI: the search index is built from `SELECT * FROM rag_export_ready`. This means rejected rules, unresolved conflicts, unfinished edits, and deleted documents are not used as chatbot context.
