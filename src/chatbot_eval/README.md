# Chatbot Evaluation

For the current two-metric paper evaluation and matched-condition Venn, use
[answer metrics and comparison](METRICS_README.md).

For the paper, use the unified [Docling and annotation evaluation guide](PAPER_README.md).
For reference-based answer scoring shared with the no-context experiment, see
the [LLM judge guide](JUDGE_README.md).
It contains the common setup, `paper_runner --mode baseline`,
`paper_runner --mode rag`, database snapshot commands and paired comparison.
See [baseline results](../../docs/paper_baseline/baseline_results.md) for the
completed document-text experiment and [Paper Evaluation](../../docs/paper_evaluation.md)
for the common manual rubric.

The rest of this README documents the **historical final-presentation runner**.
Its reliability score and UI-style fallback citations are not the paper metrics;
do not mix its outputs with `paper_runner` results.

This package evaluates the clinical annotation chatbot with a PDF-based ground-truth Q&A workbook.

The current official workbook is:

```text
data/ground_truth/rag_ground_truth_qa.xlsx
```

The evaluation package is separate from the chatbot runtime. It is designed to test retrieval quality, citation quality, grounding, and model behaviour before showing the chatbot to UKE doctors.

## Evaluation Flow

```text
Ground-truth Q&A row
-> retrieve context from the same chatbot index used by the UI
-> optionally call the configured model endpoint
-> score retrieval, citations, and grounding
-> write JSON, CSV, Markdown, and PDF reports
```

## Files

| File | Purpose |
|---|---|
| `ground_truth.py` | Loads `.xlsx` or `.csv` ground-truth rows and maps flexible column names into one internal model. |
| `runner.py` | Main CLI runner. Builds indexes, runs questions, calls the model unless `--retrieval-only` is used, and writes all outputs. |
| `metrics.py` | Calculates automatic RAG reliability metrics. |
| `retrieval_audit.py` | Explains likely causes when retrieval misses the expected document/page. |
| `pdf_report.py` | Generates the one-page visual PDF report with circular score indicators. |

## Quick Retrieval-Only Test

Use this when the model endpoint is down or you only want to check retrieval:

```bash
python -m src.chatbot_eval.runner \
  --ground-truth data/ground_truth/rag_ground_truth_qa.xlsx \
  --db uke_database.db \
  --output outputs/chatbot_eval \
  --top-k 10 \
  --limit 10 \
  --retrieval-only
```

## Full Model Test

On the GPU setup, pass the model endpoint explicitly:

```bash
CHATBOT_API_URL="http://ltgpu3:8001/v1/chat/completions" \
CHATBOT_MODEL="medgemma-4b" \
CHATBOT_TOP_K=10 \
CHATBOT_MAX_TOKENS=512 \
CHATBOT_INPUT_CHAR_BUDGET=4500 \
CHATBOT_FALLBACK_CITATION_LIMIT=5 \
CHATBOT_LLM_RETRIES=3 \
PYTHONIOENCODING=utf-8 \
python -m src.chatbot_eval.runner \
  --ground-truth data/ground_truth/rag_ground_truth_qa.xlsx \
  --db uke_database.db \
  --output outputs/chatbot_eval \
  --top-k 10
```

## Outputs

Each run creates a timestamped folder:

```text
outputs/chatbot_eval/run_YYYYMMDD_HHMMSS_microseconds/
```

Inside it:

| File | Purpose |
|---|---|
| `results.json` | Full structured result for every question. |
| `results.csv` | Spreadsheet-friendly results with automatic metrics and blank manual review columns. |
| `summary.json` | Aggregate metrics and run metadata. |
| `report.md` | Human-readable text summary with weakest cases and retrieval audit. |
| `report.pdf` | One-page visual report for presentation/review. This is generated automatically on every run. |

Generated outputs are ignored by Git.

## Metrics

The primary score is `auto_rag_reliability_score`, also mirrored as `auto_overall_score` for backwards compatibility.

It is the average of:

| Metric | Meaning |
|---|---|
| `auto_retrieval_score` | 1.0 when retrieval finds the expected document/page, otherwise 0.0. |
| `auto_citation_accuracy` | How well the returned citations match the expected document/page. |
| `auto_grounding_score` | Whether the answer is supported by citations or safely says no information was found. |

This deliberately avoids lexical answer overlap because wording can differ even when the answer is clinically grounded.

## Retrieval Miss Audit

When retrieval misses the expected source, `retrieval_audit.py` adds diagnostic columns:

- `expected_doc_in_rag`
- `expected_page_in_rag`
- `expected_section_in_rag`
- `best_expected_text_overlap`
- `best_matching_annotation_id`
- `best_matching_annotation_page`
- `auto_retrieval_issue`

These fields help distinguish real retrieval-ranking problems from ground-truth rows that point to content not represented in `rag_export_ready`.

## Manual Review

The automatic metrics are triage metrics. The CSV keeps blank columns for final human review:

```text
manual_correctness
manual_completeness
manual_citation_accuracy
manual_hallucination_check
manual_notes
```

Use these columns for final reporting when model answers need clinical judgement.

## Requirements

Install core dependencies before running:

```bash
pip install -r requirements-core.txt
```

`openpyxl` is required for Excel input and `reportlab` is required for PDF report generation.
