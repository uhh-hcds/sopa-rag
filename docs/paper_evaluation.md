# Paper evaluation: document baseline versus annotation RAG

## Research question

For the current shared setup and exact commands for both arms, use
[PAPER_README.md](../src/chatbot_eval/PAPER_README.md). This document covers the
methodology and manual rubric; it is not a separate evaluation implementation.

Does using extracted/reviewed annotations improve answers compared with supplying
the original Docling document text to the same model? Improvement is a hypothesis,
not a required outcome. Retain errors, refusals and neutral/worse results.

The old UI and evaluation runner remain available. The paper runner uses the
production retriever, but a common JSON answer prompt in both arms. It is a
controlled context comparison, not an exact replay of the UI answerer (which
adds fallback citations and trims context). The previous 93% reliability score
is not a clinical accuracy result and must not be relabelled as a paper result.

See [Pilot and Full-Corpus Evaluation](paper_pilot.md) for the historical
five-question pilot and its experimental limitations.

## Modules

| Module | Purpose |
|---|---|
| `paper_context.py` | Read original Docling pages, convert zero-based page indices to physical pages, pack fixed context windows without dropping text. |
| `paper_model.py` | Common prompt, endpoint check, model requests, strict JSON parsing and citation validation. |
| `paper_runner.py` | Baseline/RAG orchestration, provenance, checkpoints, CSV/JSON/Markdown/PDF reports. |
| `paper_compare.py` | Paired comparison and completed manual rating aggregation. |
| `tests/test_paper_evaluation.py` | Offline fixtures; these responses are not scientific results. |

## Setup and first test

From repository root with the virtual environment activated:

```bash
python -m pip install -r requirements-core.txt
curl --max-time 10 http://ltgpu3:8001/v1/models
python -m src.chatbot_eval.paper_runner --mode baseline --prepare-only --overflow windowed --json-mode prompt --timeout 300
python -m src.chatbot_eval.paper_runner --mode baseline --limit 1 --overflow windowed --json-mode prompt --timeout 300
python -m src.chatbot_eval.paper_runner --mode rag --db PATH_TO_EXPERIMENT_SNAPSHOT.db --limit 1 --overflow windowed --json-mode prompt --timeout 300
```

Preparation does not need a model or open the annotation database; it creates
reports labelled PREPARATION ONLY and saves planned context windows.
Real runs check the model endpoint before generation.

With the current five exports, preparation produced 54 windows per question at
10,000 characters (including 69-page and 86-page documents). All 80 questions
therefore require at least 4,320 window calls plus synthesis calls. A one-question
all-corpus test is still 54 calls. For a quick trial, use an explicitly declared
small-document experiment with its matching workbook subset, not a reference-page
shortcut. Check the prepared manifest before starting a full run.

Defaults: workbook `data/ground_truth/rag_ground_truth_qa.xlsx`, documents
`data/conversion_output`, database `uke_database.db`, MedGemma at
`http://ltgpu3:8001/v1/chat/completions`, top-k 10, temperature 0, no client output
cap (server limits apply), JSON schema mode, 10,000 context characters and
180-second timeout. The shared experiment commands explicitly select
`--json-mode prompt --timeout 300` for endpoint compatibility and use the
same settings in both arms. All have explicit CLI options (`--help`).
CHATBOT_API_URL and CHATBOT_MODEL also work.

## Context and fairness

- Baseline supplies all JSON documents in stable file/page order. No SQL, no
  ranking, no filtering using the expected document, answer or page.
- Textual blobs, including textual tables, are included. Image/picture blobs
  are excluded and counted in the manifest. Image-only table/diagram evidence
  is unavailable to this text-only baseline; disclose this limitation.
- The default `--overflow error` explicitly fails a case if context needs more
  than one window. No silent truncation.
- Every context window is split into fixed 50-word spans with 10-word overlap,
  independent of the question or reference answer. An extraction-only JSON
  prompt selects span IDs, or an empty list if none answer the question. The
  program validates IDs and copies the corresponding original source excerpts.
  Invalid output receives one format-only retry. Unresolved out-of-range IDs are
  recorded and discarded while valid selections can remain; other unrecoverable
  format failures remain errors. If evidence exceeds the final budget,
  hierarchical model ranking keeps up to two original excerpts per group (one
  for groups below four) until they fit. This is explicit lossy selection and
  can discard relevant content; the entire selection audit is saved. One final
  synthesis uses the resulting excerpts. Selection relevance still requires evaluation. This same
  selection/synthesis protocol is used in both
  arms, including a single-window context. `--overflow windowed` permits the
  exhaustive multi-window scan; it never ranks windows using reference answers.
  This is an exhaustive window-and-synthesis protocol, not one full-document
  call. It can require many calls per question. Preparation saves the count.
- If consolidation cannot shrink the evidence, fails validation, or exceeds 12
  levels, the case fails visibly. No arbitrary character truncation is used.
  Increase budgets only within the deployed model capacity.
- Character budgets are not token counts. Prompt/question overhead and output
  consume context too. Server context-limit failures are retained as errors.
- RAG uses the existing indexer/retriever over `rag_export_ready`. Eligibility
  includes `default` rules: these are not necessarily human-reviewed. Acceptance
  counts and eligible view contents are saved for each RAG run.
- Use identical questions, model weights/version, generation parameters, context
  budgets and overflow protocol in both arms. The model alias does not prove
  identical weights; coordinate with the model host and record deployment changes.
- Indexing updates derived DB tables. Use a consistent SQLite backup for a frozen
  experiment; do not copy a live database file without its SQLite backup mechanism.
- Each question starts without conversation history. Ground-truth answers and
  reference pages are used for evaluation only, never injected into prompts.

## Outputs

Each `outputs/paper_evaluation/{mode}_...` run contains a ground-truth copy,
`manifest.json`, `prompt.txt`, `extraction_prompt.txt`, `results.csv`, `results.json`, `summary.json`,
`report.md` and `report.pdf`. Reports checkpoint after each completed question.
Each case folder stores input context, full model requests, raw responses,
token usage, finish reason, parsing failures and result. Manifests retain input,
prompt and code hashes, git state, model metadata and experimental settings.
RAG also saves `eligible_annotations_snapshot.json` and acceptance counts.

No fallback citations are created. No combined RAG reliability score is used.

| Automatic diagnostic | Meaning |
|---|---|
| `legacy_citation_accuracy` | Original citation scoring function on references actually returned by the model. |
| `legacy_grounding_proxy` | Original grounding function: citation presence and predefined refusal phrases, not semantic support. |
| `expected_source_match` | Reuses legacy best-citation heuristic: correct document+page 1; document only 0.7; page only 0.4; otherwise 0. Only citations matching supplied context count. |
| `citation_source_validity` | Fraction matching document, page and annotation ID in supplied context. |
| `citation_quote_validity` | Fraction with literal quotes present in the matching source after whitespace normalization. Does not establish semantic entailment. |
| `retrieval_hit` | Expected document/page among retrieved annotations; N/A for baseline. |

Errors remain in the diagnostic denominators. Errors and abstentions are also
reported separately. These checks do not measure medical correctness or prove
absence of hallucinations.
The old UI could attach fallback citations; those are disabled for both arms here.
Compare newly run arms, not these scores against the final-presentation report.

## Common manual rubric

Complete the same columns in each run's `results.csv`, preferably blinded to
arm and in randomized order. Keep missing reviews blank.

| Column | 1 / 0.5 / 0 |
|---|---|
| `manual_correctness` | Correct / partly correct / incorrect or no usable answer. |
| `manual_completeness` | All required facts and conditions / partly complete / none. |
| `manual_citation_accuracy` | Evidence supports all clinical claims / partly / unsupported or absent. |
| `manual_hallucination_check` | No unsupported claims / mixed support / material unsupported claims. |
| `manual_notes` | Reviewer comments, missing conditions, source and refusal reasons. |

A safe refusal can score 1 for absence of unsupported claims and 0 for
correctness/completeness on an answerable question. Review ambiguous ground truth
against PDFs before freezing it. If questions were used for prompt tuning,
disclose this and do not claim an independent held-out evaluation.

## Full runs and paired comparison

Remove `--limit` after inspecting one real answer. Substitute the output folders
printed by the commands:

```bash
python -m src.chatbot_eval.paper_runner --mode baseline --overflow windowed --json-mode prompt --timeout 300
python -m src.chatbot_eval.paper_runner --mode rag --db PATH_TO_EXPERIMENT_SNAPSHOT.db --overflow windowed --json-mode prompt --timeout 300
python -m src.chatbot_eval.paper_compare --baseline outputs/paper_evaluation/BASELINE_RUN --rag outputs/paper_evaluation/RAG_RUN
```

The comparison rejects different workbooks, prompts, generation settings,
context protocols or question sets. It produces `paired_results.csv`,
`comparison.json` and `comparison.md`. It aggregates automatic diagnostics and
manual ratings only for completed pairs, stating the paired sample size. Missing
ratings produce null rather than invented scores. Positive deltas favour RAG.

For a separately reviewed PDF, explicitly prepare a workbook subset, document
folder and consistent DB snapshot for that experiment. Apply the same question
subset to both arms and keep this separate from the all-document experiment.
Figures and statistical analyses require completed results and reviews.

## Offline verification

```bash
python -m unittest discover -s tests -v
```
