# Document-text baseline: verified results

## Run and provenance

This is the completed 80-question baseline created on 12 November 2026 at
17:24:05 UTC, not the earlier failed runs or the one-question smoke test.
The supplied archive `paper_baseline_results.tar.gz` contains `summary.json`,
`results.json`, `results.csv`, `manifest.json`, `report.md`, and `report.pdf`.

- Archive SHA-256: `1cadfead432f50abc264418f09b7055e9e86fea432dc3305cd9e110216d49981`.
- Evaluator commit: `b1a83490ff1cdbc237e69599d4ffa5caa8676269`.
- Protocol: `source_span_ids_hierarchical_top2_v5_invalid_id_audit`.
- Backend model: `google/medgemma-4b-it`; API alias: `medgemma-4b`.
- Temperature: 0; prompt-based JSON; evidence output budget: 256 tokens.
- Final synthesis: no client-imposed output-token cap; server limits still apply.
- All five Docling documents, 165 text-bearing pages, 54 planned windows per
  question, 10,000-character source budget. No annotation database retrieval.
- All 80 question IDs are unique. The local workbook and all five Docling input
  hashes match the supplied manifest.

All five summary metric means were independently recomputed from the 80 rows.
All 85 returned citation records were revalidated against the matching local
Docling corpus; their source/quotation flags agree with the supplied results.
The archive does not contain the per-case model-call traces, so this check does
not independently reconstruct extraction, consolidation, or final model calls.
The manifest reports a dirty working tree; use its input/code hashes as well as
the commit ID when describing reproducibility.

## Overall results

| Item | Result |
|---|---:|
| Attempted questions | 80 |
| Non-abstaining answers without execution error | 71 (88.75%) |
| Abstentions | 7 (8.75%) |
| Execution errors | 2 (2.50%) |
| Questions with unresolved selection warnings | 4 (5.00%) |
| Answers without selection warnings | 68 (85.00%) |
| Mean weighted source agreement | 0.6325 |
| Mean citation source validity | 0.7750 |
| Mean quotation validity | 0.6780 |

Four warning cases comprise three answered questions and one failed question;
they are not a fourth mutually exclusive outcome category. "Answered" denotes
technical completion, not a correct answer.

The three means include all 80 questions, including errors and abstentions.
For citation fractions, a question without citations contributes zero.
No overall reliability composite or clinical correctness score is computed.
Retrieval hit rate is not applicable to this all-document windowed baseline.

Source-agreement score distribution: 40 questions scored 1, 14 scored 0.7,
two scored 0.4, and 24 scored 0. Thus **40/80 (50%)** had at least one citation
matching the expected document and page. The mean 0.6325 is weighted source
agreement, not 63.25% correct answers or 63.25% exact source matches.

There were 62 questions with citations and nine non-abstaining answers without
citations. All 85 returned references point to a document/page present in the
input corpus; 74/85 (87.06%) contain a literal quote after whitespace
normalization. Those reference-level fractions are not the question-level
macro-averages in the table and must not be substituted for them.

The saved per-question times sum to 5,736.884 seconds (95.61 minutes); the median
is 62.575 seconds. These are cumulative case times, not independently measured
end-to-end wall-clock duration. Recorded totals: 6,860 logical model calls,
6,882 HTTP model requests including 22 format retries, and 2,506 consolidation
calls. These are observed counts, not the 4,320 planned initial-window calls.

## Per-document descriptive breakdown

The evaluation queried the whole corpus for every question. These groups are
based on each question's expected source, not separate document-restricted runs.

| Expected source | Cases | Answered | Abstained | Errors | Source agreement | Citation validity | Quotation validity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lung surgery SOP | 15 | 12 | 3 | 0 | 0.4533 | 0.7333 | 0.6000 |
| Esophageal resection SOP | 15 | 12 | 2 | 1 | 0.4000 | 0.5333 | 0.5111 |
| Hydrocortisone SOP | 10 | 9 | 0 | 1 | 0.5700 | 0.6000 | 0.5714 |
| Preoperative evaluation guideline | 25 | 23 | 2 | 0 | 0.8080 | 0.8800 | 0.7543 |
| Neuraxial/antithrombotic guideline | 15 | 15 | 0 | 0 | 0.7933 | 1.0000 | 0.8667 |

## Explicit failures and review queue

- `PDF_GT_QA_0017`: extraction window 8 failed JSON parsing after the allowed
  format retry (`Expecting ',' delimiter`); no final answer.
- `PDF_GT_QA_0038`: synthesis ended with `finish_reason=length`; incomplete
  output was rejected. A server output/context limit remains possible even
  though the client sends no final-answer token cap. Per-call traces are needed
  to establish the precise server-side cause.
- Abstentions: `PDF_GT_QA_0003`, `0006`, `0014`, `0022`, `0026`, `0047`, `0063`
  (all IDs use the `PDF_GT_QA_` prefix).
- Unresolved selection warnings: `PDF_GT_QA_0001`, `0019`, `0031`, `0038`.
- Non-abstaining answers with no citations: `PDF_GT_QA_0009`, `0019`, `0020`,
  `0024`, `0029`, `0031`, `0032`, `0033`, `0049`.
- At least one non-literal quotation: `PDF_GT_QA_0010`, `0012`, `0027`, `0034`,
  `0045`, `0054`, `0059`, `0065`, `0067`, `0069`.

All manual review fields remain blank. Do not replace them with the technical
scores or report a medical pass rate from this archive.

## What answer inspection shows

The following are source/reference comparisons, not a clinical expert review:

1. `PDF_GT_QA_0061` asks about SGLT-2 inhibitor interruption for medium/high-risk
   surgery. The saved reference and the matching Docling page state at least
   72 hours. The answer instead gives the low-risk interval of 24, preferably
   48 hours, and cites that low-risk sentence on the same page. All three
   citation diagnostics score 1. This is a direct counterexample to treating
   source metadata or quote validity as question-specific correctness.
2. `PDF_GT_QA_0008` asks how anesthesia is continued in lung surgery. The saved
   reference names TIVA, but the answer lists general perioperative measures
   from the correct page. All three citation diagnostics again score 1.
3. `PDF_GT_QA_0016` asks for the esophageal-surgery care pathway; the reference
   names ERAS. The answer instead supplies an aspirin regimen and cites a
   bibliography entry in another document. Source/quote membership checks pass,
   while expected-source agreement is 0. A real quotation need not support the
   generated regimen.

Several expected-answer cells are truncated or contain surrounding text; this
was already a known dataset limitation, not evidence that every disagreement
is a model error. In particular, the manifest flags `PDF_GT_QA_0079` because its
expected physical page has no text in the Docling corpus. It remains included
in the reported denominator. A full PDF-grounded reference review is pending;
do not change the workbook after seeing these results without versioning it and
rerunning both experimental arms under the same revised protocol.

## Comparison and interpretation

The annotation experiment must use the same workbook, model/settings,
evaluator protocol and metric definitions. Record the database snapshot and review state.
Do not label default-eligible annotations as doctor-confirmed.

For comparative figures, use question-level macro-averages for both
arms and a separate outcome chart (71 answered / 7 abstained / 2 errors here).
Selection warnings can be a separate overlay/count, not another outcome slice.
An exact-source bar may show 40/80, clearly distinguished from weighted source
agreement. No annotation gains, statistical significance, clinical accuracy,
or hallucination-free claims can be inferred from this baseline alone.

Do not tune scores, drop failures, add fallback citations, or change the
evaluation protocol for only one arm to improve the comparison. The next
necessary scientific step is matched annotation evaluation plus human review
of correctness, completeness, citation relevance, and unsupported claims.
