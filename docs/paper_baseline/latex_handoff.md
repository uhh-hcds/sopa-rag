# Evaluation LaTeX reference

## Where to insert

Use `evaluation_opening.tex` immediately after the manuscript's existing
`\section{Evaluation}\label{sec:SEvaluation}`, replacing only the first filler
paragraph. Alternatively upload it beside the main .tex and insert
`\input{evaluation_opening}` at that location. Do not add another Evaluation
section. The existing annotator and chatbot evaluation subsections stay intact.
When pasting manually, copy only from `\paragraph{QA evaluation setup.}`
through `\end{table}`. The surrounding conditional code provides the standalone
editor preview and is unnecessary in the main manuscript.
No package additions or bibliography entries are needed: the supplied preamble
already includes booktabs and tabularx.

The source contains the evaluation methods, baseline results and comparison table.
The baseline paragraph and Docling column now use the completed 12 November run;
see [baseline_results.md](baseline_results.md) for the verified analysis.
The Annotations column requires the matched annotation evaluation results.
The table uses `\columnwidth` to fit one column in a two-column paper. Fill its
pending cells from the matched annotation run before submission.

## Exact result mapping

| Table item | Result field | Interpretation |
|---|---|---|
| Answered n/N | answered / cases | Non-abstaining final answers without execution errors; not medically correct answers. |
| Errors | errors | Number of cases with an execution/validation error. |
| Selection warnings | selection_warning_cases | Cases with unresolved invalid IDs after retry. |
| Source agreement | metrics.legacy_citation_accuracy | Best citation per question: doc+page 1; doc only 0.7; page only 0.4; none 0. |
| Citation validity | metrics.citation_source_validity | Per-case valid-reference fraction, then macro-mean. Exact document/page/annotation-ID membership in supplied source context. |
| Quotation validity | metrics.citation_quote_validity | Per-case literal-quote fraction, then macro-mean. Whitespace normalized; not claim entailment. |

Also report `abstentions` and `clean_answered` in the baseline result sentence.
The latter excludes selection-warning answers. A valid quotation can still be
irrelevant or insufficient for the medical claim. Source agreement takes the
best citation, so a score of 1 does not imply every returned citation is correct.
The page-only partial score can reward a wrong document sharing a page number;
retain the definition for compatibility and describe it accurately.
For baseline scoring, reference validity is checked against all loaded Docling
pages, not just the final selected synthesis excerpts. It does not verify that
the generator relied on the citation or that the cited rule fits the question.

Additional fields available for plots:

- `expected_source_match`: same weighted heuristic after rejecting sources not
  present in the supplied context. Not interchangeable with the legacy score.
- `legacy_grounding_proxy`: errors 0; recognised refusal phrases 0.5; otherwise
  citation presence 1 and absence 0. It is not factual grounding/hallucination detection.
- `retrieval_hit_rate`: expected document/page found by retrieval; N/A for baseline.
- `elapsed_seconds`, `model_requests`, `format_retries`, `consolidation_calls`:
  runtime/call diagnostics in the per-question CSV. Report actual totals, not
  planned calls, because failed cases can stop early.

Automatic metrics include all attempted questions in their denominators. Manual
review columns are currently blank; do not turn them into clinical accuracy.
The old 93% RAG reliability composite is not a common baseline/RAG metric.

## Manuscript details requiring alignment before submission

1. Section sec:qa says eight chunks; the evaluator's default top-k is 10. Keep
   production and experimental settings distinct and report the experimental value.
2. Eligibility is default acceptance unless reviewed. Do not describe all rules
   as clinician-confirmed. Record reviewed/confirmed/default counts in the snapshot.
3. The experimental runner uses a common selection/synthesis protocol, not an
   exact replay of the UI answerer. The annotation arm must use the same evaluator,
   question file, prompts and model settings for the paired comparison to apply.
4. The original 80-row workbook has not been fully source-reviewed. Five pilot
   answers were checked in a separate file; question PDF_GT_QA_0079 lacks a text
   page in the Docling export. State the final dataset review status; do not
   claim doctor-validated ground truth or silently drop difficult questions.
5. Prompts have been iteratively adjusted using the first question. This is
   development-set reuse, not an untouched held-out benchmark. Disclose it.
6. Image-only content is absent from the baseline; annotation QA can benefit
   from extracted visual rules. This is a system comparison, not an isolated
   estimate of the effect of human review. A pre-/post-review annotation arm
   would be needed to isolate that effect.
7. The LaTeX does not assert measured clinical correctness, human-review gains,
   significance or superiority. Insert those only when supported by actual data.

## Layout check

The current source compiled successfully with the desktop editor's built-in
compiler after the table was changed to a single-column layout. This is not a
compilation of the complete ACL project; check float placement again after
insertion into the shared manuscript.
