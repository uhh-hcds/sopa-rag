# SOP evaluation: case-level audit

This is an analysis of saved results, not a new experiment. No answers, reference answers or scores have been changed. Textual checks against the original PDFs identify cases for review; they are not clinical adjudications. The manuscript and Old Evaluation are unchanged by this audit.

## Available evidence

The supplied `sop_llm_judge_results.tar.gz` contains all 40 saved Docling results, the binary judgments, the exact judge prompt and settings, and the QA-ID mapping. Counts agree between the summary, JSON, CSV and case mapping. The original three SOPs are available locally.

The per-question results of the AI-annotation and reviewed-annotation conditions have not been supplied or found in the inspected local files and remote branches. Their aggregate counts mentioned in the recordings are not enough to determine whether the same questions were answered correctly. No paired comparison is reported yet.

## Verified Docling counts

| Outcome | Count |
|---|---:|
| Attempted questions | 40 |
| Non-abstaining answers | 38 |
| Explicit abstention | 1 |
| Generation error | 1 |
| Cases scored by the judge | 39 |
| Judge score 1 | 21 |
| Judge score 0 | 18 |
| Judge errors | 0 |
| Agreement among scored cases | 21/39 = 53.85% |
| Judge coverage | 39/40 = 97.5% |

The abstention is a nonempty saved response and is judged: it received 0. The generation error has no usable answer and remains unscored. Therefore 38 answered cases and 39 judged cases are consistent. The denominator is not 38. The 40 attempted cases should remain visible even when a judge score is missing.

| SOP | Questions | Judge 1 | Judge 0 | Unscored |
|---|---:|---:|---:|---:|
| Lung surgery | 15 | 10 | 4 | 1 |
| Esophageal resection | 15 | 6 | 9 | 0 |
| Hydrocortisone supplementation | 10 | 5 | 5 | 0 |

### The two cases without a substantive answer

- `PDF_GT_QA_0013`: final synthesis failed JSON parsing (`Expecting ',' delimiter`, column 406). The subsequently supplied raw output ends with `finish_reason=stop` and contains an extra closing quotation mark at JSON offset 405. The answer text exists; this was not a length-truncation failure. The format-only recovery removes that one character in a separate run, leaving the original experiment unchanged. The recovered answer refers to the broken cross-reference on lung SOP page 2 rather than explicitly giving the requested first step on page 3; recovery is not a positive content judgment.
- `PDF_GT_QA_0026`: the model replied `Keine ausreichende Information im Kontext.` The supplied server diagnostics locate the loss before final synthesis: `context.json` contains 10 source pages, including the explicit dexamethasone recommendation on esophageal SOP page 2; `selected_evidence.json` contains 20 passages but none containing `dexameth`; `synthesis_context.json` contains two passages, also with no match. The final raw model response is a well-formed JSON abstention. Thus the initial evidence selection did not retain the explicit recommendation; later consolidation and synthesis could not use a passage already absent from the selected set. This is an end-to-end evidence-selection failure, not a missing PDF, broken reference answer, JSON error or an operational judge failure. The final abstention must remain assessable rather than being removed or filled from the reference answer.

These diagnostics were supplied as terminal output from the original server run. The underlying question-26 files have not been independently copied locally. They explain the missing passage, but do not establish why the selector chose other passages or how a changed retrieval method would perform. Fixing the selector would be a new generation experiment, not a format repair or a correction to the saved answer.

The supplied summary of the separate format-recovered run reports 40 cases, zero errors, 39 non-abstaining answers and one abstention. Source agreement is 0.8450, citation validity 0.9750 and quotation validity 0.7625. These are post-processing results, not a new model generation or new judge scores. The original counts and 21/39 judgments above remain the original experiment. All 40 recovered-run responses can now be submitted to the judge, including the abstention.

The reviewed condition's abstention cannot be diagnosed from this baseline. A claim that it was caused by a rejected annotation must be checked against that condition's saved retrieval context and annotation snapshot.

## What the three source metrics actually check

| Metric | Per-question calculation | What it does not establish |
|---|---|---|
| Source agreement | Best valid citation: 1 for expected document and page; 0.7 for document only; 0.4 for page only; otherwise 0 | Whether the cited passage answers the question |
| Citation validity | Valid source identities / returned citations. Identity requires the document, page and annotation ID to exist in the checked source set | Whether the medical assertion is supported |
| Quotation validity | Literal matching quotations / returned citations, after whitespace normalization, on a source with matching identity | Whether the quotation is relevant or entails the answer |

All three are macro-averaged over 40 questions; absent citations and generation errors contribute zero. Recomputed Docling values are 0.8275, 0.9500 and 0.7375. The page-only reward can count a same-number page from the wrong document; it is a heuristic partial credit, not correct attribution.

For example, `PDF_GT_QA_0008` receives 1 on all three source metrics but judge score 0: the answer quotes other perioperative measures rather than the requested anesthetic continuation. A valid source and literal quote are not sufficient for a correct answer.

The checked source set also matters. In the current runner, baseline citations are checked against all initial Docling pages, while RAG citations are checked against retrieved annotation chunks. These are different scopes. Annotation text can also differ from the original PDF after editing. The metrics are useful within a condition, but their differences must not be presented as direct clinical-quality gains.

## Reference and judge issues that need review

| QA ID | Saved judge | Finding from the original PDF and saved text |
|---|---:|---|
| `PDF_GT_QA_0021` | 0 | Reference stops before the access location. Esophageal SOP page 1 explicitly says "möglichst links", matching the answer. |
| `PDF_GT_QA_0022` | 0 | Reference contains header/preamble material, not the requested instruction. Page 1 explicitly states the perforation warning given in the answer. |
| `PDF_GT_QA_0030` | 0 | The answer is ungrammatical but expresses the no-extubation rule present in the reference and PDF. The judge calls it a repetition of the question. |
| `PDF_GT_QA_0035` | 0 | The reference cuts off an exception. The PDF supports the exception named by the answer; the judge instead relies on the adjacent, different steroid-therapy criterion. |
| `PDF_GT_QA_0020` | 1 | Reference stops at "evtl." and does not contain the requested counseling details. The positive score does not establish agreement with the full SOP answer. |
| `PDF_GT_QA_0033` | 1 | Answer covers one subgroup of the broader reference. Completeness needs review despite the positive score. |

Additional truncated references and answer-completeness issues are flagged in the 40-case review. These flags concern both positive and negative judgments. They are not a revised score, and a better score must not be inferred by changing only unfavorable cases. Any reference revision should be independently checked, versioned and applied to all conditions using the same judge protocol.

## Context selection and prompt comparability

The current evaluation code implements the following:

1. Docling: read text-bearing page blobs, excluding image blobs; convert zero-based export page numbers to one-based physical PDF pages. Scan pages in fixed order without using the question's reference document to restrict context.
2. Pack source text into windows using a 10,000-character serialized-source budget. This is not a 10,000-token model window. The current local three-SOP exports contain 10 text-bearing pages and produce three windows; this is a local reconstruction, not a hash-verified reconstruction of the server run.
3. In each window, form 50-word spans with 10-word overlap. MedGemma selects IDs; the application copies the corresponding text rather than asking the model to rewrite evidence.
4. If necessary, reduce evidence hierarchically to at most two excerpts per group, or one for a group smaller than four. Generate the final answer from the resulting evidence.
5. RAG: hybrid retrieval selects annotation chunks first; those chunks then enter the same selection/synthesis functions in this runner. The retrieval stage is therefore different from the full Docling scan.

Both runner modes import `PROMPT` and `EVIDENCE_PROMPT` from `src/chatbot_eval/paper_model.py`. The final prompt requires context-only answers, the question's language, literal citations and explicit abstention when evidence is missing. This proves shared instructions in the current code, not identical instructions in every historical execution or in the UI's separate answerer.

The judge archive identifies the source generation protocol as `source_span_ids_hierarchical_top2_v5_invalid_id_audit`, but does not include the original generation `manifest.json`, `prompt.txt`, `extraction_prompt.txt` or raw generation calls. Historical equality of generation settings and prompts cannot yet be verified. A copy of the current prompt source is retained with the audit output and is explicitly labeled current, not historical.

RAG mode does not itself restrict the database to these three SOPs. The actual RAG `corpus_documents`, eligible-annotation snapshot and contexts must demonstrate that the intended corpus was used. Likewise, using the same current code does not prove vector search was enabled during an archived run.

Different chunk counts do not automatically prevent an end-to-end comparison on identical questions and references. They do prevent interpreting it as a controlled test of representation or clinician review alone unless retrieval, prompts, model settings and budgets are controlled or their differences are reported. In particular, the AI versus reviewed comparison needs the same retrieval configuration and a documented database difference.

## Shared judge

The supplied judge uses `Qwen/Qwen3.6-27B`, temperature 0, a 2,048-token output budget and thinking disabled. Its prompt SHA-256 is `bd15570f32b51f39155960445e125c91e0b824491df9cf6ec6bd92b10677c939`.

It sees only the question, saved answer and reference answer, without retrieved passages or citation metadata. It accepts equivalent wording and ignores administrative details, but requires relevant clinical conditions and numbers. Extra information absent from the reference is unverified rather than automatically wrong. The prompt forces a binary score and does not let the judge reject an incomplete reference. Consequently, the blank `reference_issue` field does not establish that references are complete. Judge output is agreement with a supplied reference, not independent clinical validation or a hallucination-free guarantee.

## What is needed to finish the paired analysis

For each annotation condition, obtain:

- `llm_judge/paper_judged_results.json` and `llm_judge/paper_judge_manifest.json`.
- Original generation `manifest.json`, `prompt.txt` and `extraction_prompt.txt`.
- Per-case `context.json`, `selected_evidence.json`, `synthesis_context.json` and `calls.json` for abstentions or changed outcomes, plus the eligible-annotation snapshot or an equivalent versioned record.

Before pairing, check unique identical QA-ID sets, question wording, reference answers, SOP corpus, judge prompt/settings, model configuration and generation prompts. Pair by QA ID, never row position or aggregate totals. Report same-correct, same-incorrect, improved and worsened IDs on jointly scored cases; keep missing scores and operational errors separate. Inspect the retrieved/selected evidence for changed cases before assigning a causal explanation.

The prepared `paired_cases_pending.csv` has 40 Docling rows and explicitly missing columns for both annotation conditions. Empty columns are not zeros. The separate `baseline_case_review.csv` and `.md` contain the saved answers, references, judgments and audit notes for all 40 cases.

No new LaTeX has been inserted. The findings should first be reconciled with the other conditions and independently reviewed before changing the paper's conclusions.

## Separate reference revision

A subsequent, separately versioned editorial draft reviews all 40 references against the original PDFs: see [the v2 revision guide](../../data/ground_truth/sop_reference_v2/README.md). It preserves questions and historical results and includes PDF excerpts, hashes and a change log. Independent clinical review is pending. The original 21/39 judge result above is not replaced by this draft; a revised-reference analysis must re-judge all conditions consistently and be reported separately.
