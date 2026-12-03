# Shared LLM judge for saved evaluation answers

For the additional official Ragas factual-precision metric and matched-condition
figures, see [METRICS_README.md](METRICS_README.md). The shared binary judge below
is unchanged; it is not the official Ragas `AnswerAccuracy` metric.

## Purpose

Four source conditions can be compared with one answer-content diagnostic:
no context, original Docling text, AI annotations, and reviewed annotations.
The first condition cannot use citation-based metrics because it has no source
context. The common diagnostic is a binary comparison with the dataset's
reference answer, using Qwen3.6-27B as the judge.

`paper_judge.py` adds this step to saved Docling/annotation runs. It imports the
**unchanged** prompt, parser, request handling and checkpoint logic from
[`src/no context eval/evaluate.py`](../no%20context%20eval/evaluate.py).
The original import used `origin/main`, commit `71cf995`. Integration with main
also retains the endpoint documentation update from `e20f3d8`. The scoring
functions and prompt are unchanged. Full-file hash guards still detect the
documentation change, so use new output directories for the new analysis rather
than overwriting archived judge runs.

The judge receives exactly three fields: question, saved candidate answer, and
dataset reference answer. It receives no source documents, retrieved passages,
annotation metadata or citation array. Citations appearing inside answer text
are ignored by the shared prompt. The reference is authoritative for this
diagnostic; it is not repaired or expanded by the adapter.

- **1:** essential answer content agrees with the reference, including relevant
  conditions, doses, thresholds and timing; equivalent wording is accepted.
- **0:** contradiction, an essential omission, or failure to answer despite an
  adequate reference. Intentional refusals are judged, not skipped.
- **No score:** a generation failure or an operational judge failure. An API
  error is never converted into an incorrect medical answer.

The prompt does not automatically penalize extra information absent from the
reference. Consequently this is **LLM-judged reference agreement**, not a
hallucination detector or independent clinical validation. Truncated/incomplete
reference answers remain a dataset limitation and can affect scores.

For the separately versioned 40-case PDF-grounded reference revision, see
[`sop_reference_v2/README.md`](../../data/ground_truth/sop_reference_v2/README.md).
The optional `--references` input re-judges the same saved answers without
changing their source run. It requires identical QA IDs, questions, documents
and pages and an explicit new output directory. Revised references remain a
post-hoc draft until independently reviewed; original results must be retained.

## Inputs and model access

Use a completed paper run containing `results.json` and preferably its
`manifest.json`. There is no answer regeneration and the original files/scores
are never modified. MedGemma need not be online for this post-processing step;
only the judge endpoint is needed.

For the SOP experiment, use the **40-case, three-SOP run**, not the historical
80-case run. All four conditions need the same questions and references. The
no-context script still defaults to the original 80-question workbook, so its
question set must be checked before comparing aggregate scores.
Its generator also has its own prompt and output budget. Sharing a judge does
not make generation protocols identical: record those settings and do not claim
that source context is the only difference unless the protocols are matched.

The shared script's examples use MedGemma at `http://ltgpu3:8001` and a judge at
`http://127.0.0.1:8010`. Localhost is relative to the process running evaluation:
it is not a public address for the GPU server. If the judge is hosted on
`ltgpu3` with port 8010 exposed to `ltgpu1`, the address from `ltgpu1` is
`http://ltgpu3:8010/v1/chat/completions`. Confirm reachability and the exact
served model ID with the model host; do not launch or stop shared GPU services.

## Run on ltgpu1

Update the evaluation branch without changing `main` or discarding local work:

```bash
cd ~/uke-premedication-extraction
git status --short
git switch Paper-Evaluation
git pull --ff-only
source .venv/bin/activate
python -m pip install -r requirements-core.txt
```

Stop before updating if local edits need to be preserved. Select the completed
SOP run and check that it reports 40 cases, not a one-question pilot:

```bash
RUN=$(ls -td outputs/paper_evaluation/sop_docling/baseline_* | head -1)
cat "$RUN/summary.json"
```

If port 8010 is exposed on `ltgpu3`, check the service and use the listed ID:

```bash
curl --fail --max-time 10 http://ltgpu3:8010/v1/models
export JUDGE_API_URL="http://ltgpu3:8010/v1/chat/completions"
export JUDGE_MODEL="Qwen/Qwen3.6-27B"
```

If the service check fails, stop and confirm the judge's reachable address.
If it lists a different model alias, replace `JUDGE_MODEL` with that exact ID.
These commands do not assume the temporary service is currently running.

Optional offline preparation makes no model requests:

```bash
python -m src.chatbot_eval.paper_judge --run "$RUN" --output "$RUN/llm_judge_pilot" --limit 1 --prepare-only
```

One-question live pilot (same directory/settings as its preparation):

```bash
python -u -m src.chatbot_eval.paper_judge --run "$RUN" --output "$RUN/llm_judge_pilot" --limit 1
```

If its judgment and reason look valid, judge all saved questions:

```bash
python -u -m src.chatbot_eval.paper_judge --run "$RUN"
cat "$RUN/llm_judge/judgments_binary.summary.json"
```

For either annotation snapshot, use the same commands with `RUN` set to that
snapshot's completed `rag_*` folder. Do not replace or re-run its answer stage
just to attach judgments.

## Outputs and reporting

By default, outputs go into the source run's `llm_judge/` subfolder:

| File | Contents |
|---|---|
| `answers.csv` | Exact three-column input expected by the no-context judge. |
| `case_mapping.json` | Row-to-QA-ID mapping and original generation status. |
| `paper_judge_manifest.json` | Source/prompt/code hashes, source context condition and judge settings. |
| `judgments_binary.csv` | Shared binary scores, statuses, reasons and reference-issue field. |
| `judgments_binary.run.json` | Shared resumable checkpoint and raw model responses. |
| `judgments_binary.summary.json` | Shared aggregate counts, coverage and agreement fractions. |
| `paper_judged_results.csv/json` | Original per-case data/scores with additional `llm_judge_*` fields. |

Default judge settings match the shared script: temperature 0, 2048 output
tokens, 300-second timeout, and thinking disabled for Qwen. Request/format
retries also reuse the shared implementation. Changed inputs/settings require
a new output directory. Repeating an unchanged command reuses completed
judgments and retries unfinished/error judgments.

Report `correct`, `incorrect`, `graded`, `generation_error`, `judge_error` and
`graded_fraction` together. `accuracy_on_gradable_answers` is the mean among
successfully graded answers; it must not be presented as agreement on all
questions when some remain ungraded. The shared `accuracy_all_questions` is
null unless every question is graded. Original source-traceability metrics
remain separate and unchanged.

API credentials, if required, belong in `JUDGE_API_KEY`; they are not written
into the adapter manifest. Retain the entire judgment folder for audit.

Package a completed run's judgments for analysis:

```bash
tar -czf "$HOME/sop_llm_judge_results.tar.gz" -C "$RUN" llm_judge
```

## Offline software checks

### Recovering the saved question 13 format failure

The supplied final synthesis for `PDF_GT_QA_0013` finished with `stop` but
contained one extra closing quotation mark at JSON offset 405. It was not
truncated. `paper_recover.py` supports only this narrowly defined formatting
error: it deletes one extra quotation mark at the parser's error position,
then requires the result to pass the existing response validator. It does not
edit answer text, invent missing information or generate another answer.

The saved answer points to the lung SOP's broken cross-reference on page 2,
rather than explicitly giving the requested first hypoxia step from page 3.
Recovering it makes it available for assessment; it does not establish a
correct answer or guarantee a positive judge score.

Update `Paper-Evaluation` first. The following step is fully offline and needs
the original run's `results.json`, `manifest.json`, `case_0013/calls.json` and
`case_0013/context.json`:

```bash
cd ~/uke-premedication-extraction
source .venv/bin/activate
RUN="outputs/paper_evaluation/sop_docling/baseline_20261118_180529_987029"
RECOVERED="${RUN}_format_recovered"
python -m src.chatbot_eval.paper_recover --run "$RUN" --output "$RECOVERED"
```

The original run is never overwritten. The new sibling run retains all other
cases, recalculates the recovered case's citation diagnostics against its
original initial context, and records the original raw output, the one-character
patch and source hashes in `recovery_audit.json`. Existing output directories
and synthesis outputs with `finish_reason=length` are refused. Do not report
the recovered run as the original experiment: it is a documented post-processing
analysis. Apply the same eligibility rule to equivalent format failures in
other conditions rather than selectively repairing unfavorable results.

When Qwen is available, judge the recovered run in a new directory using the
same reference version as the other conditions:

```bash
python -u -m src.chatbot_eval.paper_judge --run "$RECOVERED" \
  --references data/ground_truth/sop_reference_v2/sop_ground_truth_qa_v2.csv \
  --output "$RECOVERED/llm_judge_reference_v2" \
  --judge-url http://ltgpu3:8010/v1/chat/completions \
  --judge-model Qwen/Qwen3.6-27B
```

The v2 references remain an editorial draft pending independent review.
No new judge result exists merely because the formatting error is recovered.

### Test commands

```bash
python -m unittest discover -s tests -p test_paper_judge.py -v
python -m unittest discover -s tests -p test_paper_evaluation.py -q
python -m unittest discover -s tests -p test_paper_recover.py -v
```

These fixtures verify integration, not Qwen's medical judgment quality.
