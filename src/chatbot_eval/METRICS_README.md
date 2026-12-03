# Answer evaluation and matched comparison

This is the current guide for the paper's answer-content metrics on the
`Paper-Evaluation` branch. The older source/citation checks remain available as
diagnostics; they are not combined into a new reliability score. Historical
results, generation prompts and source datasets are not overwritten.

## What is measured

| Primary metric | Calculation | Why it is useful |
|---|---|---|
| LLM-judged task accuracy | Positive binary judgments / valid binary judgments | Does the answer give the essential information requested by the question? |
| Factual precision | Supported answer claims / all answer claims, then a macro mean over scored questions | Does the answer introduce claims that the reference does not support? |

Accuracy uses the **existing shared binary prompt**, parser and transport from
`src/no context eval/evaluate.py`, through `paper_judge.py`. It accepts equivalent
wording but requires relevant clinical conditions, doses and timing. It is **not**
the official Ragas `AnswerAccuracy` implementation. The name identifies a binary
task-accuracy estimate by an LLM, not an independent clinical assessment.

Factual precision uses the actual **Ragas 0.4.4 `FactualCorrectness` implementation**
with `mode="precision"`, `atomicity="high"`, and `coverage="high"`. Ragas decomposes
the saved answer into claims and checks each against the frozen reference using
Qwen. Its own prompts and calculation are retained. A local structured-output
adapter adds JSON validation: every decomposed claim must receive exactly one
binary verdict. Missing verdicts are errors, not silently omitted claims. The
installed metric and prompt source hashes are recorded. The official implementation
rounds per-answer scores to two decimals before the macro mean.

For example, an answer containing the required fact plus two unsupported facts
can receive a positive task judgment but low factual precision. Conversely, an
incomplete answer can have high factual precision but a negative task judgment.
These metrics are complementary; neither alone establishes clinical safety.

Ragas precision checks **reference support**, not universal factual truth. A true
claim absent from an incomplete reference can be marked unsupported. Freeze and
review the references before interpreting results. This is not Ragas Faithfulness,
which would use retrieved context instead of the reference answer.

Official definitions: [Ragas factual correctness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/),
[Ragas NVIDIA metrics / AnswerAccuracy](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/nvidia_metrics/).

## Inputs and dependencies

Use the **same 40 SOP questions and the same reference version for every condition**.
The v2 references in `data/ground_truth/sop_reference_v2/` are an editorial draft
checked against PDFs, still pending independent clinical review. Do not mix v1
binary judgments with v2 factual scores or present the draft as clinically approved.

The new commands accept saved JSON answers or the shared judge's CSV, including
the no-context format. JSON is matched by QA ID. A CSV without IDs is matched by
exact, unique question text, never by row position. Missing/duplicate cases,
changed questions and already-judged answers with different references are rejected.
An edited Excel file does not retroactively update a saved judge CSV.

Run on `ltgpu1`, in the **evaluation environment**, not the environment serving
the models. Python 3.12 is supported. After these changes have been transferred
to the server's `Paper-Evaluation` checkout:

```bash
cd ~/uke-premedication-extraction
source .venv/bin/activate
python -m pip install -r requirements-core.txt -r requirements-paper-metrics.txt
export JUDGE_API_URL="http://ltgpu3:8010/v1/chat/completions"
export JUDGE_MODEL="Qwen/Qwen3.6-27B"
REF="data/ground_truth/sop_reference_v2/sop_ground_truth_qa_v2.csv"
```

No OpenAI account, embeddings or local model download are needed for the new
scoring commands. They call only the configured judge endpoint. Ragas telemetry
is disabled before importing the framework. Audit files contain clinical text;
keep them in approved storage, and never commit credentials.

| Operation | Models required |
|---|---|
| Generate new answers with the existing runner | MedGemma |
| Judge saved answers or calculate factual precision | Qwen only |
| Prepare inputs, compare results, export figures | Neither |

When the judge is available, check it before starting:

```bash
curl --fail --connect-timeout 5 --max-time 10 http://ltgpu3:8010/v1/models
```

## Quick run: Docling only

Use this when each experiment owner scores their own saved answers. This block
uses the separately format-recovered 40-question Docling run and calls only Qwen.
It does not start MedGemma, the application or an annotation database.

Run in Bash on `ltgpu1` after the evaluation changes are available on `origin/main`.
The subshell stops on errors without closing the parent SSH session. Local Git
changes that block a fast-forward must be resolved without resetting the database.

```bash
(
set -e
cd ~/uke-premedication-extraction
git fetch origin
git merge --ff-only origin/main
source .venv/bin/activate
python -m pip install -r requirements-core.txt -r requirements-paper-metrics.txt
curl --fail --connect-timeout 5 --max-time 10 http://ltgpu3:8010/v1/models
RUN="outputs/paper_evaluation/sop_docling/baseline_20261118_180529_987029_format_recovered"
REF="data/ground_truth/sop_reference_v2/sop_ground_truth_qa_v2.csv"
OUT="$RUN/content_evaluation"
test -f "$RUN/results.json"
python -u -m src.chatbot_eval.paper_judge \
  --run "$RUN" --references "$REF" --output "$OUT/accuracy" \
  --judge-url http://ltgpu3:8010/v1/chat/completions --judge-model Qwen/Qwen3.6-27B
python -u -m src.chatbot_eval.paper_factual \
  --input "$OUT/accuracy/paper_judged_results.json" \
  --references "$REF" --output "$OUT/factual" \
  --judge-url http://ltgpu3:8010/v1/chat/completions --judge-model Qwen/Qwen3.6-27B
cat "$OUT/factual/summary.json"
)
```

The previous run and judge outputs are retained. New scores are saved under
`content_evaluation/accuracy/` and `content_evaluation/factual/`. Share those
folders, including their manifests, JSON/CSV results and factual call audits,
for the matched-condition comparison. Repeat the scoring commands with the same
inputs to resume; changed references, code or settings require new output names.
The other conditions can use the same scoring commands with their own saved runs
and the identical reference version. The four-condition command below is optional.

## Optional: all four conditions

One person can score all four conditions. Obtain the saved answers from each
experiment; the other experiment owners do not need to rerun generation or run
the judge themselves. For Docling and the annotation conditions, share the
generation `results.json` and `manifest.json`. For no context, `answers.csv` or
`judgments_binary.csv` is accepted; also keep its generation `.run.json` for
provenance. An annotation database alone is not a saved set of chatbot answers.
If answers have not been generated, MedGemma is needed first for that condition.

After the environment setup above, paste this in Bash on `ltgpu1`. Enter the four
actual saved-answer paths when prompted. A generation folder containing
`results.json` is accepted instead of a JSON filename.

```bash
read -r -p "Docling saved answers: " DOCLING_RESULTS
read -r -p "AI annotations saved answers: " AI_RESULTS
read -r -p "Reviewed annotations saved answers: " REVIEWED_RESULTS
read -r -p "No-context saved answers: " NO_CONTEXT_RESULTS
python -u -m src.chatbot_eval.paper_batch \
  --docling "$DOCLING_RESULTS" \
  --ai-annotations "$AI_RESULTS" \
  --reviewed-annotations "$REVIEWED_RESULTS" \
  --no-context "$NO_CONTEXT_RESULTS" \
  --references "$REF" \
  --output outputs/paper_evaluation/four_condition_evaluation_v2 \
  --prepare-only
```

This validates all four complete question sets before writing outputs and makes
no model calls. To run the evaluation when Qwen is available, repeat the Python
command **without `--prepare-only`**. There is no MedGemma call in this workflow.

`paper_batch` retains the original answer files, creates normalized copies,
applies the same frozen references to all four conditions, and recomputes binary
accuracy and factual precision. Existing scores are deliberately not reused from
the imported files. Newly completed checkpoints are reused when repeating this
batch. A changed question is refused rather than relabeled as the original one.

If the judge is unavailable, restore it and repeat the same command. Binary
judge errors stop the batch before factual scoring for that condition; factual
errors can be retried. No final comparison is exported until judge/factual
requests are resolved. Original generation failures remain visible unscored cases;
the batch cannot invent their missing answers. Changing inputs or settings
requires a new output directory.

The final `comparison/` folder contains the four-condition compact table, paired
question-level CSV and the three-context Venn for the appendix. No-context scores
are included in the table, but not in the three-circle diagram. Missing generation
provenance must still be obtained before claiming a controlled comparison.

## 1. Keep generation separate

There is no need to regenerate answers merely to add metrics. Use each condition's
completed generation folder, preferably the separately recovered Docling run if
the audited JSON repair was applied. The format-recovery guide is in
[JUDGE_README.md](JUDGE_README.md); do not manually edit historical result files.

For a genuinely new experiment, follow [PAPER_README.md](PAPER_README.md), using
the same frozen questions and generation settings in all conditions. Baseline
loads **all supplied Docling documents**, not just those named in the reference
file. RAG uses the supplied database's eligible view. Thus, a 40-question SOP
workbook does not itself restrict either corpus to the three SOPs. Verify and
record each corpus, model version, retrieval configuration and database snapshot.
Do not filter context to the expected page for each question.

Changing question wording requires regenerating that question in every condition.
Changing only reference answers requires rejudging saved answers in every
condition. A change to evidence selection is a new generation experiment, not a
format-only recovery. The known evidence-selection abstention is not filled in
from the reference dataset.

## 2. Apply the shared accuracy judge

Set `RUN` to one completed generation folder, then run this block separately for
Docling, AI annotations and reviewed annotations. A concrete recovered Docling
path is shown; confirm it exists on the server first.

```bash
RUN="outputs/paper_evaluation/sop_docling/baseline_20261118_180529_987029_format_recovered"
python -u -m src.chatbot_eval.paper_judge \
  --run "$RUN" --references "$REF" \
  --output "$RUN/accuracy_reference_v2" \
  --judge-url "$JUDGE_API_URL" --judge-model "$JUDGE_MODEL"
```

Use a new output name if references, model, prompt or settings change. The judge
does not regenerate answers. Nonempty abstentions are evaluated as answers;
generation failures and failed judge requests have no binary score. Therefore,
the scored count can exceed the count of substantive answers, but cannot exceed
the number of usable model responses. The denominator is always reported.

## 3. Prepare, pilot and run factual precision

Keep `RUN` assigned to that same generation folder. Offline preparation calls
neither model and does not invent scores:

```bash
python -u -m src.chatbot_eval.paper_factual \
  --input "$RUN/accuracy_reference_v2/paper_judged_results.json" \
  --references "$REF" --output "$RUN/factual_reference_v2" --prepare-only
```

Once Qwen is available, test one question in a **separate pilot folder**:

```bash
python -u -m src.chatbot_eval.paper_factual \
  --input "$RUN/accuracy_reference_v2/paper_judged_results.json" \
  --references "$REF" --output "$RUN/factual_reference_v2_pilot" --limit 1
```

Then score the full saved run. The full folder can continue from preparation:

```bash
python -u -m src.chatbot_eval.paper_factual \
  --input "$RUN/accuracy_reference_v2/paper_judged_results.json" \
  --references "$REF" --output "$RUN/factual_reference_v2"
cat "$RUN/factual_reference_v2/summary.json"
```

Repeat the identical command to resume: successful cases are reused, failed
factual-scoring calls are retried. Changed inputs/settings cannot reuse the old
folder. Output is checkpointed after each case. Format-invalid, truncated or
incomplete claim audits are unscored errors. An empty decomposition receives
the official Ragas value of zero with explicit `no_claims` status. A nonzero exit
code indicates remaining generation or factual-scoring errors; inspect the JSON.

Outputs include `results.json/csv`, `summary.json`, `metrics_manifest.json`,
`prepared_cases.json`, per-case checkpoints, and `calls/` with claim decompositions,
verdicts and model-request records. These allow the scores to be audited.

## 4. Compare conditions and export the paper figure

Assign the three actual full-run factual result paths. For example, copy the
path printed by each completed run; do not use pilot outputs. The comparison
requires the complete 40-ID set in every input, including unscored failures.

```bash
read -r -p "Docling factual results.json: " DOCLING_RESULTS
read -r -p "AI annotations factual results.json: " AI_RESULTS
read -r -p "Reviewed annotations factual results.json: " REVIEWED_RESULTS
python -m src.chatbot_eval.paper_overlap \
  --docling "$DOCLING_RESULTS" \
  --ai-annotations "$AI_RESULTS" \
  --reviewed-annotations "$REVIEWED_RESULTS" \
  --references "$REF" --output outputs/paper_evaluation/comparison_reference_v2
```

Optionally supply `--no-context /actual/path/to/results.json` or the shared
no-context judge CSV. Its questions, references and judge protocol must also match.
It appears in the metric table and pairwise comparisons, not the three-set figure.

The command checks available judge manifests for identical binary prompt/model/
settings and factual metric implementations. Missing provenance produces an
explicit warning, including on the figure; it does not certify comparability.
Generation settings and context strategies still need methodological review.

| Output | Use |
|---|---|
| `report.md` | Readable metric summary, denominators, differences and protocol warnings |
| `metrics.csv` | One row per condition for plotting or sharing |
| `metrics_table.tex` | Compact column-width paper table; requires `booktabs` and `tabularx` |
| `overlap.pdf/png` | Venn of positive binary judgments on jointly graded questions |
| `paired_cases.csv` | All question-level answers, scores and differences for audit/supplement |
| `comparison.json` | Exact IDs in every overlap region, pairwise differences and exclusions |
| `comparison_manifest.json` | Input hashes and available judge/metric provenance |

The Venn answers whether positive results are **the same questions**, not merely
the same total. Circle areas are explicitly schematic, not proportional. The
outside count denotes no positive judgment; ungraded cases are shown separately.
No diagram is created if there are no jointly graded cases. A 40-row table is
not needed in the paper. Software examples use `--fixture`, which watermarks
figures as nonexperimental; never use fixture counts as study results.

## Offline verification

```bash
python -m unittest tests.test_paper_metrics tests.test_paper_overlap tests.test_paper_batch \
  tests.test_paper_judge tests.test_paper_evaluation tests.test_paper_recover \
  tests.test_reference_dataset -v
```

These tests use synthetic data and mocked transport, including the installed
official Ragas implementation. They verify software behavior, not real model
accuracy. Live Qwen scoring and analysis of the three real conditions remain
pending until the server and complete inputs are available.
