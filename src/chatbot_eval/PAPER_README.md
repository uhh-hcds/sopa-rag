# Paper evaluation: Docling baseline and annotation-based QA

The current answer-content metrics, frozen-reference checks and three-condition
comparison are documented in [METRICS_README.md](METRICS_README.md). The citation
checks below are retained as historical diagnostics, not the new primary metrics.

This is the shared execution guide for **both** paper experiments on the
`Paper-Evaluation` branch. It supersedes the earlier baseline-only run guides.
Both modes already use one runner; merging older evaluation branches is not
needed to switch between them. Commands below are for Bash on `ltgpu1`.

For the new four-condition comparison (no context, Docling, AI annotations,
reviewed annotations), use the [shared LLM judge guide](JUDGE_README.md).
It scores saved answers without changing the existing experiment. The current
SOP-only comparison uses 40 questions; do not mix it with the historical
80-question run described below.

## 1. Evaluation workflow

Both experiments evaluate the same 80 German PDF-derived questions using the same
MedGemma model, prompts, generation settings and scoring functions. Only the
context-building strategy changes:

| Stage | Docling baseline (`--mode baseline`) | Annotation-based QA (`--mode rag`) |
|---|---|---|
| Source | Text from all five original Docling exports. | A frozen SQLite database exposing `rag_export_ready`. |
| Initial context | Every text-bearing page, in fixed file/page order. | Top-10 annotation chunks from the existing production retriever. |
| Evidence selection | Fixed source-span IDs selected by the model. | The same source-span ID selection protocol. |
| Oversized evidence | Hierarchical selection until the context fits. | The same consolidation policy when needed. |
| Answer | One final synthesis from the selected excerpts. | The same final synthesis prompt. |
| Evaluation | Shared source/citation diagnostics and manual rubric. | The same diagnostics/rubric, plus a retrieval-hit diagnostic. |

The baseline does **not** filter documents using a question's reference page or
expected answer. Annotation retrieval searches the whole eligible database,
not only the document named in the ground truth. No ground-truth answer is
passed to the model. Each question starts without conversation history.

This is a controlled comparison of context strategies, **not** an exact replay
of the UI chatbot and **not** a claim that all annotations are reviewed. The
production UI's fallback citations are not used here.

### Shared protocol and criteria

- Extraction selects IDs of 50-word source spans with 10-word overlap. The
  application copies original text and source metadata.
- If the evidence is too large, model-ranked groups retain at most two excerpts
  per group, or one for groups smaller than four, until it fits. This is lossy
  selection: useful evidence can be omitted. The audit is preserved.
- One format-only retry is allowed on invalid/incomplete output, without using
  reference answers. Unresolved out-of-range IDs are excluded and recorded;
  valid selections can remain. If no evidence survives invalid selections, the
  case is an error, not an evidence-based abstention.
- Other unresolved parsing errors, synthesis truncation and consolidation
  failures remain visible errors. Failures stay in the metric denominators.
- Use the same manual rubric for correctness, completeness, citation support
  and unsupported claims in both arms; leave unreviewed cells blank.

| Paper metric | Output field | Meaning |
|---|---|---|
| Source agreement | `legacy_citation_accuracy` | Best returned citation: expected document+page 1; document only 0.7; page only 0.4; otherwise 0. |
| Citation validity | `citation_source_validity` | Fraction of references matching supplied document/page/annotation-ID metadata. |
| Quotation validity | `citation_quote_validity` | Fraction containing a literal excerpt in the matching source after whitespace normalization. |

The two validity fractions are calculated per question, then averaged over
**all attempted questions**; no citations means zero. Membership is checked
against all loaded pages for baseline and retrieved annotation context for RAG.
These checks do not establish relevance to the question or entailment.
`answered`, `abstentions`, `errors`, `selection_warning_cases` and
`clean_answered` describe technical outcomes, not medical accuracy. Warnings
overlap with answers/errors; they are not another outcome category.

There is no paper reliability composite or lexical-similarity score.
`legacy_grounding_proxy` is a citation-presence/refusal heuristic, not a
hallucination detector. `retrieval_hit_rate` applies only to RAG; do not score
the baseline as zero on a retrieval operation it does not perform.

## 2. Set up the shared environment

Run this in a terminal **already on ltgpu1**. Keep the existing checkout and
stop to resolve local changes if `git status` is not clean; do not reset it.

```bash
cd ~/uke-premedication-extraction
git status --short
git switch Paper-Evaluation
git pull --ff-only
git log -1 --oneline
```

Create an environment only if needed, activate it, and fetch the inputs:

```bash
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
python -m pip install -r requirements-core.txt
git lfs pull --include="data/ground_truth/rag_ground_truth_qa.xlsx,data/conversion_output/*.json"
export CHATBOT_API_URL="http://ltgpu3:8001/v1/chat/completions"
export CHATBOT_MODEL="medgemma-4b"
curl --fail --max-time 10 http://ltgpu3:8001/v1/models
```

Stop if the endpoint check fails. Use the deployment currently authorized by
the model host if it changes. An alias alone does not establish identical model
weights/version. No app server, browser tunnel or local model deployment is
required when `ltgpu1` can reach this endpoint directly.

### Annotation retrieval dependencies

Core dependencies support keyword retrieval. The semantic/vector path also
needs the existing indexer's optional dependencies and a loadable embedder:

```bash
python -m pip install sentence-transformers faiss-cpu
```

The indexer tries a configured `UKE_EMBED_MODEL`, then multilingual MiniLM,
then its English fallback. Loading can require a download. If the dependencies
or models are unavailable, retrieval can fall back to keyword-only. Record the
**actual** embedding model and whether vectors were available; do not describe
a keyword-only run as hybrid semantic retrieval. Keep this configuration fixed
across annotation runs included in the comparison.

## 3. Define the common experimental settings

Paste this block once in the same Bash terminal used for the commands below:

```bash
COMMON_ARGS=(
  --ground-truth data/ground_truth/rag_ground_truth_qa.xlsx
  --documents data/conversion_output
  --output outputs/paper_evaluation
  --api-url "$CHATBOT_API_URL"
  --model "$CHATBOT_MODEL"
  --top-k 10
  --context-chars 10000
  --overflow windowed
  --max-tokens 0
  --evidence-max-tokens 256
  --temperature 0
  --json-mode prompt
  --timeout 300
)
```

These reproduce the completed baseline's generation settings. Explicit
prompt-based JSON is used because this deployment returned HTTP 500 with schema
mode. `--max-tokens 0` removes only the client cap on the final answer; server
limits still apply. Character budgets are not token budgets. Top-k affects
annotation retrieval, not the baseline scan.

Use the same code/protocol and workbook in both arms. The existing baseline ran
at commit `b1a8349`; documentation-only changes do not alter its recorded
evaluator/prompt hashes. Verify hashes before pairing another checkout's run.
Do not change code, prompts or data during a run.

## 4. Experiment A: original Docling document text

This mode needs the workbook and Docling exports, **not** an annotation DB.
An optional preparation check makes no model requests:

```bash
python -u -m src.chatbot_eval.paper_runner --mode baseline "${COMMON_ARGS[@]}" --prepare-only
```

First try one question across the **whole corpus**:

```bash
python -u -m src.chatbot_eval.paper_runner --mode baseline "${COMMON_ARGS[@]}" --limit 1
```

After checking the answer, citations and any errors, run all 80 questions:

```bash
python -u -m src.chatbot_eval.paper_runner --mode baseline "${COMMON_ARGS[@]}"
```

The frozen corpus has 165 text-bearing pages and 54 planned windows per
question. The full plan has 4,320 initial-window calls, plus consolidation,
synthesis and retries. Image/picture blobs are excluded; textual table content
is included. This is not one full-corpus request. Use a persistent terminal
session for long runs.

The completed 12 November run is analysed in
[baseline_results.md](../../docs/paper_baseline/baseline_results.md): 71 answers,
7 abstentions and 2 errors. Keep those outputs; new runs create separate folders.
Do not rerun merely to select a higher-scoring outcome.

## 5. Experiment B: annotation database

Obtain the actual SQLite database from the annotation team. A JSON/ZIP export
alone is not a drop-in database. It must contain the current `rag_export_ready`
view and compatible tables. If the repository database is needed, fetch its real
LFS contents first, not the small text pointer:

```bash
git lfs pull --include="uke_database.db"
```

Do not assume that DB is the latest reviewed version. Set the source path to
the correct database. Create a **separate SQLite backup** as follows; the
source stays unchanged and indexing writes only in the experiment copy.
Do not `cp` a database that may be receiving live writes.

```bash
export ANNOTATION_DB_SOURCE="/absolute/path/to/reviewed_annotations.db"
export ANNOTATION_DB="outputs/paper_evaluation/annotation_snapshot_$(date +%Y%m%d_%H%M%S).db"
python - <<'PY'
import os
import sqlite3
from contextlib import closing
from pathlib import Path

source = Path(os.environ["ANNOTATION_DB_SOURCE"]).resolve()
target = Path(os.environ["ANNOTATION_DB"])
if not source.is_file() or target.exists():
    raise SystemExit("Source must exist and snapshot destination must be new.")
target.parent.mkdir(parents=True, exist_ok=True)
with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
    with closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
        print("Snapshot:", target)
        print("Eligible annotations:", dst.execute("SELECT COUNT(*) FROM rag_export_ready").fetchone()[0])
        print("Acceptance levels:", dst.execute("SELECT acceptance_level, COUNT(*) FROM rag_export_ready GROUP BY acceptance_level").fetchall())
        print("Documents:", dst.execute("SELECT DISTINCT filename FROM rag_export_ready ORDER BY filename").fetchall())
PY
```

Stop if the DB is invalid, the view is absent, or no eligible rules exist.
Check that document names match the five-document baseline corpus. Do not use
reference answers to select individual annotations.

`rag_export_ready` excludes ineligible rules through the database contract but
may include `default` and `confirmed` annotations. **Default-eligible does not
mean doctor-confirmed.** Record review state/provenance; do not silently add a
confirmed-only filter. A before/after-review comparison needs separately named,
frozen annotation snapshots.

First run one question:

```bash
python -u -m src.chatbot_eval.paper_runner --mode rag --db "$ANNOTATION_DB" "${COMMON_ARGS[@]}" --limit 1
```

After inspecting retrieved sources, answer and citations, run all 80:

```bash
python -u -m src.chatbot_eval.paper_runner --mode rag --db "$ANNOTATION_DB" "${COMMON_ARGS[@]}"
```

The runner validates the DB, updates indexes from `rag_export_ready`, and saves
acceptance counts and the eligible annotation snapshot. Retrieval uses the
keyword/vector paths when available and existing trust weighting. Answers use
the same selection/synthesis and scoring functions as baseline. Do not edit
the experiment database during a run.

## 6. Inspect and share results

Each invocation prints its output folder. Keep that exact path: preparation,
one-question tests and full runs are different experiments. A complete run has
`prepared_only: false` and `cases: 80` in `summary.json`; errors and abstentions
stay included. For quick inspection choose the line for the completed mode:

```bash
LATEST_BASELINE=$(ls -td outputs/paper_evaluation/baseline_* | head -1)
cat "$LATEST_BASELINE/summary.json"
```

```bash
LATEST_RAG=$(ls -td outputs/paper_evaluation/rag_* | head -1)
cat "$LATEST_RAG/summary.json"
```

Open `results.csv` for answers/citations and manual review. On failure inspect
`error` in `results.json` and the corresponding `case_0001/calls.json`, etc.

| Output | Purpose |
|---|---|
| `summary.json` | Aggregate metrics, outcomes and warnings. |
| `results.csv`, `results.json` | Answers, references, errors and manual review fields. |
| `manifest.json` | Input/code/prompt hashes, model metadata and settings. |
| `report.md`, `report.pdf` | Automatically generated summaries, not clinical validation. |
| `ground_truth.xlsx` | Copy of the workbook used for this run. |
| `case_*/` | Input contexts, raw calls, selections and final result. |
| `eligible_annotations_snapshot.json` | RAG-only input snapshot; review counts are in the manifest. |

To send compact RAG results, replace the path with the completed run folder:

```bash
RUN="outputs/paper_evaluation/rag_REPLACE_WITH_RUN_TIMESTAMP"
tar -czf "$HOME/paper_annotation_results.tar.gz" -C "$RUN" summary.json results.json results.csv manifest.json report.md report.pdf ground_truth.xlsx
```

Keep the entire folder locally, especially per-case traces. The compact archive
supports summary analysis but cannot reconstruct every request. Share review
data through the team's authorized channel.

## 7. Compare the two completed experiments

Use exact completed **80-case** folders, not the latest pilot. The baseline's
original folder or extracted results archive can be used: comparison needs its
`manifest.json` and `results.csv`.

```bash
BASELINE_RUN="outputs/paper_evaluation/baseline_REPLACE_WITH_RUN_TIMESTAMP"
RAG_RUN="outputs/paper_evaluation/rag_REPLACE_WITH_RUN_TIMESTAMP"
python -m src.chatbot_eval.paper_compare \
  --baseline "$BASELINE_RUN" \
  --rag "$RAG_RUN" \
  --output outputs/paper_evaluation/comparison
```

The comparison checks workbook/prompt hashes, recorded generation settings,
context budgets/overflow policy, question IDs/text and source document names
when present. Outputs: `paired_results.csv`, `comparison.json`, `comparison.md`.
Missing paired manual scores remain missing. Positive deltas favour annotations
on that diagnostic; they do not establish better clinical answers. Use a new
comparison output path for a different pair of runs.

Evaluator hashes, model weights/deployment metadata and retrieval configuration
must also be verified: automated checks do not prove these are identical.
Do not bypass a rejection or edit a manifest to force a comparison.

## 8. Interpretation and limitations

The workbook's 80 references have not all been source-reviewed; some cells are
truncated. `PDF_GT_QA_0079` has no text on its expected page in Docling and stays
in the denominator. Review references against PDFs independently of generated
answers; if revised, version the workbook and rerun both arms. Initial questions
were used in prompt development: do not claim a pristine held-out test set.

Image-only content is absent from baseline, but annotations can contain visual
rules. This is a system/context comparison, not an isolated estimate of doctor
review's effect; that needs matched pre-/post-review annotation experiments.

The completed baseline contains wrong/off-topic answers with valid citations.
No automatic metric establishes medical accuracy or absence of hallucinations.
Do not drop failures, manufacture citations or alter scores for a better-looking
comparison. See the [methodology/manual rubric](../../docs/paper_evaluation.md).

## 9. Recovery and offline verification

Transport-interruption resume supports only real **baseline** runs. Use the
identical original settings, inputs and model metadata, adding:

```bash
python -u -m src.chatbot_eval.paper_runner --mode baseline "${COMMON_ARGS[@]}" --resume "$BASELINE_RUN"
```

Completed cases, including errors, are reused; interrupted cases restart from
their first window. Resume is refused after code/prompt/input changes.
Annotation runs checkpoint after each case but do not support `--resume` yet;
restarting creates a separate run. Do not combine partial runs as though they
were one prespecified experiment.

Check the implementation using local fixtures without model requests:

```bash
python -m unittest discover -s tests -p test_paper_evaluation.py -q
```

Fixtures are software checks, not model-quality results. The historical
final-presentation runner (`src.chatbot_eval.runner`) remains available but its
UI-style reliability/fallback-citation scores must not be mixed with paper runs.
