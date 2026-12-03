# Shared judge code comparison

## Scope and outcome

The fetched upstream reference is `origin/main` at commit `e20f3d832e0d18d5cf8a2e84de26316b32ec0140`. The comparison covers `src/no context eval/evaluate.py` and the adapter `src/chatbot_eval/paper_judge.py`. No model endpoint was called and no saved experiment was re-scored.

There is no difference in the scoring implementation. All 12 top-level functions/classes in the local shared script are AST-identical to upstream; prompts and constants are identical too. Upstream changes since the imported revision only update the module documentation to use the remotely reachable hostname and explain server binding. At the time of the audit the earlier documentation was retained. The subsequent integration with main retains the upstream documentation update too; use new output directories because full-file hash guards detect even documentation-only changes. Archived runs are not overwritten.

The adapter imports the shared `judge()` function rather than implementing a different judge. It adds QA-ID checks, source-file provenance, optional versioned reference overrides and enriched output files. These additions do not change the shared scoring prompt or parser.

## Verified equivalence

| Item | Shared behavior |
|---|---|
| Judge model default/example | `Qwen/Qwen3.6-27B`; runtime settings still need to be checked per run. |
| Temperature | 0.0 |
| Default output budget | 2048 tokens |
| Default timeout | 300 seconds |
| Thinking | Disabled when the model identifier contains `qwen`. |
| Input | One question, one saved candidate answer, one reference answer. |
| Conversation | One independent user message per question; no shared chat history. |
| Citation diagnostics | Not sent to the judge; inline citation numbers are ignored by the prompt. |
| Valid score | Integer 0 or 1, `status=graded`, with a nonempty reason. Boolean/null scores and judge abstentions are rejected. |
| Candidate abstention | A nonempty refusal is sent to the judge, not skipped. |
| Empty candidate | Recorded as `generation_error`, without a numeric score. |
| Operational judge failure | Recorded as `judge_error`, without a numeric score. |
| Agreement denominator | Number of successfully graded cases, including graded candidate abstentions. |
| All-question accuracy | Populated only if every case was graded; otherwise null. |
| Checkpoint reuse | Changed inputs, prompt or settings require a new output. |

Judge prompt SHA-256: `bd15570f32b51f39155960445e125c91e0b824491df9cf6ec6bd92b10677c939`.

## Offline validation

An explicit equivalence test runs the direct shared judge and the adapter on identical fixtures: an answer scored 1, a nonempty refusal scored 0, and an empty generation failure. Mock responses are used, not model predictions. The test verifies identical HTTP requests, byte-identical judgment CSVs and identical summaries except for output paths. Both report three total cases, two graded, one positive judgment, one negative judgment and one generation error.

All 13 adapter tests pass, including resume protection, strict binary parsing, operational error handling, reference revision checks and direct-entrypoint equivalence.

```bash
python -m unittest discover -s tests -p test_paper_judge.py -v
```

These are software-equivalence tests, not evidence that Qwen's clinical judgments are correct.

## Remaining comparability risks

1. **Reference version:** the direct judge reads `ground truth answer` from the saved `answers.csv`. Its `--dataset` option is used by generation, not by the judge stage. Changing the workbook or supplying a different `--dataset` when running `judge` does not replace references already saved in the CSV. A reviewed reference revision must be applied consistently by stable question identity, preserving candidate answers, with new outputs for all conditions. The adapter's `--references` does this for saved paper runs using QA IDs.
2. **Question set:** the no-context generator defaults to the original 80-question workbook. A limit of 40 or a SOP-specific workbook can produce the intended subset, but actual saved inputs must establish that every condition uses the same 40 questions. Source code defaults do not establish what was run.
3. **Actual execution settings:** identical implementation does not prove identical model deployment, command-line overrides, inputs or prompts in historical runs. Compare saved checkpoints and manifests, especially the reference strings, question set, judge model and prompt hash.
4. **Reference quality and judge limitations:** the shared prompt forces a binary result and treats the reference as authoritative. It cannot reliably diagnose incomplete references; additional information not addressed by the reference remains unverified. Neither identical code nor a positive score establishes independent clinical accuracy or absence of hallucinations.
5. **Workflow versus judging:** the no-context `all` command stops before judging if generation failures remain. The adapter can judge available answers while retaining source failures. Once identical candidates reach `judge()`, their scoring and aggregation are identical. Generation protocols are separate from the common judge and are not made identical by this check.

## Implication for the original Docling count

The original run contained 38 substantive answers, one nonempty abstention and one generation error. The same shared judge used by both entry points grades the 38 answers and the abstention, so 39 cases are eligible. The original `21/39` is consistent with the implementation. Replacing it with `21/38` merely because the `answered` counter excludes abstentions is not consistent with that scoring policy.

The format-recovered run can submit all 40 cases, including the abstention. Its new agreement must come from actual judging with the agreed reference version, not by changing the denominator of the old score.
