# Paper evaluation and baseline artifacts

The shared execution guide is
[PAPER_README.md](../../src/chatbot_eval/PAPER_README.md).
It covers the same evaluation code in two modes, in this order:

1. Introduction, common protocol and metrics.
2. Environment setup and shared experimental settings.
3. Docling document-text baseline (`--mode baseline`).
4. Frozen annotation database and retrieval (`--mode rag`).
5. Results inspection, packaging and paired comparison.
6. Interpretation, limitations and recovery.

Use that guide for runnable commands rather than older development trials.
Baseline does not require SQLite or annotation retrieval. The annotation arm
requires a compatible database with `rag_export_ready`, not a JSON archive.
Both use the same workbook/model/settings and keep errors in the metric means.

## Baseline results and methodology

| File | Purpose |
|---|---|
| [baseline_results.md](baseline_results.md) | Verified 80-question baseline, per-document breakdown and failure/answer inspection. |
| [Methodology](../paper_evaluation.md) | Scoring details, comparison rules and common manual rubric. |

The completed 12 November 2026 run returned 71 answers, seven abstentions and
two errors. Source agreement, citation validity and quotation validity were
0.6325, 0.7750 and 0.6780. These are technical diagnostics, not medical accuracy.
Earlier all-error runs are development history, not the final baseline.
