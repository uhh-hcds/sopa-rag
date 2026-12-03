# Evaluation methods draft

This is a draft Methods description. Fill baseline results only after a completed
run, retaining technical failures. Confirm the reference-review status and final
protocol before comparison. This draft does not assert clinical validation.

## Evaluation setup

Question answering over five German clinical documents is evaluated using a
reference set of 80 questions with expected answers and source page locations.
Reference answers are derived from the source PDFs rather than from chatbot
outputs. The same questions and document corpus are used for the baseline and
the annotation-based system. Model identity, generation settings, prompts and
input hashes are recorded for reproducibility. [Specify reference review status
and the frozen dataset version before submission.]

## Document baseline

The baseline uses textual content from the original Docling conversions and
does not access the annotation database. Because the corpus exceeds the model
context window, documents are processed in fixed-order windows. A model selects
IDs of fixed overlapping text spans in each window. The application recovers the
selected original text, and a final model request synthesizes an answer from
those excerpts. When the accumulated excerpts exceed the final context budget,
hierarchical selection retains at most two model-ranked excerpts per group
(one for groups of fewer than four), repeating until the context fits.
Original excerpts and the selections are recorded for audit. This lossy
consolidation can discard relevant information and is part of the baseline,
not a ground-truth-based context choice. The same policy applies to both arms.
Empty selections are allowed. Invalid generations receive one
format-only retry with the same question and source context. Both attempts are
retained. Unresolved invalid source IDs are excluded and explicitly counted,
while scanning continues using valid selections. Generated answers with selection
warnings are distinguished from runs without selection warnings. A case without
usable evidence after selection failures is not counted as a safe abstention.
Other unrecovered failures are reported. This is an exhaustive
document-window selection and synthesis baseline, rather than a single
full-corpus prompt. It provides no image-only document content.

## Metrics and baseline results

Technical completion, failures and abstentions are reported alongside source
agreement and citation checks. The inherited source-agreement diagnostic assigns
1 for the expected document and page, 0.7 for the document only, 0.4 for the page
only and 0 otherwise, using the best citation for each question. Additional
checks measure source membership and literal quotation validity. These do not
establish clinical correctness or semantic support. Clinical correctness,
completeness and unsupported claims are assessed using the same reviewer rubric
for both systems [include only if completed]. Retrieval hit rate is applicable
only to the RAG arm. [Insert actual completed baseline figures, sample sizes,
error/abstention counts and limitations here; do not use the old presentation's
93% composite as clinical accuracy.]
