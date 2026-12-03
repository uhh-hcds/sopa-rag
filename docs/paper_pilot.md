# Pilot and full-corpus evaluation

## Run the five-question pilot

The pilot checks the pipeline with one document, `2.04.01.01_05_Lungenchirurgie.pdf`.
The five questions retain their original IDs and wording. The reference answers
and source excerpts were checked against page 1 of the original SOP. This is a
separate workbook: the original 80-question dataset is unchanged.

In a Windows PowerShell terminal with the university VPN enabled, open the tunnel:

```powershell
ssh -N -o ExitOnForwardFailure=yes -J UNIVERSITY_USER@rzssh1.informatik.uni-hamburg.de -L 18001:ltgpu3:8001 UNIVERSITY_USER@ltgpu1
```

Leave that terminal open. In a second local terminal, check for `medgemma-4b`
and run both variants and the comparison:

```powershell
cd C:\uke-code
curl.exe --fail --max-time 10 http://127.0.0.1:18001/v1/models
python -m src.chatbot_eval.paper_pilot --ground-truth outputs/paper_evaluation/pilot_inputs/lungenchirurgie_pilot_ground_truth.xlsx --docling-json data/conversion_output/2.04.01.01_05_Lungenchirurgie.json
```

The launcher prints the `Pilot:` directory. It creates a fresh index from only
eligible annotations for the selected document. It opens the original SQLite
database read-only. The baseline receives that same document's Docling text.
There is no ground-truth page or answer in either model prompt.

## Send to the team

Send the corrected five-question workbook, `comparison/comparison.md`,
`comparison/paired_results.csv`, and each arm's `results.csv` and `manifest.json`
with clear baseline/RAG labels. The two `report.pdf` files are optional overviews.
Do not share database copies or complete document extracts unless permitted.
These are pilot results, not the final study results.

## Observed pilot results (5 November 2026)

Both arms used the same five questions and the same three-page SOP. RAG used
67 eligible annotations, all `default` in this snapshot, and keyword retrieval
only. These are not results for a later reviewed annotation snapshot.

| Diagnostic | Baseline | RAG |
|---|---:|---:|
| Parsed answers | 4/5 | 3/5 |
| Execution errors | 1/5 | 2/5 |
| Original document/page citation score | 0.74 | 0.60 |
| Original grounding proxy | 0.80 | 0.60 |
| Literal quote validity (case mean, including failures) | 0.60 | 0.27 |
| Expected page retrieved | N/A | 5/5 |
| Paired clinical ratings completed | 0/5 | 0/5 |

One generation in each arm reached the 768-token limit. One RAG generation
returned HTTP 500 from the model server. Report those failures rather than
discarding them. Before the final run, check server health and agree a common
output budget and error policy. To test a larger budget, rerun both pilot arms
with `--max-tokens 1024` and keep the first run as a separate record.

## Run the paper experiment

1. Obtain the list of completed PDFs and a frozen eligible-annotation
   export or consistent SQLite snapshot. Record acceptance counts and the model
   deployment used. Do not equate default eligibility with human confirmation.
2. Agree the corpus first. For an overall comparison on the reviewed corpus,
   both arms must cover the same reviewed PDFs and use the same questions about
   that corpus in a single run. A separate all-document analysis is possible if
   both arms cover all documents. Do not compare different document sets.
3. Check every reference answer included in the paper against the PDF and freeze
   the question file before generating final answers. Only the five pilot rows
   have been checked here. Keep provenance and report exclusions.
4. Prepare the baseline to count context windows; confirm the GPU budget before
   a full run. See [paper evaluation commands](paper_evaluation.md). Run both
   arms with the agreed settings, including the same context/overflow protocol.
5. Use a shared rubric for medical correctness, completeness and claims not
   supported by the source. Prefer reviewing randomized outputs without the arm
   labels where practical. Preserve failures and refusals. Re-run the comparison
   after filling in the manual columns of both result CSVs.

An improvement over the document baseline supports a system-level difference.
To isolate the contribution of human review itself, add a matched arm using
pre-review annotations from the same PDFs, if that snapshot is available.
