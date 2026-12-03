<div align="center">

# SOPA-RAG

### Clinician-in-the-loop RAG for Medical Guidelines

**System Demonstration — NAACL (under review)**

Narges Baba Ahmadi¹ · Saber Fazliahmadi¹ · Pablo Perez¹ · Niloufar Baba Ahmadi¹ · Devansh Adwani¹ · Reza Eftekharzadeh² · Sören Spiegel³ · Jan Strich¹

¹ Hub of Computing and Data Science (HCDS), University of Hamburg, Germany<br>
² Department of Anesthesiology, University Medical Center Hamburg-Eppendorf (UKE), Germany<br>
³ Institute for Applied Medical Informatics, University Medical Center Hamburg-Eppendorf (UKE), Germany

![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)
![SQLite](https://img.shields.io/badge/database-SQLite-003B57.svg)
![Docker](https://img.shields.io/badge/deploy-Docker%20(CPU)-2496ED.svg)
![Status](https://img.shields.io/badge/status-demo%20system-orange.svg)
![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey.svg)

**[Live Demo →](https://sopa-rag.demo.hcds.uni-hamburg.de/)**

</div>

> [!WARNING]
> **Research prototype — not for clinical use.** SOPA-RAG is a research system that supports clinicians in locating and reviewing guideline recommendations. It does not make autonomous treatment decisions. Model outputs may contain errors and must be verified by a qualified clinician against the original SOP.

---

## Abstract

Clinical standard operating procedures (SOPs) contain recommendations for treating patients and consist of a combination of text, tables, and figures, making it difficult to extract structured information. We introduce **SOPA-RAG (SOP Annotation with Retrieval-Augmented Generation)**, an integrated annotation and question-answering app that creates source-linked, clinician-reviewed annotations. Clinicians can annotate SOPs in a side-by-side view, and our system provides a multi-reviewer workflow that resolves disagreements and is easy to update. We evaluate SOPA-RAG on 169 pages of German SOPs and create 1,397 annotations for review. Clinicians rated our annotation tool on the System Usability Scale, and it scored 80.94. SOPA-RAG demonstrates an integrated workflow for maintaining verifiable clinical knowledge and providing clinicians fast access to gold-standard recommendations.

---

## 1. Overview

When clinicians assess patients and plan medication or therapy, they rely on guidelines and SOPs to support their decisions. These long-form documents contain figures, multi-level tables, and specialized medical language. A single recommendation is often spread across a table row, its headers, and a footnote, so plain keyword search or fixed-size chunking loses the conditions under which a rule applies. Errors in this process could lead to inappropriate treatment and serious patient harm, so clinician review remains essential.

SOPA-RAG converts recommendations from **text, tables, and figures** into structured clinical annotations that preserve the recommendation, its conditions, and the supporting PDF passage. Clinicians can accept, edit, reject, or add annotations, while a role-based workflow resolves disagreements across reviewers. The selected versions are the only annotations available to the QA system, and accepted changes update the knowledge base without re-extracting the source PDFs.

**Contributions.**

- An integrated approach for clinician-reviewed annotation of recommendations across text, tables, and figures in complex SOPs, with a QA system built on the resulting source-linked annotations.
- A human evaluation with eight clinicians using the System Usability Scale, with a mean score of **80.94** for the annotation tool.
- A QA evaluation on 169 pages of German SOPs and 1,397 automatically created annotations.

**Corpus.** The evaluation covers 169 pages of German SOPs for preoperative assessment and perioperative care, including lung surgery, oesophageal resection, and perioperative hydrocortisone substitution, plus the DGAI/DGCH/DGIM recommendation and the 2021 guideline on neuraxial anaesthesia under antithrombotic medication. The corpus contains clinical guidelines and SOPs only; no patient data is included.

---

## 2. System

SOPA-RAG is a FastAPI web application built on a SQLite annotation store. Two workflow phases are connected by a human-in-the-loop review interface.

```text
(a) KNOWLEDGE EXTRACTION & CLINICAL REVIEW

 Guideline PDFs ──▶ Docling ──▶ Text / table / figure chunks
                    EasyOCR · TableFormer
                                         │
                                         ▼
                              Qwen3.6-27B annotation (vLLM)
                              schema-constrained JSON + evidence
                                         │
                                         ▼
                    SQLite annotation store + clinician review
                    Accept · Edit · Reject · Add
                    multi-reviewer decisions · adjudication · audit log
                                         │
                                         ▼
                              verified annotations
(b) CLINICAL QUESTION ANSWERING
                                         │
 Question ──▶ Hybrid retrieval ──▶ RRF ──▶ MedGemma-4B-IT
              FTS5/BM25 (sparse)            grounded answer
              MiniLM + FAISS (dense)        with PDF/page citations
```

### 2.1 PDF conversion

[Docling](https://github.com/docling-project/docling) converts each SOP into structured JSON/Markdown. The converter (`src/converter/`) uses:

- the **Docling layout model** to recover page layout, keeping page numbers and **bounding boxes normalized to the page size** for every text block and table, so evidence can be highlighted at any resolution;
- **TableFormer** in accurate mode to recover table structure;
- **EasyOCR** configured for German and English.

Cleanup steps restore the reading order of two-column pages, map symbol fonts (e.g. recommendation-grade arrows) to standard characters, cross-check the text against the PDF's own text layer, and remove recurring headers and footers. Tables are saved as high-resolution images for the vision-language model, with the recognized cell structure kept as a fallback.

### 2.2 Knowledge extraction and clinical review

**Annotation.** Qwen3.6-27B annotates narrative text, exported tables, and figures. Each annotation contains the supporting evidence, a clinical summary, relevant context and conditions, the recommendation type, strength and certainty, actions, and timing. Automated checks verify that recorded details are supported by the linked evidence and appear in the appropriate fields. If a check fails, the system sends the annotation and the issue back to the model for one repair attempt. If the issue remains unresolved, the annotation's certainty is set to *speculative*.

**Clinical review.** Annotations and their original model outputs are stored in SQLite. Clinicians can accept, edit, or reject each annotation. For opposing accept and reject votes, an administrator can use a majority vote or review the decisions directly. When reviewers submit different edits, the administrator compares the proposed versions and selects the canonical one. These disagreements are treated as conflicts, and the annotation is not available for question answering until resolved. The original model output is never overwritten, and every action is recorded in an audit log.

### 2.3 Clinical question answering

Verified annotations are indexed for both keyword and semantic search:

- **Sparse:** SQLite FTS5 with BM25 ranking.
- **Dense:** multilingual MiniLM embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) searched with FAISS.
- **Fusion:** weighted Reciprocal Rank Fusion (κ = 60) combines the two rankings and returns *k* = 8 annotations.

MedGemma-4B-IT generates the answer from the retrieved annotations. The prompt instructs it to rely only on the supplied evidence, cite the annotations that support each claim, and state when the evidence does not answer the question. Each citation resolves to the source PDF, page number, annotation identifier, review status, and verbatim source excerpt, so users can inspect the evidence without leaving the conversation.

---

## 3. Demonstration

A live demo is available at **[sopa-rag.demo.hcds.uni-hamburg.de](https://sopa-rag.demo.hcds.uni-hamburg.de/)**.

SOPA-RAG runs in the browser with personal accounts. Reviewers check and correct annotations; administrators additionally upload documents, manage users, inspect logs, settle disagreements, and download the curated knowledge base. The demo focuses on three main views:

| View | What it shows |
|---|---|
| **Evidence Review** | Each structured annotation next to its source page, with the supporting evidence highlighted. In *Browse PDF* mode, selecting any passage lists the annotations extracted from it, with a one-click jump to the annotation. |
| **Team Review** | A matrix with one row per annotation and one column per reviewer, showing consensus state and individual decisions. Vote conflicts and edit conflicts are flagged and can be resolved by majority vote or by choosing a canonical version in a side-by-side diff. |
| **Clinical QA** | A chat assistant over annotations that are eligible after review. Answers cite supporting annotations inline, name the source PDF and page, and expand to show the annotation and verbatim evidence. |

Reviewers can search annotations and filter them by category (e.g. medication, diagnostic, procedure) to prioritize what to review first. If extraction missed a recommendation, a reviewer can select the source passage in the PDF and add the annotation through the same structured form.

---

## 4. Evaluation

### 4.1 Clinical question answering

The QA dataset contains 40 German questions from three SOPs: 15 on lung surgery, 15 on oesophageal resection, and 10 on perioperative hydrocortisone supplementation. The comparison covers no context, Docling text, AI annotations, and reviewed annotations. References were revised against the PDFs after the initial analysis, while question IDs, wording, and page labels were kept fixed.

| Configuration | Accuracy (%) | Factual precision (%) |
|---|---:|---:|
| No context | 12.5 | – |
| Docling | 57.5 | 52.1 |
| AI annotations | 67.5 | 57.63 |
| Reviewed annotations | 65.0 | 56.15 |

*Revised-reference evaluation on 40 SOP questions. Factual precision is a per-question macro mean. Dashes indicate not applicable.*

Accuracy is the fraction of binary judgments scored 1 by Qwen3.6-27B at temperature 0, accepting equivalent wording but checking essential conditions, doses, and timing. Factual precision uses Ragas 0.4.4 with FactualCorrectness in precision mode.

These results do not establish that review improves automatic QA scores. On this small evaluation, reviewed annotations did not outperform the original model-generated annotations.

### 4.2 Human evaluation

Separate questionnaires assessed the annotation tool and the chatbot using the ten-item System Usability Scale (SUS), additional five-point ratings, feature requests, and free-text comments.

| System | SUS mean | SD | Median |
|---|---:|---:|---:|
| Annotation tool | 80.94 | 8.76 | 81.25 |
| Chatbot | 86.88 | 11.25 | 92.50 |

Respondents rated evidence highlighting highly (4.88/5) and the Accept/Edit/Reject workflow highly (4.63/5). Ratings were more mixed on whether extraction errors were rare (3.25/5) and whether review required reasonable effort (3.63/5). Chatbot feedback emphasized speed compared with manual reading (4.75/5) and reduced search effort (4.25/5), but was less positive about answer completeness (3.00/5) and trust (2.75/5).

---

## 5. Repository structure

```text
sopa-rag/
├── main.py                     # FastAPI app: auth, review/adjudication API, chat API
├── templates/
│   ├── index.html              # Single-page UI: library, annotations, team review, QA chat
│   └── login.html              # Login page
├── src/
│   ├── orchestrator.py         # Upload pipeline: convert → annotate → DB sync → highlights
│   ├── converter/              # Docling conversion, layout cleanup, table/figure export
│   ├── rule_extracter/
│   │   ├── annotator/          # VLM annotation: text, tables, flowcharts, validation
│   │   └── preprocessor/       # Page rendering, logo filtering, VLM input preparation
│   ├── chatbot/                # Indexing, hybrid retrieval, grounded answering, citations
│   ├── chatbot_eval/           # QA evaluation, paper baseline, metrics, reports
│   └── no context eval/        # No-context baseline evaluation
├── prompts/                    # Prompt templates used in the system and evaluation
├── docs/                       # Evaluation methodology and paper baseline notes
├── tests/                      # Tests for the evaluation and metric code
├── database_seeder.py          # Import existing annotation files into SQLite
├── generate_highlights.py      # Batch-render evidence highlights for existing annotations
├── requirements-core.txt       # Web tier dependencies (no GPU)
├── requirements.txt            # Full pipeline dependencies (GPU server)
├── requirements-paper-metrics.txt
├── Dockerfile                  # CPU-only image for the web tier
├── docker-compose.yml          # Compose service with persistent volumes
├── DOCKER_DEPLOY.md            # Deployment notes
└── LICENSE                     # Creative Commons Attribution 4.0 International
```

Generated and restricted artifacts are not part of the public repository:

```text
uploads/                        # Source SOP PDFs
data/conversion_output/         # Docling JSON/Markdown + extracted images
annotated/{annotation,evidence,rejected}/   # Extraction outputs
outputs/annotations_highlights/ # Highlight PNGs per document
uke_database.db                 # SQLite database (created on first start)
```

---

## 6. Setup

> **Prerequisites:** Python 3.11 and Git. The web tier needs **no GPU**. A GPU is needed only for converting and annotating new PDFs, and for serving the models.

### 6.1 Web application (CPU)

```bash
# 1. Clone
git clone <repository-url>
cd sopa-rag

# 2. Virtual environment
python -m venv venv
source venv/bin/activate            # Windows PowerShell: .\venv\Scripts\Activate.ps1

# 3. Web tier dependencies
pip install -r requirements-core.txt
pip install sentence-transformers faiss-cpu   # dense retrieval (optional)

# 4. Configuration
#    Set SESSION_SECRET, DEFAULT_ADMIN_USERNAME, and DEFAULT_ADMIN_PASSWORD
#    in the application configuration before the first start.

# 5. Start
python main.py
```

Open **http://127.0.0.1:8080**. On first start the app creates and migrates `uke_database.db` and, if the user table is empty, creates the administrator account. Change the initial password after the first login and create a personal account for every reviewer.

> [!NOTE]
> With the dense packages installed, the QA assistant uses **hybrid retrieval** (FTS5/BM25 + multilingual MiniLM/FAISS). Without them, it falls back to a lightweight lexical-only mode that needs only `requirements-core.txt`.

### 6.2 Docker (CPU-only web tier)

```bash
docker compose up -d --build
```

Open **http://SERVER_ADDRESS:8090**. The following paths are mounted from the project folder, so reviews and database changes persist across restarts:

```text
./uke_database.db  ./uploads  ./outputs  ./annotated  ./data
```

See [`DOCKER_DEPLOY.md`](DOCKER_DEPLOY.md) for details.

### 6.3 Full pipeline (GPU server)

Converting and annotating new PDFs needs the full dependency set, local Docling/EasyOCR weights, and a running annotation model. `torch`, `docling`, `paddlepaddle`, and `easyocr` need CUDA.

```bash
pip install -r requirements.txt
```

**Docling and EasyOCR weights.** Download the models into `../models/docling/`, next to the repository folder:

```bash
pip install -U huggingface_hub
mkdir -p ../models/docling/EasyOcr

hf download docling-project/docling-models               --local-dir ../models/docling/docling-project--docling-models
hf download docling-project/docling-layout-heron         --local-dir ../models/docling/docling-project--docling-layout-heron
hf download docling-project/CodeFormulaV2                --local-dir ../models/docling/docling-project--CodeFormulaV2
hf download docling-project/DocumentFigureClassifier-v2.5 --local-dir ../models/docling/docling-project--DocumentFigureClassifier-v2.5

wget -O ../models/docling/EasyOcr/craft_mlt_25k.zip https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip
wget -O ../models/docling/EasyOcr/latin_g2.zip      https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/latin_g2.zip
unzip -o ../models/docling/EasyOcr/craft_mlt_25k.zip -d ../models/docling/EasyOcr
unzip -o ../models/docling/EasyOcr/latin_g2.zip      -d ../models/docling/EasyOcr
rm ../models/docling/EasyOcr/*.zip
```

The converter reads `../models/docling` through `DOCLING_DATA_DIR`. EasyOCR weights must be in `../models/docling/EasyOcr/` (`craft_mlt_25k.pth`, `latin_g2.pth`). The Docling conversion module is documented in [`src/converter/README.md`](src/converter/README.md).

The pipeline also expects:

- an OpenAI-compatible server for **Qwen3.6-27B**, configured in `src/rule_extracter/annotator/annotation_config.yaml`;
- an OpenAI-compatible server for **MedGemma-4B-IT** for question answering.

Model endpoints and defaults are described in [`src/rule_extracter/annotator/README.md`](src/rule_extracter/annotator/README.md) and [`src/chatbot/README.md`](src/chatbot/README.md).

### 6.4 Import existing outputs

If annotation/evidence files already exist, they can be imported without re-running the pipeline:

```bash
python database_seeder.py      # imports annotated/annotation + annotated/evidence into SQLite
python generate_highlights.py  # renders highlight PNGs (needs matching PDFs in uploads/)
```

> [!WARNING]
> `database_seeder.py` re-imports from scratch and **wipes all existing reviews**. Use it only to bootstrap a fresh database.

---

## 7. Reproducing the evaluation

The evaluation code is in [`src/chatbot_eval/`](src/chatbot_eval/). Methodology and exact commands for the document baseline and annotation RAG arms are in [`docs/paper_evaluation.md`](docs/paper_evaluation.md) and [`src/chatbot_eval/PAPER_README.md`](src/chatbot_eval/PAPER_README.md). Metric definitions are in [`src/chatbot_eval/METRICS_README.md`](src/chatbot_eval/METRICS_README.md) and [`docs/chatbot_evaluation.md`](docs/chatbot_evaluation.md).

```bash
# Paper evaluation runner (baseline and annotation RAG)
python -m src.chatbot_eval.paper_runner --help

# General QA evaluation
python -m src.chatbot_eval.runner \
  --ground-truth data/ground_truth/rag_ground_truth_qa.xlsx \
  --db uke_database.db \
  --output outputs/chatbot_eval \
  --top-k 8
```

For reproducible results, record the model name, `--top-k`, `CHATBOT_INPUT_CHAR_BUDGET`, `CHATBOT_MAX_TOKENS`, and whether dense retrieval was active with every run.

Prompt templates for annotation, visual evidence extraction, clinical QA, no-context generation, and answer judging are in [`prompts/`](prompts/). The complete annotation schema is shown in Appendix B of the paper.

---

## 8. Limitations

- **Limited evaluation scope.** The evaluation covers 169 pages of German SOPs, with 40 QA questions drawn from three SOPs. It does not establish generalization to other institutions, specialties, languages, or document formats.
- **Automatic, reference-dependent metrics.** QA scores are not independent assessments of clinical correctness. The revised PDF-derived references and model-based judgments may contain errors or share model biases, and factual precision does not measure answer completeness.
- **Incomplete assessment of clinical review.** The review experiment considers curation and editing of machine-generated annotations; no manually authored annotations were added. Modality-specific accuracy and inter-annotator agreement are not reported.
- **Small, self-reported human evaluation.** The usability study is questionnaire-based rather than a longitudinal study in clinical practice. High SUS scores do not establish answer correctness, clinical safety, or improved patient outcomes.

---

## 9. Ethics and data availability

SOPA-RAG is intended to support clinicians in locating and reviewing guideline recommendations, not to make autonomous treatment decisions. Model-generated annotations and answers can omit clinical conditions, misinterpret abbreviations, or cite sources that do not support a claim. Source links, review states, and adjudication make such errors easier to inspect, but they do not guarantee correctness. Clinicians must verify the original SOP and exercise professional judgment before acting on any output.

The evaluated knowledge base consists of SOPs rather than patient records, and the study reports questionnaire outcomes without participant identities or patient-level information. The source guideline PDFs, extraction outputs, and database belong to the clinical partners and are **not redistributed** with this repository. Any deployment using patient-specific information would require appropriate privacy protections, access controls, institutional review, and validation under local clinical governance.

---

## 10. License

This repository is licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. See [`LICENSE`](LICENSE) for the full legal code.

You may share and adapt the material for any purpose, including commercially, provided that you:

- give appropriate credit to the authors;
- provide a link to the license; and
- indicate if changes were made.

The source SOP PDFs, extraction outputs, and database belong to the clinical partners and are **not** covered by this license; do not redistribute them without permission.
