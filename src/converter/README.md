# PDF → JSON / Markdown Converter

Converts PDF files to structured JSON and/or Markdown using Docling (layout analysis, OCR, table extraction).

## Model Weights

Model weights are **not included** in this repository and must be downloaded manually.

### 1. Install huggingface_hub

```bash
pip install huggingface_hub
```

### 2. Download Docling models

```bash
hf download docling-project/docling-models --local-dir models/docling/docling-project--docling-models
hf download docling-project/docling-layout-heron --local-dir models/docling/docling-project--docling-layout-heron
hf download docling-project/CodeFormulaV2 --local-dir models/docling/docling-project--CodeFormulaV2
hf download docling-project/DocumentFigureClassifier-v2.5 --local-dir models/docling/docling-project--DocumentFigureClassifier-v2.5
```

### 3. Download EasyOCR weights

```bash
mkdir -p models/docling/EasyOcr
wget -O models/docling/EasyOcr/craft_mlt_25k.zip https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip
wget -O models/docling/EasyOcr/latin_g2.zip https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/latin_g2.zip
unzip -o models/docling/EasyOcr/craft_mlt_25k.zip -d models/docling/EasyOcr
unzip -o models/docling/EasyOcr/latin_g2.zip -d models/docling/EasyOcr
rm models/docling/EasyOcr/craft_mlt_25k.zip models/docling/EasyOcr/latin_g2.zip
```

> ⚠️ Verify the EasyOCR URLs at https://github.com/JaidedAI/EasyOCR/releases before running.

### Expected folder structure after download

```
models/
├── docling/
│   ├── docling-project--docling-models/
│   ├── docling-project--docling-layout-heron/
│   ├── docling-project--CodeFormulaV2/
│   ├── docling-project--DocumentFigureClassifier-v2.5/
│   └── EasyOcr/
│       ├── craft_mlt_25k.pth
│       └── latin_g2.pth
```

## Configuration

All settings are at the top of `pdf_to_json_md.py`:

| Variable | Default | Description |
|---|---|---|
| `INPUT_PATH` | `.../input` | Folder or single PDF file to process |
| `OUTPUT_DIR` | `.../output` | Where JSON/Markdown files are written |
| `OUTPUT_FORMAT` | `"both"` | `"json"`, `"markdown"`, or `"both"` |
| `DEVICE` | `"cuda"` | `"cuda"`, `"cpu"`, `"auto"`, or `"mps"` |
| `OCR_LANGS` | `["de", "en"]` | OCR languages |
| `FORCE_FULL_PAGE_OCR` | `True` | Run OCR on every page regardless of embedded text |
| `SAVE_ALL_TABLES_AS_IMAGE` | `True` | Export tables as PNG screenshots instead of structured cells |
| `EXPORT_PAGE_IMAGES` | `True` | Save extracted images to `output/images/` |
| `ENABLE_CHUNKING` | `True` | Split large PDFs into chunks for processing |
| `CHUNK_SIZE_PAGES` | `25` | Pages per chunk |
| `CHUNK_THRESHOLD_PAGES` | `26` | PDFs larger than this are chunked |
| `IMAGES_SCALE` | `2.5` | Render scale for extracted images (higher = better quality) |
| `DOCLING_DATA_DIR` | `.../models/docling` | Path to Docling model weights |
| EasyOCR weights | `.../models/docling/EasyOcr` | EasyOCR weights used by Docling OCR |

If you are running on a different machine, update `DOCLING_DATA_DIR` at the top of the script. Docling and the fallback EasyOCR reader both expect EasyOCR weights in the `EasyOcr/` subfolder under that directory. Do not put these files in `models/easyocr/`.

## Usage

Place your PDF files in the `input/` folder, then run:

```bash
source venv/bin/activate
python pdf_to_json_md.py
```

To process a single file instead of a folder, set `INPUT_PATH` to the full path of the PDF.

## Output Structure

```
output/
├── document.json
├── document.md
└── images/
    └── document/
        ├── p001_img001.png
        └── p002_img002.png
```

### JSON structure

Each JSON file contains:

```json
{
  "jobId": "...",
  "docId": "filename.pdf",
  "totalPages": 10,
  "processingTimeSeconds": 42.1,
  "status": "completed",
  "pages": [
    {
      "pageNumber": 0,
      "blobs": [
        {
          "type": "text",
          "value": "...",
          "bbox": { "x1": 0.1, "y1": 0.05, "x2": 0.9, "y2": 0.12 },
          "sectionTitle": "Introduction"
        }
      ]
    }
  ]
}
```

Blob types: `text`, `title`, `section_header`, `table`, `picture`, `list_item`, `caption`, `footnote`, `formula`, `page_header`, `page_footer`, `code`

Bounding boxes are normalized to `[0, 1]` relative to page dimensions (`x1/y1` = top-left, `x2/y2` = bottom-right).
