#!/usr/bin/env python3
"""
PDF → JSON (+ optional Markdown) using Docling (layout + OCR + tables).
"""

from __future__ import annotations

import argparse
import gc
import io
import io
import json
import multiprocessing
import os
import re
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    TableFormerMode,
    TableStructureOptions,
    ThreadedPdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.exceptions import ConversionError
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItem, DoclingDocument, PictureItem, TableItem
from docling_core.types.io import DocumentStream
from loguru import logger
from numpy.typing import NDArray
from PIL import Image, ImageFilter, ImageOps
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel
from pypdf import PdfReader, PdfWriter


# =============================================================================
# USER CONFIG
# =============================================================================

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
UKE_ROOT: Path = PROJECT_ROOT.parent

INPUT_PATH: Path = PROJECT_ROOT / "input"
OUTPUT_DIR: Path = PROJECT_ROOT / "data" / "conversion_output"
OUTPUT_FORMAT: Literal["json", "markdown", "both"] = "both"

DOCLING_DATA_DIR: Path = UKE_ROOT / "models" / "docling"
EASYOCR_CACHE_DIR: Path = DOCLING_DATA_DIR / "EasyOcr"

OCR_LANGS: list[str] = ["de", "en"]
DEVICE: Literal["cpu", "cuda", "auto", "mps"] = "cuda"

# FORCE_FULL_PAGE_OCR: bool = True
FORCE_FULL_PAGE_OCR: bool = False

THREADS: int | None = None

OCR_BATCH_SIZE: int = 4
LAYOUT_BATCH_SIZE: int = 8
TABLE_BATCH_SIZE: int = 4

IMAGES_SCALE: float = 2.5
TABLE_DO_CELL_MATCHING: bool = False
TABLE_MODE: TableFormerMode = TableFormerMode.ACCURATE
EASYOCR_CONFIDENCE_THRESHOLD: float = 0.25

ENABLE_CELL_OCR_FALLBACK: bool = True
CELL_OCR_SCALE: float = 3.0
CELL_OCR_PAD_FRACTION: float = 0.15
CELL_OCR_MIN_UPSCALE: int = 3
CELL_OCR_MAX_CHARS: int = 12
DEBUG_CELL_CROPS_DIR: Path | None = None
DEBUG_SYMBOL_EXTRACTION: bool = False

# When True, ALL tables are saved as PNG screenshots instead of markdown/cell
# data. The blob becomes a TextBlob with type=PICTURE and an image_path, just
# like any other exported image. Set False to keep tables as structured text.
SAVE_ALL_TABLES_AS_IMAGE: bool = True

SYMBOL_FONT_MAP: dict[str, str] = {
    "\uf0e7": "⇐",
    "\uf0e8": "⇔",
    "\uf0e9": "⇒",
    "\uf0ea": "↑",
    "\uf0eb": "↓",
    "\uf06e": "↓",
    "\uf06f": "↑",
    "\uf044": "↓",
    "\uf045": "↑",
    "\uf0ab": "↔",
    "\uf0da": "↑↑",
    "\uf0db": "↓↓",
    "\uf0dc": "↓",
    "\uf0dd": "↑",
    "\uf04e": "↑↑",
    "\uf04f": "↓↓",
    "\uf050": "⇔",
    "\uf071": "⇔",
    "\uf072": "↑↑",
    "\uf073": "↓↓",
}

ENABLE_CHUNKING: bool = True
CHUNK_SIZE_PAGES: int = 25
CHUNK_THRESHOLD_PAGES: int = 26
RECURSIVE_PDF_GLOB: bool = False

SORT_BLOBS_BY_READING_POSITION: bool = True
CLEAN_SECTION_HEADER_NUMBERS: bool = False
ASSIGN_SECTION_TO_BLOBS: bool = True
REGENERATE_PAGE_MARKDOWN_FROM_BLOBS: bool = True

INFER_NESTED_LIST_LEVELS: bool = True
LIST_INDENT_EPSILON: float = 0.018

ENABLE_COLUMN_LAYOUT: bool = True
COLUMN_SPLIT_X: float = 0.5
COLUMN_MIN_ELEMENTS: int = 4
COLUMN_FULL_WIDTH_RATIO: float = 0.58

EXPORT_PAGE_IMAGES: bool = True
IMAGE_OUTPUT_SUBDIR: str = "images"

BLOB_TALL_THRESHOLD: float = 0.4
_BLOB_RELIABLE_BBOX_TYPES = frozenset({"table", "picture", "section_header", "title"})


# =============================================================================
# Pipeline settings
# =============================================================================


@dataclass
class PipelineSettings:
    device: str = "cuda"
    ocr_lang: list[str] = field(default_factory=lambda: ["de", "en"])
    data_dir: str = ""
    threads: int = 4
    force_full_page_ocr: bool = False
    ocr_batch_size: int = 4
    layout_batch_size: int = 8
    table_batch_size: int = 4
    enable_chunking: bool = True
    chunk_size_pages: int = 25
    chunk_threshold_pages: int = 26
    images_scale: float = 2.5
    easyocr_confidence_threshold: float = 0.25
    table_do_cell_matching: bool = False


def _build_pipeline_from_user_config() -> PipelineSettings:
    dd = str(DOCLING_DATA_DIR.resolve())
    threads = THREADS if THREADS is not None else max(1, multiprocessing.cpu_count() // 2)
    return PipelineSettings(
        device=DEVICE,
        ocr_lang=list(OCR_LANGS),
        data_dir=dd,
        threads=threads,
        force_full_page_ocr=FORCE_FULL_PAGE_OCR,
        ocr_batch_size=OCR_BATCH_SIZE,
        layout_batch_size=LAYOUT_BATCH_SIZE,
        table_batch_size=TABLE_BATCH_SIZE,
        enable_chunking=ENABLE_CHUNKING,
        chunk_size_pages=CHUNK_SIZE_PAGES,
        chunk_threshold_pages=CHUNK_THRESHOLD_PAGES,
        images_scale=IMAGES_SCALE,
        easyocr_confidence_threshold=EASYOCR_CONFIDENCE_THRESHOLD,
        table_do_cell_matching=TABLE_DO_CELL_MATCHING,
    )


PIPELINE = _build_pipeline_from_user_config()

__cache_converters: dict[tuple[tuple[str, ...], bool, str], DocumentConverter] = {}
__MAX_CACHE_SIZE = 2
__easyocr_reader = None


# =============================================================================
# JSON schema models
# =============================================================================


class BlobType(StrEnum):
    UNKNOWN = "unknown"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    FORMULA = "formula"
    LIST_ITEM = "list_item"
    PAGE_FOOTER = "page_footer"
    PAGE_HEADER = "page_header"
    PICTURE = "picture"
    SECTION_HEADER = "section_header"
    TABLE = "table"
    TEXT = "text"
    TITLE = "title"
    DOCUMENT_INDEX = "document_index"
    CODE = "code"
    PARAGRAPH = "paragraph"
    REFERENCE = "reference"


class WordType(StrEnum):
    TEXT = "text"
    NUMBER = "number"
    NUMBER_STRING = "number_string"
    DATE = "date"
    CURRENCY = "currency"
    TIME = "time"
    PERCENTILE = "percentile"
    IMAGE = "image"


class BaseSchema(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )


class Bbox(BaseSchema):
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)

    @field_validator("x1", "x2", "y1", "y2", mode="before")
    @classmethod
    def clip(cls, value: float) -> float:
        if value < 0 or value > 1:
            logger.warning(f"Coordinate value clipped to [0, 1] range, was '{value}'.")
            return float(np.clip(value, 0, 1))
        return value

    def to_numpy(self) -> NDArray[np.float64]:
        return np.array([self.x1, self.y1, self.x2, self.y2])


class Word(BaseSchema):
    value: str
    bboxes: list[Bbox]
    spacing: str = " "
    parsed_type: WordType = WordType.TEXT
    parsed_value: str | None = None


class Cell(BaseSchema):
    value: str | list[Word]
    row_index: int
    col_index: int
    bbox: Bbox


class BaseBlob(BaseSchema):
    type: BlobType
    value: str | None = None
    bbox: Bbox | None = None
    section_title: str | None = None
    list_level: int | None = None
    image_path: str | None = None


class TextBlob(BaseBlob):
    type: BlobType = BlobType.TEXT
    words: list[Word] | None = None


class TableBlob(BaseBlob):
    type: BlobType = BlobType.TABLE
    cells: list[Cell]
    num_rows: int
    num_cols: int
    value: str | None = None


Blob = TextBlob | TableBlob


@dataclass
class _ImageExportState:
    doc_stem: str
    images_dir: Path
    counter: int = 0


_image_export_state: _ImageExportState | None = None


class Page(BaseSchema):
    page_number: int
    blobs: list[Blob] = Field(default_factory=list)
    value: str | None = None
    value_docling: str | None = None
    words: list[Word] = Field(default_factory=list)


# =============================================================================
# Utilities
# =============================================================================


def format_datetime(dt: datetime | None = None) -> str:
    if dt is None:
        dt = datetime.now(timezone.utc)
    return dt.isoformat()


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        return len(reader.pages)
    except Exception as e:
        raise ValueError(f"Failed to read PDF: {e}") from e


def split_pdf_into_chunks(pdf_bytes: bytes, chunk_size: int) -> list[tuple[int, int, bytes]]:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError("PDF has no pages")
    chunks: list[tuple[int, int, bytes]] = []
    for start_page in range(0, total_pages, chunk_size):
        end_page = min(start_page + chunk_size, total_pages)
        writer = PdfWriter()
        for page_num in range(start_page, end_page):
            writer.add_page(reader.pages[page_num])
        buf = io.BytesIO()
        writer.write(buf)
        chunks.append((start_page, end_page, buf.getvalue()))
    return chunks


def discover_pdf_paths(input_path: Path) -> list[Path]:
    input_path = input_path.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {input_path}")
        return [input_path]
    pattern = "**/*.pdf" if RECURSIVE_PDF_GLOB else "*.pdf"
    pdfs = sorted(input_path.glob(pattern))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found under {input_path} ({pattern})")
    return pdfs


def apply_runtime_env() -> None:
    os.makedirs(PIPELINE.data_dir, exist_ok=True)
    os.makedirs(str(EASYOCR_CACHE_DIR), exist_ok=True)
    os.environ["EASYOCR_CACHE_DIR"] = str(EASYOCR_CACHE_DIR.resolve())


# =============================================================================
# Blob sort key
# =============================================================================


def _blob_sort_y(blob: "Blob") -> float:
    if blob.bbox is None:
        return 1.0
    height = blob.bbox.y2 - blob.bbox.y1
    if blob.type.value in _BLOB_RELIABLE_BBOX_TYPES:
        return blob.bbox.y1
    if height > BLOB_TALL_THRESHOLD:
        return blob.bbox.y2
    return blob.bbox.y1


# =============================================================================
# Cell crop OCR fallback
# =============================================================================


def _expand_bbox(bbox: BoundingBox, pad_fraction: float) -> BoundingBox:
    width = bbox.r - bbox.l
    height = bbox.t - bbox.b
    pad_w = width * pad_fraction
    pad_h = height * pad_fraction
    return BoundingBox(
        l=bbox.l - pad_w,
        t=bbox.t + pad_h,
        r=bbox.r + pad_w,
        b=bbox.b - pad_h,
        coord_origin=bbox.coord_origin,
    )


def _get_easyocr_reader():
    global __easyocr_reader
    if __easyocr_reader is not None:
        return __easyocr_reader
    import easyocr

    use_gpu = PIPELINE.device in ("cuda", "auto")
    if PIPELINE.device == "auto":
        try:
            import torch
            use_gpu = torch.cuda.is_available()
        except ImportError:
            use_gpu = False

    __easyocr_reader = easyocr.Reader(
        PIPELINE.ocr_lang,
        gpu=use_gpu,
        model_storage_directory=str(EASYOCR_CACHE_DIR.resolve()),
        download_enabled=False,
    )
    return __easyocr_reader


def _upscale_pil(img: Image.Image, min_factor: int) -> Image.Image:
    w, h = img.size
    if w < 1 or h < 1:
        return img
    factor = max(min_factor, 200 // max(w, h, 1))
    if factor <= 1:
        return img
    return img.resize((w * factor, h * factor), Image.Resampling.LANCZOS)


def _preprocess_cell_remove_bg(pil_crop: Image.Image) -> Image.Image:
    img = pil_crop.convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    h, w = arr.shape[:2]
    sample_size = max(1, min(5, h // 4, w // 4))
    corners = [
        arr[:sample_size, :sample_size],
        arr[:sample_size, -sample_size:],
        arr[-sample_size:, :sample_size],
        arr[-sample_size:, -sample_size:],
    ]
    bg_color = np.median(np.concatenate([c.reshape(-1, 3) for c in corners], axis=0), axis=0)
    diff = np.abs(arr.astype(np.int32) - bg_color.astype(np.int32))
    dist = diff.max(axis=2)
    threshold = 60
    binary = np.where(dist < threshold, 255, 0).astype(np.uint8)
    result = Image.fromarray(binary, mode="L")
    result = _upscale_pil(result, CELL_OCR_MIN_UPSCALE)
    result = result.filter(ImageFilter.SHARPEN)
    return result


def _infer_symbol_from_cell_color(pil_crop: Image.Image) -> str:
    img = pil_crop.convert("RGB")
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    cy1, cy2 = h // 4, 3 * h // 4
    cx1, cx2 = w // 4, 3 * w // 4
    center = arr[cy1:cy2, cx1:cx2]
    if center.size == 0:
        return ""
    mean_r = float(center[:, :, 0].mean())
    mean_g = float(center[:, :, 1].mean())
    mean_b = float(center[:, :, 2].mean())
    if mean_g > 100 and mean_g > mean_r * 1.3 and mean_g > mean_b * 1.3:
        return "↑↑"
    if mean_r > 100 and mean_r > mean_g * 1.5 and mean_r > mean_b * 1.5:
        return "↓↓"
    if mean_r > 150 and mean_g > 100 and mean_b < 100 and abs(mean_r - mean_g) < 100:
        return "⇔"
    if mean_r > 80 and mean_r > mean_g * 2 and mean_r > mean_b * 2:
        return "↓↓"
    return ""


def _ocr_cell_with_preprocessing(pil_crop: Image.Image) -> str:
    reader = _get_easyocr_reader()

    def _run_ocr(arr: np.ndarray) -> str:
        parts = reader.readtext(arr, detail=0, paragraph=False)
        text = "".join(parts).strip().replace(" ", "")
        text = text.replace("O", "0").replace("o", "0")
        return text

    arr1 = np.array(_upscale_pil(pil_crop.convert("RGB"), CELL_OCR_MIN_UPSCALE))
    result = _run_ocr(arr1)
    if result:
        return result

    try:
        bg_removed = _preprocess_cell_remove_bg(pil_crop)
        arr2 = np.array(bg_removed.convert("RGB"))
        result = _run_ocr(arr2)
        if result:
            return result
        arr3 = np.array(ImageOps.invert(bg_removed).convert("RGB"))
        result = _run_ocr(arr3)
        if result:
            return result
    except Exception as e:
        logger.debug(f"Preprocessing OCR strategy failed: {e}")

    return ""


def _open_pdf_backend(pdf_bytes: bytes) -> tuple[PyPdfiumDocumentBackend, Path]:
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    path = Path(tmp.name)
    try:
        tmp.write(pdf_bytes)
        tmp.close()
        in_doc = InputDocument(
            path,
            format=InputFormat.PDF,
            backend=PyPdfiumDocumentBackend,
            filename=path.name,
        )
        return in_doc._backend, path
    except Exception:
        path.unlink(missing_ok=True)
        raise


def _normalize_symbol_text(text: str) -> str:
    result = text
    for pua, replacement in SYMBOL_FONT_MAP.items():
        result = result.replace(pua, replacement)
    if DEBUG_SYMBOL_EXTRACTION:
        for ch in result:
            cp = ord(ch)
            is_pua = 0xE000 <= cp <= 0xF8FF
            is_ctrl = cp < 0x20
            if is_pua or is_ctrl:
                logger.warning(
                    f"Unknown symbol codepoint after mapping: {repr(ch)} "
                    f"(U+{cp:04X}) — add to SYMBOL_FONT_MAP if it should be an arrow/symbol"
                )
    return result


def fill_empty_table_cells_from_pdf(
    pdf_bytes: bytes,
    doc: DoclingDocument,
    *,
    scale: float = CELL_OCR_SCALE,
    pad_fraction: float = CELL_OCR_PAD_FRACTION,
) -> int:
    if not ENABLE_CELL_OCR_FALLBACK:
        return 0

    import pypdfium2 as pdfium

    backend, tmp_path = _open_pdf_backend(pdf_bytes)
    raw_pdf = pdfium.PdfDocument(pdf_bytes)

    filled_text = 0
    filled_ocr = 0
    debug_dir = DEBUG_CELL_CROPS_DIR
    if debug_dir is not None:
        debug_dir = debug_dir.expanduser().resolve()
        debug_dir.mkdir(parents=True, exist_ok=True)

    try:
        for element, _level in doc.iterate_items():
            if not isinstance(element, TableItem):
                continue
            if not element.prov:
                continue
            page_no = element.prov[0].page_no
            page_backend = backend.load_page(page_no=page_no - 1)

            raw_page = raw_pdf[page_no - 1]
            page_h = raw_page.get_height()
            textpage = raw_page.get_textpage()

            for cell in element.data.table_cells:
                if (cell.text or "").strip():
                    continue
                if not cell.bbox:
                    continue

                bb = cell.bbox
                try:
                    if bb.coord_origin == CoordOrigin.BOTTOMLEFT:
                        tl_left   = bb.l
                        tl_bottom = bb.b
                        tl_right  = bb.r
                        tl_top    = bb.t
                    else:
                        tl_left   = bb.l
                        tl_right  = bb.r
                        tl_top    = page_h - bb.t
                        tl_bottom = page_h - bb.b

                    raw_text = textpage.get_text_bounded(
                        left=tl_left,
                        bottom=tl_bottom,
                        right=tl_right,
                        top=tl_top,
                    ).strip()
                    text_from_layer = _normalize_symbol_text(raw_text)
                    if DEBUG_SYMBOL_EXTRACTION and raw_text:
                        logger.debug(
                            f"Text layer p{page_no} r{cell.start_row_offset_idx} "
                            f"c{cell.start_col_offset_idx}: raw={repr(raw_text)} → {repr(text_from_layer)}"
                        )
                except Exception as e:
                    logger.debug(f"Text layer extraction failed p{page_no} "
                                 f"r{cell.start_row_offset_idx} c{cell.start_col_offset_idx}: {e}")
                    text_from_layer = ""

                if text_from_layer and len(text_from_layer) <= CELL_OCR_MAX_CHARS:
                    cell.text = text_from_layer
                    filled_text += 1
                    continue

                cropbox = _expand_bbox(cell.bbox, pad_fraction)
                try:
                    pil_crop = page_backend.get_page_image(scale=scale, cropbox=cropbox)
                except Exception as e:
                    logger.warning(
                        f"Cell crop failed page={page_no} "
                        f"r={cell.start_row_offset_idx} c={cell.start_col_offset_idx}: {e}"
                    )
                    continue
                if pil_crop is None:
                    continue

                new_text = _ocr_cell_with_preprocessing(pil_crop)

                if not new_text:
                    new_text = _infer_symbol_from_cell_color(pil_crop)

                if not new_text or len(new_text) > CELL_OCR_MAX_CHARS:
                    continue

                cell.text = new_text
                filled_ocr += 1
                if debug_dir is not None:
                    fname = (
                        f"p{page_no}_r{cell.start_row_offset_idx}"
                        f"_c{cell.start_col_offset_idx}_{new_text}.png"
                    )
                    pil_crop.save(debug_dir / fname)

            textpage.close()

        print(f"  Cell fill: {filled_text} from text layer, {filled_ocr} from OCR")
        return filled_text + filled_ocr
    finally:
        raw_pdf.close()
        tmp_path.unlink(missing_ok=True)


# =============================================================================
# Table screenshot helper
# =============================================================================


def _crop_table_from_pdf(
    pdf_bytes: bytes,
    page_no: int,
    bbox: "Bbox",
    scale: float = IMAGES_SCALE,
) -> Image.Image | None:
    """
    Render the table's bbox region from the PDF page to a PIL image.

    bbox is in the normalised [0,1] coordinate system (y1=top, y2=bottom).
    pypdfium2 uses bottom-left origin in PDF points, so we convert accordingly.
    """
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(pdf_bytes)
        page = pdf[page_no - 1]
        pw = page.get_width()
        ph = page.get_height()

        left        = bbox.x1 * pw
        right       = bbox.x2 * pw
        # normalised y1 is the TOP of the element; flip to PDF bottom-left coords
        top_pdf     = ph - bbox.y1 * ph   # larger value = near top of page
        bottom_pdf  = ph - bbox.y2 * ph   # smaller value = near bottom of element

        bitmap = page.render(
            scale=scale,
            crop=(left, bottom_pdf, pw - right, ph - top_pdf),
        )
        pil = bitmap.to_pil()
        page.close()
        pdf.close()
        return pil if (pil.width > 0 and pil.height > 0) else None
    except Exception as e:
        logger.warning(f"Table screenshot crop failed (page {page_no}): {e}")
        return None


def _save_element_image(pil: Image.Image, page_number_1based: int) -> str | None:
    """Save a PIL image to the images directory; return the relative path or None."""
    if _image_export_state is None:
        return None
    _image_export_state.counter += 1
    filename = f"p{page_number_1based:03d}_img{_image_export_state.counter:03d}.png"
    out_path = _image_export_state.images_dir / filename
    pil.convert("RGB").save(out_path, format="PNG")
    return f"{IMAGE_OUTPUT_SUBDIR}/{_image_export_state.doc_stem}/{filename}"


# =============================================================================
# Docling converter
# =============================================================================


def _cleanup_gpu_memory() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception as e:
        logger.warning(f"Failed to cleanup GPU memory: {e}")


def _enforce_gpu_memory_fraction() -> None:
    fraction_str = os.environ.get("PYTORCH_CUDA_MEMORY_FRACTION")
    if not fraction_str:
        return
    try:
        import torch
        if not torch.cuda.is_available():
            return
        fraction = float(fraction_str)
        if not 0.0 < fraction <= 1.0:
            logger.warning(f"PYTORCH_CUDA_MEMORY_FRACTION={fraction} out of (0,1] range, skipping")
            return
        torch.cuda.set_per_process_memory_fraction(fraction)
    except Exception as e:
        logger.warning(f"Failed to enforce GPU memory fraction: {e}")


def initialize_docling_models() -> None:
    _enforce_gpu_memory_fraction()
    _get_docling_converter(
        lang=tuple(PIPELINE.ocr_lang),
        force_full_page_ocr=PIPELINE.force_full_page_ocr,
    )
    if ENABLE_CELL_OCR_FALLBACK:
        _get_easyocr_reader()
    logger.info(f"Initialized {len(__cache_converters)} Docling converter(s)")


def _get_docling_converter(
    lang: tuple[str, ...],
    force_full_page_ocr: bool,
    device: str | None = None,
) -> DocumentConverter:
    actual_device = device or PIPELINE.device or AcceleratorDevice.AUTO
    key = (lang, force_full_page_ocr, actual_device)
    if key in __cache_converters:
        return __cache_converters[key]

    logger.info(
        f"Initializing DocumentConverter lang={lang}, "
        f"force_full_page_ocr={force_full_page_ocr}, device={actual_device}"
    )

    accelerator_options = AcceleratorOptions(
        num_threads=PIPELINE.threads,
        device=actual_device,
    )

    if actual_device == "cuda" or actual_device == AcceleratorDevice.CUDA:
        try:
            import torch
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("medium")
        except Exception as e:
            logger.warning(f"Failed to apply GPU optimizations: {e}")

    ocr_options = EasyOcrOptions(
        force_full_page_ocr=force_full_page_ocr,
        lang=list(lang),
        download_enabled=False,
        confidence_threshold=PIPELINE.easyocr_confidence_threshold,
    )

    pipeline_options = ThreadedPdfPipelineOptions(
        artifacts_path=PIPELINE.data_dir,
        ocr_options=ocr_options,
    )
    pipeline_options.accelerator_options = accelerator_options
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options = TableStructureOptions(
        mode=TABLE_MODE,
        do_cell_matching=PIPELINE.table_do_cell_matching,
    )

    if hasattr(pipeline_options, "images_scale"):
        pipeline_options.images_scale = PIPELINE.images_scale
    if hasattr(pipeline_options, "generate_page_images"):
        pipeline_options.generate_page_images = True
    if hasattr(pipeline_options, "generate_picture_images"):
        pipeline_options.generate_picture_images = True
    if hasattr(pipeline_options, "ocr_batch_size"):
        pipeline_options.ocr_batch_size = PIPELINE.ocr_batch_size
    if hasattr(pipeline_options, "layout_batch_size"):
        pipeline_options.layout_batch_size = PIPELINE.layout_batch_size
    if hasattr(pipeline_options, "table_batch_size"):
        pipeline_options.table_batch_size = PIPELINE.table_batch_size

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            InputFormat.IMAGE: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )

    if len(__cache_converters) < __MAX_CACHE_SIZE:
        __cache_converters[key] = converter

    return converter


def _combine_bounding_boxes(bboxes: list[Bbox]) -> Bbox:
    if not bboxes:
        return Bbox(x1=0, y1=0, x2=1, y2=1)
    x1 = min(bbox.x1 for bbox in bboxes)
    y1 = min(bbox.y1 for bbox in bboxes)
    x2 = max(bbox.x2 for bbox in bboxes)
    y2 = max(bbox.y2 for bbox in bboxes)
    return Bbox(x1=x1, y1=y1, x2=x2, y2=y2)


def _convert_docling_element_bbox_format(element: DocItem, doc: DoclingDocument) -> DocItem:
    page_size = None
    w = 1
    h = 1

    for prov in element.prov:
        page_num = prov.page_no
        page_size = doc.pages[page_num].size
        w, h = page_size.as_tuple()

        prov.bbox.l = np.clip(0, 1, prov.bbox.l / w)
        prov.bbox.r = np.clip(0, 1, prov.bbox.r / w)
        prov.bbox.t = np.clip(0, 1, 1 - prov.bbox.t / h)
        prov.bbox.b = np.clip(0, 1, 1 - prov.bbox.b / h)

    if page_size is not None and isinstance(element, TableItem):
        for c in element.data.table_cells:
            if c.bbox:
                c.bbox.l = np.clip(0, 1, c.bbox.l / w)
                c.bbox.r = np.clip(0, 1, c.bbox.r / w)
                c.bbox.t = np.clip(0, 1, 1 - c.bbox.t / h)
                c.bbox.b = np.clip(0, 1, 1 - c.bbox.b / h)
    return element


def _begin_image_export(doc_stem: str, output_dir: Path) -> None:
    global _image_export_state
    if not EXPORT_PAGE_IMAGES:
        _image_export_state = None
        return
    images_dir = output_dir / IMAGE_OUTPUT_SUBDIR / doc_stem
    images_dir.mkdir(parents=True, exist_ok=True)
    _image_export_state = _ImageExportState(doc_stem=doc_stem, images_dir=images_dir, counter=0)


def _end_image_export() -> None:
    global _image_export_state
    _image_export_state = None


def _picture_pil_image(
    element: PictureItem,
    doc: DoclingDocument,
    pdf_bytes: bytes | None = None,
) -> Image.Image | None:
    if element.image and element.image.pil_image:
        return element.image.pil_image

    try:
        pil = element.get_image(doc=doc)
        if pil is not None:
            return pil
    except Exception as e:
        logger.debug(f"get_image failed for picture: {e}")

    if pdf_bytes is not None and element.prov:
        try:
            import pypdfium2 as pdfium

            prov = element.prov[0]
            page_no = prov.page_no

            pdf = pdfium.PdfDocument(pdf_bytes)
            page = pdf[page_no - 1]
            pw = page.get_width()
            ph = page.get_height()

            bb = prov.bbox
            if bb.r > 1 or bb.t > 1:
                left   = bb.l
                bottom = bb.b
                right  = bb.r
                top    = bb.t
            else:
                left   = bb.l * pw
                right  = bb.r * pw
                top    = (1 - bb.t) * ph
                bottom = (1 - bb.b) * ph

            bitmap = page.render(
                scale=IMAGES_SCALE,
                crop=(left, bottom, pw - right, ph - top),
            )
            pil = bitmap.to_pil()
            page.close()
            pdf.close()
            if pil.width > 0 and pil.height > 0:
                return pil
        except Exception as e:
            logger.warning(f"pypdfium2 picture crop fallback failed: {e}")

    return None


def _export_picture_markdown(
    element: PictureItem,
    doc: DoclingDocument,
    page_number: int,
    bbox: Bbox,
    blob_type: BlobType,
    pdf_bytes: bytes | None = None,
) -> TextBlob | None:
    pil = _picture_pil_image(element, doc, pdf_bytes=pdf_bytes)
    page_idx = page_number + 1

    if pil is None:
        alt = "image"
        if hasattr(element, "text") and element.text:
            alt = element.text.strip()[:80]
        return TextBlob(
            value=f"![{alt}](page-{page_idx}-image)",
            bbox=bbox,
            type=blob_type if blob_type != BlobType.UNKNOWN else BlobType.PICTURE,
        )

    rel_path = _save_element_image(pil, page_idx)

    alt = "image"
    if hasattr(element, "text") and element.text:
        alt = re.sub(r"\s+", " ", element.text.strip())[:120]

    md = f"![{alt}]({rel_path})" if rel_path else f"![{alt}](page-{page_idx}-image)"

    return TextBlob(
        value=md,
        bbox=bbox,
        type=blob_type if blob_type != BlobType.UNKNOWN else BlobType.PICTURE,
        image_path=rel_path,
    )


def _convert_docling_element_to_blob(
    element: DocItem,
    parsed_doc_docling: DoclingDocument,
    *,
    page_number: int = 0,
    pdf_bytes: bytes | None = None,
) -> Blob | None:
    bboxes = [Bbox(x1=p.bbox.l, y1=p.bbox.t, x2=p.bbox.r, y2=p.bbox.b) for p in element.prov]
    bbox = _combine_bounding_boxes(bboxes)

    try:
        blob_type = BlobType(element.label.value)
    except ValueError:
        logger.warning(f"Unknown blob type for element {element.label.value}.")
        blob_type = BlobType.UNKNOWN

    if isinstance(element, PictureItem):
        return _export_picture_markdown(element, parsed_doc_docling, page_number, bbox, blob_type, pdf_bytes=pdf_bytes)

    if isinstance(element, TableItem):
        # ── Table-as-image path ──────────────────────────────────────────────
        # When SAVE_ALL_TABLES_AS_IMAGE is True, always screenshot the table
        # region from the PDF and emit a picture blob instead of table code.
        # Falls back to normal table code only if the screenshot fails.
        if SAVE_ALL_TABLES_AS_IMAGE and pdf_bytes is not None:
            page_no = element.prov[0].page_no if element.prov else (page_number + 1)
            pil = _crop_table_from_pdf(pdf_bytes, page_no, bbox)
            if pil is not None:
                rel_path = _save_element_image(pil, page_number + 1)
                if rel_path:
                    return TextBlob(
                        value=f"![table]({rel_path})",
                        bbox=bbox,
                        type=BlobType.PICTURE,
                        image_path=rel_path,
                    )
            logger.warning(f"Table screenshot failed page {page_no}, falling back to table code")

        # ── Normal table path (fallback or SAVE_ALL_TABLES_AS_IMAGE=False) ───
        table_data = [
            Cell(
                bbox=Bbox(x1=c.bbox.l, y1=c.bbox.t, x2=c.bbox.r, y2=c.bbox.b) if c.bbox else bbox,
                value=c.text,
                row_index=c.start_row_offset_idx,
                col_index=c.start_col_offset_idx,
            )
            for c in element.data.table_cells
        ]
        blob = TableBlob(
            cells=table_data,
            bbox=bbox,
            type=blob_type,
            num_rows=element.data.num_rows,
            num_cols=element.data.num_cols,
        )
        blob.value = element.export_to_markdown(doc=parsed_doc_docling)
        return blob

    try:
        elem_text = element.text  # type: ignore[attr-defined]
    except AttributeError:
        logger.warning(f"Element {element} does not have a text attribute.")
        return None
    return TextBlob(value=elem_text, bbox=bbox, type=blob_type)


def _post_process_docling_text(md_page_text: str) -> str:
    for char in ["ä", "ö", "ü", "ß", "Ä", "Ö", "Ü"]:
        md_page_text = md_page_text.replace(f" {char} ", char).replace(f"{char} ", char)
    md_page_text = md_page_text.replace(" ' '", '"')
    md_page_text = md_page_text.replace("&amp;", "&")
    return md_page_text


_SECTION_HEADER_NUM_RE = re.compile(r"^(\d{1,2})\s+(.+)$")
_SECTION_HEADER_TYPES = frozenset({BlobType.SECTION_HEADER, BlobType.TITLE})
_BLOB_TYPES_WITH_SECTION = frozenset(
    {
        BlobType.LIST_ITEM,
        BlobType.TEXT,
        BlobType.PARAGRAPH,
        BlobType.TABLE,
        BlobType.PICTURE,
        BlobType.CAPTION,
        BlobType.FOOTNOTE,
        BlobType.FORMULA,
        BlobType.REFERENCE,
        BlobType.CODE,
    }
)


def _blob_is_full_width(blob: Blob) -> bool:
    if blob.bbox is None:
        return False
    return (blob.bbox.x2 - blob.bbox.x1) >= COLUMN_FULL_WIDTH_RATIO


def _blob_x_center(blob: Blob) -> float:
    assert blob.bbox is not None
    return (blob.bbox.x1 + blob.bbox.x2) / 2


# =============================================================================
# Column layout sorting
# =============================================================================

def _detect_column_split_x(page_blobs: list[Blob]) -> float | None:
    centers: list[float] = []
    for blob in page_blobs:
        if blob.bbox is None:
            continue
        if _blob_is_full_width(blob):
            continue
        centers.append(_blob_x_center(blob))

    if len(centers) < COLUMN_MIN_ELEMENTS:
        return None

    sorted_c = sorted(centers)
    best_gap = 0.0
    best_mid: float | None = None
    for i in range(len(sorted_c) - 1):
        gap = sorted_c[i + 1] - sorted_c[i]
        if gap > best_gap:
            best_gap = gap
            best_mid = (sorted_c[i] + sorted_c[i + 1]) / 2

    if best_gap >= 0.12 and best_mid is not None and 0.2 < best_mid < 0.8:
        left_count = sum(1 for c in centers if c < best_mid)
        right_count = sum(1 for c in centers if c >= best_mid)
        if left_count >= 2 and right_count >= 2:
            return best_mid

    return None


def _sort_blobs_single_column(page_blobs: list[Blob]) -> list[Blob]:
    def sort_key(blob: Blob) -> tuple[float, float, int]:
        type_rank = 0 if blob.type in _SECTION_HEADER_TYPES else 1
        x1 = blob.bbox.x1 if blob.bbox else 0.0
        return (_blob_sort_y(blob), x1, type_rank)

    return sorted(page_blobs, key=sort_key)


def _sort_blobs_column_layout(page_blobs: list[Blob], split_x: float) -> list[Blob]:
    with_bbox = [b for b in page_blobs if b.bbox is not None]
    without_bbox = [b for b in page_blobs if b.bbox is None]

    sorted_blobs = sorted(
        with_bbox,
        key=lambda b: (_blob_sort_y(b), b.bbox.x1),  # type: ignore[union-attr]
    )

    def _pos_key(b: Blob) -> tuple[float, float]:
        return (_blob_sort_y(b), b.bbox.x1)  # type: ignore[union-attr]

    result: list[Blob] = []
    left_acc:  list[Blob] = []
    right_acc: list[Blob] = []

    def flush_columns() -> None:
        result.extend(sorted(left_acc, key=_pos_key))
        result.extend(sorted(right_acc, key=_pos_key))
        left_acc.clear()
        right_acc.clear()

    for blob in sorted_blobs:
        if _blob_is_full_width(blob):
            flush_columns()
            result.append(blob)
        elif _blob_x_center(blob) < split_x:
            left_acc.append(blob)
        else:
            right_acc.append(blob)

    flush_columns()
    return result + without_bbox


def _sort_blobs_reading_order(page_blobs: list[Blob]) -> list[Blob]:
    if not ENABLE_COLUMN_LAYOUT:
        return _sort_blobs_single_column(page_blobs)
    split_x = _detect_column_split_x(page_blobs)
    if split_x is None:
        return _sort_blobs_single_column(page_blobs)
    logger.debug(f"Two-column layout detected; split_x={split_x:.3f}")
    return _sort_blobs_column_layout(page_blobs, split_x)


# =============================================================================
# Post-processing helpers
# =============================================================================


def _blob_reading_sort_key(blob: Blob) -> tuple[float, float, int]:
    if blob.bbox is None:
        return (1.0, 1.0, 1)
    type_rank = 0 if blob.type in _SECTION_HEADER_TYPES else 1
    return (blob.bbox.y1, blob.bbox.x1, type_rank)


def _clean_section_header_value(value: str) -> str:
    value = value.strip()
    match = _SECTION_HEADER_NUM_RE.match(value)
    if match and len(match.group(2).strip()) > 1:
        return match.group(2).strip()
    return value


def _build_indent_anchors(x1_values: list[float], epsilon: float) -> list[float]:
    anchors: list[float] = []
    for x in sorted(x1_values):
        if any(abs(x - anchor) <= epsilon for anchor in anchors):
            continue
        anchors.append(x)
    anchors.sort()
    return anchors


def _list_level_for_x1(x1: float, anchors: list[float], epsilon: float) -> int:
    if not anchors:
        return 0
    for level, anchor in enumerate(anchors):
        if abs(x1 - anchor) <= epsilon:
            return level
    return min(range(len(anchors)), key=lambda i: abs(x1 - anchors[i]))


def _assign_nested_list_levels(page_blobs: list[Blob]) -> None:
    run: list[TextBlob] = []

    def flush_run() -> None:
        if not run:
            return
        x1s = [b.bbox.x1 for b in run if b.bbox is not None]
        if not x1s:
            for b in run:
                b.list_level = 0
            run.clear()
            return
        anchors = _build_indent_anchors(x1s, LIST_INDENT_EPSILON)
        for b in run:
            if b.bbox is None:
                b.list_level = 0
            else:
                b.list_level = _list_level_for_x1(b.bbox.x1, anchors, LIST_INDENT_EPSILON)
        run.clear()

    for blob in page_blobs:
        if blob.type == BlobType.LIST_ITEM and isinstance(blob, TextBlob):
            run.append(blob)
        else:
            flush_run()
    flush_run()


def _post_process_page_blobs(page_blobs: list[Blob]) -> list[Blob]:
    if SORT_BLOBS_BY_READING_POSITION:
        page_blobs = _sort_blobs_reading_order(page_blobs)

    current_section: str | None = None
    for blob in page_blobs:
        if blob.type in _SECTION_HEADER_TYPES:
            if CLEAN_SECTION_HEADER_NUMBERS and blob.value:
                blob.value = _clean_section_header_value(blob.value)
            current_section = blob.value
            if ASSIGN_SECTION_TO_BLOBS:
                blob.section_title = current_section
            continue

        if ASSIGN_SECTION_TO_BLOBS and blob.type in _BLOB_TYPES_WITH_SECTION:
            blob.section_title = current_section

    if INFER_NESTED_LIST_LEVELS:
        _assign_nested_list_levels(page_blobs)

    return page_blobs


def _markdown_from_sorted_blobs(page_blobs: list[Blob]) -> str:
    lines: list[str] = []
    for blob in page_blobs:
        if isinstance(blob, TableBlob):
            table_md = (blob.value or "").strip()
            if table_md:
                lines.append(table_md)
            continue

        text = (blob.value or "").strip()
        if not text:
            continue

        if blob.type == BlobType.TITLE:
            lines.append(f"# {text}")
        elif blob.type == BlobType.SECTION_HEADER:
            lines.append(f"## {text}")
        elif blob.type == BlobType.LIST_ITEM:
            level = blob.list_level if blob.list_level is not None else 0
            indent = "  " * level
            lines.append(f"{indent}- {text}")
        elif blob.type == BlobType.PICTURE:
            lines.append(text if text.startswith("![") else f"![image]({text})")
        elif blob.type in (BlobType.PAGE_HEADER, BlobType.PAGE_FOOTER):
            continue
        else:
            lines.append(text)

    return "\n\n".join(lines)


def _process_page(
    page_data: tuple[int, str],
    parsed_doc_docling: DoclingDocument,
    pdf_bytes: bytes | None = None,
) -> Page:
    page_number_docling, md_page_text = page_data
    docling_page_elements = parsed_doc_docling.iterate_items(page_no=page_number_docling)
    md_page_text = _post_process_docling_text(md_page_text)

    page_blobs: list[Blob] = []
    absolute_page = page_number_docling - 1
    for elem, _ in docling_page_elements:
        if not isinstance(elem, DocItem):
            continue
        elem = _convert_docling_element_bbox_format(elem, parsed_doc_docling)
        blob = _convert_docling_element_to_blob(
            elem, parsed_doc_docling, page_number=absolute_page, pdf_bytes=pdf_bytes
        )
        if blob:
            page_blobs.append(blob)

    if (
        SORT_BLOBS_BY_READING_POSITION
        or CLEAN_SECTION_HEADER_NUMBERS
        or ASSIGN_SECTION_TO_BLOBS
        or INFER_NESTED_LIST_LEVELS
    ):
        page_blobs = _post_process_page_blobs(page_blobs)

    if REGENERATE_PAGE_MARKDOWN_FROM_BLOBS:
        md_page_text = _markdown_from_sorted_blobs(page_blobs)
    else:
        md_page_text = _post_process_docling_text(md_page_text)

    parsed_page = Page(page_number=page_number_docling - 1)
    parsed_page.blobs = page_blobs
    parsed_page.value_docling = md_page_text.strip()
    return parsed_page


def _validate_pdf(pdf_bytes: bytes) -> tuple[bool, str]:
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(pdf_bytes)
        num_pages = len(pdf)
        if num_pages == 0:
            pdf.close()
            return False, "PDF has no pages"
        try:
            page = pdf[0]
            width = page.get_width()
            height = page.get_height()
            page.close()
            if width <= 0 or height <= 0:
                pdf.close()
                return False, "PDF has invalid page dimensions"
        except Exception as e:
            pdf.close()
            return False, f"Cannot read page dimensions: {str(e)}"
        pdf.close()
        return True, f"PDF valid: {num_pages} pages"
    except Exception as e:
        return False, f"PDF validation failed: {str(e)}"


def _run_conversion(
    doc_id: str,
    pdf_bytes: bytes,
    langs: list[str],
) -> DoclingDocument:
    if not doc_id.endswith(".pdf"):
        doc_id += ".pdf"

    is_valid, validation_msg = _validate_pdf(pdf_bytes)
    if not is_valid:
        raise ValueError(f"PDF validation failed: {validation_msg}")

    _cleanup_gpu_memory()
    configured_device = PIPELINE.device or "auto"
    converter = _get_docling_converter(
        lang=tuple(langs),
        force_full_page_ocr=PIPELINE.force_full_page_ocr,
        device=configured_device,
    )
    source = DocumentStream(name=doc_id, stream=BytesIO(pdf_bytes))

    try:
        try:
            import torch
            if torch.cuda.is_available():
                with torch.inference_mode():
                    result: ConversionResult = converter.convert(source)
            else:
                result = converter.convert(source)
        except ImportError:
            result = converter.convert(source)

        if result.status == ConversionStatus.FAILURE:
            error_msg = "PDF conversion failed"
            if result.errors:
                error_msg += ". Details: " + "; ".join(str(e) for e in result.errors)
            raise ConversionError(error_msg)
        if result.status == ConversionStatus.PARTIAL_SUCCESS:
            logger.warning("Partial conversion success; some pages may be incomplete.")

        parsed_doc_docling = result.document
    finally:
        _cleanup_gpu_memory()

    if ENABLE_CELL_OCR_FALLBACK:
        t_cell = time.time()
        n_filled = fill_empty_table_cells_from_pdf(pdf_bytes, parsed_doc_docling)
        print(f"  Cell OCR fallback filled {n_filled} empty cell(s) in {time.time() - t_cell:.1f}s")

    return parsed_doc_docling


def pages_from_docling_document(
    parsed_doc_docling: DoclingDocument,
    page_offset: int,
    pdf_bytes: bytes | None = None,
) -> list[Page]:
    md_doc = parsed_doc_docling.export_to_markdown(page_break_placeholder="<!-- page break -->")
    md_pages = [p.strip() for p in md_doc.split("<!-- page break -->")]
    pages_to_process = list(zip(parsed_doc_docling.pages.keys(), md_pages))

    processed_pages: list[Page] = []
    for page_data in pages_to_process:
        page = _process_page(page_data, parsed_doc_docling, pdf_bytes=pdf_bytes)
        page.page_number += page_offset
        processed_pages.append(page)

    return sorted(processed_pages, key=lambda p: p.page_number)


def markdown_from_processed_pages(pages: list[Page]) -> str:
    numbered_pages: list[str] = []
    for page in sorted(pages, key=lambda p: p.page_number):
        numbered_pages.append(
            f"<!-- page {page.page_number + 1} -->\n{(page.value_docling or '').strip()}"
        )
    return "\n<!-- page break -->\n".join(numbered_pages)


# =============================================================================
# Orchestration
# =============================================================================


def build_worker_style_json(
    job_id: str,
    doc_id: str,
    pages: list[Page],
    processing_time_seconds: float,
) -> dict:
    return {
        "job_id": job_id,
        "doc_id": doc_id,
        "total_pages": len(pages),
        "processing_time_seconds": round(processing_time_seconds, 3),
        "pages": [page.model_dump(by_alias=True, mode="json") for page in pages],
        "created_at": format_datetime(),
        "status": "completed",
    }


@dataclass
class ConversionResult:
    json_path: Path | None
    md_path: Path | None
    images_dir: Path | None


def process_one_pdf(
    pdf_path: Path,
    output_dir: Path,
    *,
    want_json: bool,
    want_md: bool,
) -> ConversionResult:
    pdf_bytes = pdf_path.read_bytes()
    doc_id = pdf_path.name
    job_id = str(uuid.uuid4())
    langs = PIPELINE.ocr_lang

    page_count = get_pdf_page_count(pdf_bytes)
    use_chunks = PIPELINE.enable_chunking and page_count > PIPELINE.chunk_threshold_pages

    print(f"Processing: {pdf_path} ({len(pdf_bytes):,} bytes, {page_count} pages)")

    t0 = time.time()
    pages_out: list[Page] = []
    _begin_image_export(pdf_path.stem, output_dir)

    try:
        if use_chunks:
            print(
                f"  Chunking: {page_count} pages → chunks of {PIPELINE.chunk_size_pages} "
                f"(threshold {PIPELINE.chunk_threshold_pages})"
            )
            chunks = split_pdf_into_chunks(pdf_bytes, PIPELINE.chunk_size_pages)
            for chunk_idx, (page_start, _page_end, chunk_bytes) in enumerate(chunks):
                chunk_doc_id = f"{pdf_path.stem}_chunk_{chunk_idx}.pdf"
                print(f"  Chunk {chunk_idx + 1}/{len(chunks)} (page offset {page_start})...")
                parsed = _run_conversion(chunk_doc_id, chunk_bytes, langs=list(langs))
                pages_out.extend(pages_from_docling_document(parsed, page_offset=page_start, pdf_bytes=chunk_bytes))
            pages_out.sort(key=lambda p: p.page_number)
            full_md = markdown_from_processed_pages(pages_out) if want_md else ""
        else:
            parsed = _run_conversion(doc_id, pdf_bytes, langs=list(langs))
            pages_out = pages_from_docling_document(parsed, page_offset=0, pdf_bytes=pdf_bytes)
            full_md = markdown_from_processed_pages(pages_out) if want_md else ""
    finally:
        _end_image_export()

    elapsed = time.time() - t0
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = pdf_path.stem
    json_path: Path | None = None
    md_path: Path | None = None
    images_dir = output_dir / IMAGE_OUTPUT_SUBDIR / stem if EXPORT_PAGE_IMAGES else None

    if want_json:
        payload = build_worker_style_json(job_id, doc_id, pages_out, elapsed)
        json_path = output_dir / f"{stem}.json"
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  JSON → {json_path} ({len(pages_out)} pages, {elapsed:.1f}s)")

    if want_md:
        md_path = output_dir / f"{stem}.md"
        md_path.write_text(full_md, encoding="utf-8")
        print(f"  Markdown → {md_path} ({elapsed:.1f}s)")

    return ConversionResult(json_path=json_path, md_path=md_path, images_dir=images_dir)


def convert_pdf(
    pdf_path: Path | str,
    output_dir: Path | str | None = None,
    *,
    want_json: bool = True,
    want_md: bool = True,
) -> ConversionResult:
    pdf_path = Path(pdf_path).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    out = Path(output_dir or OUTPUT_DIR).expanduser().resolve()
    apply_runtime_env()
    if not Path(PIPELINE.data_dir).is_dir():
        raise FileNotFoundError(f"DOCLING_DATA_DIR missing: {PIPELINE.data_dir}")

    initialize_docling_models()
    return process_one_pdf(pdf_path, out, want_json=want_json, want_md=want_md)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert PDF(s) to JSON/Markdown.")
    parser.add_argument("--pdf", type=Path, help="Single PDF to convert.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--format", choices=("json", "markdown", "both"), default=OUTPUT_FORMAT)
    args = parser.parse_args()

    want_json = args.format in ("json", "both")
    want_md = args.format in ("markdown", "both")
    out = args.output_dir.expanduser().resolve()

    if args.pdf is not None:
        try:
            result = convert_pdf(args.pdf, out, want_json=want_json, want_md=want_md)
            print(f"Done: json={result.json_path} md={result.md_path}")
            return 0
        except Exception as exc:
            print(f"ERROR {args.pdf}: {exc}", file=sys.stderr)
            return 1

    apply_runtime_env()

    if not Path(PIPELINE.data_dir).is_dir():
        print(
            f"ERROR: DOCLING_DATA_DIR does not exist: {PIPELINE.data_dir}\n"
            "Download models first (see script docstring).",
            file=sys.stderr,
        )
        return 1

    want_json = OUTPUT_FORMAT in ("json", "both")
    want_md = OUTPUT_FORMAT in ("markdown", "both")

    print("Pipeline:")
    print(f"  DEVICE={PIPELINE.device}")
    print(f"  OCR_LANG={PIPELINE.ocr_lang}")
    print(f"  DOCLING_DATA_DIR={PIPELINE.data_dir}")
    print(f"  OUTPUT_DIR={OUTPUT_DIR}")

    print("Initializing Docling + cell OCR reader (first run may be slow)...")
    initialize_docling_models()

    pdfs = discover_pdf_paths(Path(INPUT_PATH))

    errors = 0
    for pdf in pdfs:
        try:
            process_one_pdf(pdf, out, want_json=want_json, want_md=want_md)
        except Exception as exc:
            errors += 1
            print(f"ERROR {pdf}: {exc}", file=sys.stderr)

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())