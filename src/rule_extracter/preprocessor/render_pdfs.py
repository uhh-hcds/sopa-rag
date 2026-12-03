"""Render PDF pages as clean PNG/JPEG images.

This module creates one output folder per PDF and one clean image per page. It
does not run OCR, JSON export, or annotation.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def safe_folder_name(pdf_path: Path) -> str:
    name = pdf_path.stem.strip()
    name = re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE)
    return name.strip("_") or "document"


def discover_pdfs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"Input file is not a PDF: {input_path}")
        return [input_path]
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    return sorted(input_path.glob("*.pdf"))


def render_pdf(
    pdf_path: Path,
    output_root: Path,
    *,
    image_format: str = "png",
    scale: float = 2.0,
    max_pages: int | None = None,
    overwrite: bool = False,
) -> int:
    import pypdfium2 as pdfium

    doc_output_dir = output_root / safe_folder_name(pdf_path)
    doc_output_dir.mkdir(parents=True, exist_ok=True)

    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        page_count = len(pdf)
        if max_pages is not None:
            page_count = min(page_count, max_pages)

        rendered = 0
        suffix = "jpg" if image_format == "jpeg" else image_format
        for page_index in range(page_count):
            output_path = doc_output_dir / f"page_{page_index + 1:03d}.{suffix}"
            if output_path.exists() and not overwrite:
                continue

            page = pdf[page_index]
            bitmap = page.render(scale=scale)
            image = bitmap.to_pil().convert("RGB")
            if image_format == "jpeg":
                image.save(output_path, format="JPEG", quality=95)
            else:
                image.save(output_path, format="PNG")
            page.close()
            rendered += 1

        return rendered
    finally:
        pdf.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render PDF pages into clean image folders.")
    parser.add_argument("--input", required=True, type=Path, help="PDF file or folder containing PDFs.")
    parser.add_argument("--output", default=Path("outputs/pdf_pages"), type=Path, help="Output folder.")
    parser.add_argument("--format", choices=["png", "jpeg"], default="png", help="Output image format.")
    parser.add_argument("--scale", type=float, default=2.0, help="Render scale. Use 2.0 for readable page images.")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional limit for quick tests.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing page images.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pdfs = discover_pdfs(args.input)
    if not pdfs:
        print(f"No PDFs found in {args.input}")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    total_rendered = 0
    for pdf_path in pdfs:
        print(f"Rendering {pdf_path}")
        rendered = render_pdf(
            pdf_path,
            args.output,
            image_format=args.format,
            scale=args.scale,
            max_pages=args.max_pages,
            overwrite=args.overwrite,
        )
        total_rendered += rendered
        print(f"  rendered/updated pages: {rendered}")

    print(f"PDFs processed: {len(pdfs)}")
    print(f"Images rendered/updated: {total_rendered}")
    print(f"Output folder: {args.output}")


if __name__ == "__main__":
    main()
