"""Prepare clean VLM inputs from PDFs and already extracted PDF images.

This is the main pipeline file. It calls:

- ``render_pdfs.py`` to render clean page images;
- ``logo_filter.py`` to separate useful extracted images from likely logos.
"""

import argparse
from pathlib import Path

from src.rule_extracter.preprocessor.logo_filter import classify_images, write_outputs
from src.rule_extracter.preprocessor.render_pdfs import discover_pdfs, render_pdf


def render_all_pages(
    pdf_input: Path,
    output_dir: Path,
    *,
    image_format: str,
    scale: float,
    max_pages: int | None,
    overwrite: bool,
) -> None:
    pdfs = discover_pdfs(pdf_input)
    if not pdfs:
        print(f"No PDFs found in {pdf_input}")
        return

    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    total_rendered = 0
    for pdf_path in pdfs:
        print(f"Rendering pages: {pdf_path}")
        rendered = render_pdf(
            pdf_path,
            pages_dir,
            image_format=image_format,
            scale=scale,
            max_pages=max_pages,
            overwrite=overwrite,
        )
        total_rendered += rendered
        print(f"  rendered/updated pages: {rendered}")

    print(f"PDFs processed: {len(pdfs)}")
    print(f"Page images rendered/updated: {total_rendered}")
    print(f"Page image output: {pages_dir}")


def filter_extracted_images(parsed_output: Path, output_dir: Path, *, move: bool) -> None:
    if not parsed_output.exists():
        raise FileNotFoundError(parsed_output)

    logo_dir = output_dir / "extracted_images"
    records = classify_images(parsed_output)
    write_outputs(records, parsed_output, logo_dir, move=move)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare clean page images and filtered extracted images for VLM use.")
    parser.add_argument("--pdf-input", required=True, type=Path, help="PDF file or folder containing PDFs.")
    parser.add_argument("--parsed-output", type=Path, help="Optional parser output folder containing images/ and JSON files.")
    parser.add_argument("--output", default=Path("outputs/vlm_ready"), type=Path, help="Output folder.")
    parser.add_argument("--format", choices=["png", "jpeg"], default="png", help="Rendered page image format.")
    parser.add_argument("--scale", type=float, default=2.0, help="Page render scale.")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional page limit for quick tests.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing rendered page images.")
    parser.add_argument("--move-filtered-images", action="store_true", help="Move extracted images instead of copying them.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    render_all_pages(
        args.pdf_input,
        args.output,
        image_format=args.format,
        scale=args.scale,
        max_pages=args.max_pages,
        overwrite=args.overwrite,
    )

    if args.parsed_output:
        filter_extracted_images(
            args.parsed_output,
            args.output,
            move=args.move_filtered_images,
        )

    print(f"VLM-ready output: {args.output}")


if __name__ == "__main__":
    main()
