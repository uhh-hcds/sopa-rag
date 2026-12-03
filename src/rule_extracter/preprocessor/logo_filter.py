"""Flag likely logos/icons from images extracted during PDF parsing.

Input is a parsed Docling-style output folder, for example:

    output_tables_images/
    ├── document.json
    └── images/document/page_image.png

The filter is conservative and non-destructive by default: it copies likely
logos to ``flagged_logos`` and everything else to ``kept_images``, then writes a
JSON report. Use ``--move`` only after reviewing the results.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class ImageRecord:
    path: str
    document: str
    page_number: int | None
    width: int
    height: int
    aspect_ratio: float
    area_px: int
    bbox: dict[str, float] | None
    source_type: str | None
    hash: str
    hash_count: int
    is_logo: bool
    confidence: float
    reason: str


def safe_name(path: Path, root: Path) -> Path:
    rel = path.relative_to(root)
    parts = [re.sub(r"[^\w.\-]+", "_", part).strip("_") or "item" for part in rel.parts]
    return Path(*parts)


def discover_images(input_dir: Path) -> list[Path]:
    images_dir = input_dir / "images"
    root = images_dir if images_dir.exists() else input_dir
    return sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    )


def load_image_metadata(input_dir: Path) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for json_path in sorted(input_dir.glob("*.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        doc_id = str(payload.get("doc_id") or json_path.stem)
        for page in payload.get("pages", []):
            page_number = page.get("pageNumber", page.get("page_number"))
            for blob in page.get("blobs", []):
                image_path = blob.get("imagePath") or blob.get("image_path")
                if not image_path:
                    continue
                metadata[image_path.replace("\\", "/")] = {
                    "document": doc_id,
                    "page_number": page_number,
                    "bbox": blob.get("bbox"),
                    "source_type": blob.get("type"),
                }
    return metadata


def average_hash(image: Image.Image, size: int = 8) -> str:
    gray = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    avg = sum(pixels) / len(pixels)
    bits = "".join("1" if pixel >= avg else "0" for pixel in pixels)
    return f"{int(bits, 2):0{size * size // 4}x}"


def is_low_information_image(image: Image.Image) -> bool:
    stat = ImageStat.Stat(image.convert("L"))
    return bool(stat.stddev and stat.stddev[0] < 8)


def page_from_filename(path: Path) -> int | None:
    match = re.search(r"p(\d{3,})_", path.name)
    return int(match.group(1)) if match else None


def metadata_for_image(path: Path, input_dir: Path, metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rel = path.relative_to(input_dir).as_posix()
    if rel in metadata:
        return metadata[rel]
    if rel.startswith("images/") and rel in metadata:
        return metadata[rel]
    image_rel = f"images/{path.relative_to(input_dir / 'images').as_posix()}" if (input_dir / "images") in path.parents else rel
    return metadata.get(
        image_rel,
        {
            "document": path.parent.name,
            "page_number": page_from_filename(path),
            "bbox": None,
            "source_type": None,
        },
    )


def logo_score(
    *,
    width: int,
    height: int,
    bbox: dict[str, float] | None,
    hash_count: int,
    low_information: bool,
) -> tuple[bool, float, str]:
    area_px = width * height
    aspect_ratio = width / max(height, 1)
    reasons: list[str] = []
    score = 0.0

    if hash_count >= 2:
        score += 0.35
        reasons.append("repeated_visual_hash")
    if area_px < 90_000:
        score += 0.18
        reasons.append("small_image")
    if aspect_ratio >= 2.2 or aspect_ratio <= 0.45:
        score += 0.12
        reasons.append("logo_like_aspect_ratio")
    if low_information:
        score += 0.10
        reasons.append("low_visual_information")

    if bbox:
        y1 = float(bbox.get("y1", 0.0))
        y2 = float(bbox.get("y2", 1.0))
        x1 = float(bbox.get("x1", 0.0))
        x2 = float(bbox.get("x2", 1.0))
        bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        in_header_or_footer = y2 < 0.13 or y1 > 0.87
        in_side_margin = x2 < 0.12 or x1 > 0.88
        if in_header_or_footer:
            score += 0.30
            reasons.append("header_or_footer_position")
        if in_side_margin:
            score += 0.15
            reasons.append("side_margin_position")
        if bbox_area < 0.025:
            score += 0.12
            reasons.append("small_page_region")

    is_logo = score >= 0.48
    return is_logo, round(min(score, 0.99), 3), ",".join(reasons) if reasons else "no_logo_signal"


def classify_images(input_dir: Path) -> list[ImageRecord]:
    image_paths = discover_images(input_dir)
    metadata = load_image_metadata(input_dir)

    hashes: dict[Path, str] = {}
    dimensions: dict[Path, tuple[int, int, bool]] = {}
    for path in image_paths:
        with Image.open(path) as image:
            image = image.convert("RGB")
            hashes[path] = average_hash(image)
            dimensions[path] = (image.width, image.height, is_low_information_image(image))

    hash_counts = Counter(hashes.values())
    records: list[ImageRecord] = []
    for path in image_paths:
        width, height, low_info = dimensions[path]
        meta = metadata_for_image(path, input_dir, metadata)
        is_logo, confidence, reason = logo_score(
            width=width,
            height=height,
            bbox=meta.get("bbox"),
            hash_count=hash_counts[hashes[path]],
            low_information=low_info,
        )
        records.append(
            ImageRecord(
                path=path.as_posix(),
                document=str(meta.get("document") or path.parent.name),
                page_number=meta.get("page_number") if meta.get("page_number") is not None else page_from_filename(path),
                width=width,
                height=height,
                aspect_ratio=round(width / max(height, 1), 3),
                area_px=width * height,
                bbox=meta.get("bbox"),
                source_type=meta.get("source_type"),
                hash=hashes[path],
                hash_count=hash_counts[hashes[path]],
                is_logo=is_logo,
                confidence=confidence,
                reason=reason,
            )
        )
    return records


def write_outputs(records: list[ImageRecord], input_dir: Path, output_dir: Path, *, move: bool = False) -> None:
    flagged_dir = output_dir / "flagged_logos"
    kept_dir = output_dir / "kept_images"
    flagged_dir.mkdir(parents=True, exist_ok=True)
    kept_dir.mkdir(parents=True, exist_ok=True)

    operation = shutil.move if move else shutil.copy2
    for record in records:
        src = Path(record.path)
        target_root = flagged_dir if record.is_logo else kept_dir
        target = target_root / safe_name(src, input_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        operation(src, target)

    report = {
        "input_dir": input_dir.as_posix(),
        "total_images": len(records),
        "flagged_logos": sum(1 for record in records if record.is_logo),
        "kept_images": sum(1 for record in records if not record.is_logo),
        "mode": "move" if move else "copy",
        "records": [asdict(record) for record in records],
    }
    (output_dir / "logo_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    by_reason: dict[str, int] = defaultdict(int)
    for record in records:
        if record.is_logo:
            by_reason[record.reason] += 1

    print(f"Images checked: {len(records)}")
    print(f"Flagged logos/icons: {report['flagged_logos']}")
    print(f"Kept images: {report['kept_images']}")
    print(f"Output folder: {output_dir}")
    if by_reason:
        print("Flag reasons:")
        for reason, count in sorted(by_reason.items(), key=lambda item: item[1], reverse=True):
            print(f"  {count:4d}  {reason}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Flag likely logos/icons from extracted PDF images.")
    parser.add_argument("--input", required=True, type=Path, help="Parsed output folder containing images/ and JSON files.")
    parser.add_argument("--output", default=Path("outputs/logo_filter"), type=Path, help="Output folder.")
    parser.add_argument("--move", action="store_true", help="Move images instead of copying them. Review copy mode first.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    records = classify_images(args.input)
    write_outputs(records, args.input, args.output, move=args.move)


if __name__ == "__main__":
    main()
