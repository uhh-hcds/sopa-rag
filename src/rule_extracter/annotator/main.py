import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict

from src.rule_extracter.annotator.config import load_config, DEFAULT_CONFIG_PATH, setup_logging
from src.rule_extracter.annotator.pipeline import run_single_document
from src.rule_extracter.preprocessor.vlm_input import render_all_pages, filter_extracted_images


def _atomic_write_json(path_value: str | Path, payload: Any) -> None:
    """Write complete JSON or leave the previous file untouched."""
    path = Path(path_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def run_backend_annotation(
    pdf_path: str,
    docling_output_dir: str,
    input_json_path: str,
    annotated_json_path: str,
    evidence_json_path: str,
    rejected_json_path: str,
    annotation_log_path: str,
    preprocessing_dir: str = "outputs/temp_vlm_workspace",
    document_type: str = "sop"
) -> Dict[str, Any]:
    """
    Programmatic entry point designed for backend service loops.
    Executes preprocessing, extracts annotations, and strictly deletes 
    all generated photos/snapshots after the run finishes.
    """
    prep_dir = Path(preprocessing_dir)
    completed = False
    preserve_failed_workspace = True
    recovery_checkpoint_path = (
        Path(rejected_json_path).parent.parent
        / "recovery"
        / Path(annotated_json_path).name
    )
    
    try:
        # ==========================================
        # 1. PREPROCESSING PHASE
        # ==========================================
        prep_dir.mkdir(parents=True, exist_ok=True)
        print(f"--- Starting Preprocessing in temporary workspace: {prep_dir} ---")
        
        render_all_pages(
            pdf_input=Path(pdf_path),
            output_dir=prep_dir,
            image_format="png",
            scale=2.0,
            max_pages=None,
            overwrite=False
        )

        filter_extracted_images(
            parsed_output=Path(docling_output_dir),
            output_dir=prep_dir,
            move=False
        )
        print("--- Preprocessing Complete ---")

        # ==========================================
        # 2. CONFIGURATION PHASE
        # ==========================================
        base_config = load_config(str(DEFAULT_CONFIG_PATH))
        base_config.setdefault("output", {})
        base_config.setdefault("logging", {})
        base_config.setdefault("vision", {})
        base_config.setdefault("parser", {})
        preserve_failed_workspace = bool(
            base_config["output"].get("preserve_failed_workspace", True)
        )
        base_config["output"]["recovery_checkpoint_path"] = str(
            recovery_checkpoint_path
        )

        # Point vision paths to the temporary workspace for the actual LLM run
        temp_images_root = prep_dir / "extracted_images" / "kept_images"
        temp_pages_root = prep_dir / "pages"
        
        base_config["vision"]["images_root"] = str(temp_images_root)
        base_config["vision"]["page_snapshots_root"] = str(temp_pages_root)
        # The structural parser uses the native PDF text layer as a conservative
        # source-of-truth for OCR cleanup and running-header/footer removal.
        # The raw converter text is retained in audit evidence whenever a
        # correction is accepted.
        base_config["parser"]["source_pdf_path"] = str(Path(pdf_path).resolve())

        log_level = base_config.get("logging", {}).get("level", "INFO")
        setup_logging(log_path=annotation_log_path, level_str=log_level)

        # ==========================================
        # 3. EXTRACTION PHASE
        # ==========================================
        result = run_single_document(
            config=base_config, 
            input_path=input_json_path, 
            document_type=document_type
        )

        # ==========================================
        # 4. OUTPUT PHASE
        # ==========================================
        _atomic_write_json(annotated_json_path, result.annotations)

        # This is the deduplicated audit sidecar keyed by the annotation id;
        # the clinical annotation file itself remains the compact legacy shape.
        if base_config.get("output", {}).get("write_evidence_sidecar", True):
            _atomic_write_json(evidence_json_path, result.evidence)

        if base_config.get("output", {}).get("write_rejected_sidecar", True):
            _atomic_write_json(rejected_json_path, result.rejected)

        completed = True
        try:
            recovery_checkpoint_path.unlink(missing_ok=True)
        except OSError as error:
            # Final outputs are already durable; stale checkpoint cleanup must
            # not turn a successful run into a failed job.
            print(f"--- Warning: could not remove recovery checkpoint: {error} ---")
        return result.annotations

    finally:
        # ==========================================
        # 5. CLEANUP PHASE
        # ==========================================
        # Successful runs clean up normally. Failed runs retain their inputs so
        # a repair/resume does not require rendering the PDF again.
        if completed and prep_dir.exists():
            print(f"--- Wiping temporary workspace and deleting all generated photos: {prep_dir} ---")
            shutil.rmtree(prep_dir)
        elif prep_dir.exists() and preserve_failed_workspace:
            print(f"--- Run failed; preserving temporary workspace for recovery: {prep_dir} ---")
        elif prep_dir.exists():
            print(f"--- Run failed; configured to wipe temporary workspace: {prep_dir} ---")
            shutil.rmtree(prep_dir)


if __name__ == "__main__":
    print("--- Executing programmatic pipeline validation check ---")
    
    TEST_PDF = "data/input_data/guidlines/empfehlung-evaluation-erwachsener-patienten-vor-elektiven-eingriffen-dgai_dgch_dgim.pdf"
    TEST_DOCLING_DIR = "data/conversion_output"
    TEST_INPUT_JSON = "data/conversion_output/empfehlung-evaluation-erwachsener-patienten-vor-elektiven-eingriffen-dgai_dgch_dgim.json"
    
    TEST_ANNOTATED = "annotated/annotation/annotation_empfehlung-evaluation-erwachsener-patienten-vor-elektiven-eingriffen-dgai_dgch_dgim.json"
    TEST_EVIDENCE = "annotated/evidence/evidence_empfehlung-evaluation-erwachsener-patienten-vor-elektiven-eingriffen-dgai_dgch_dgim.json"
    TEST_REJECTED = "annotated/rejected/rejected_empfehlung-evaluation-erwachsener-patienten-vor-elektiven-eingriffen-dgai_dgch_dgim.json"
    TEST_LOG = "annotations_empfehlung-evaluation-erwachsener-patienten-vor-elektiven-eingriffen-dgai_dgch_dgim.log"
    
    if os.path.exists(TEST_INPUT_JSON) and os.path.exists(TEST_PDF):
        results = run_backend_annotation(
            pdf_path=TEST_PDF,
            docling_output_dir=TEST_DOCLING_DIR,
            input_json_path=TEST_INPUT_JSON,
            annotated_json_path=TEST_ANNOTATED,
            evidence_json_path=TEST_EVIDENCE,
            rejected_json_path=TEST_REJECTED,
            annotation_log_path=TEST_LOG,
            preprocessing_dir="outputs/temp_vlm_workspace",
            document_type="sop"
        )
        print(f"Success! Generated tracking objects array count: {len(results)}")
    else:
        print("Local test files missing. Verification run skipped.")
