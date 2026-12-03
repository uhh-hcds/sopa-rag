import json
import os
import sys
import subprocess
import unicodedata
from pathlib import Path

# ==========================================
# Automated PDF Highlighter Script
# This script runs Pablo's CLI for all documents automatically
# ==========================================

# Define directories
ANNOTATED_DIR = Path("annotated/annotation")
OUTPUT_DIR = Path("outputs/annotations_highlights")

def find_pdf_for_document(doc_key: str):
    """
    Searches for the matching PDF file in common directories.
    """
    search_dirs = [Path("data"), Path("uploads"), Path(".")]
    
    for directory in search_dirs:
        if not directory.exists():
            continue
            
        for pdf_file in directory.glob("*.pdf"):
            # Normalize to NFC so filenames match regardless of platform Unicode form
            if unicodedata.normalize("NFC", doc_key) in unicodedata.normalize("NFC", pdf_file.name):
                return pdf_file
    return None

def highlights_exist(doc_key: str) -> bool:
    """Return True when the document already has usable highlight outputs."""
    summary_path = OUTPUT_DIR / doc_key / "highlighted_recommendations.json"
    if not summary_path.is_file():
        return False

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    highlighted = summary.get("highlighted_recommendations", [])
    if not highlighted:
        return False

    for rec in highlighted:
        for image_path in rec.get("page_images", []):
            if Path(image_path).is_file():
                return True
    return False

def generate_all_highlights():
    print("🚀 Starting Automated Highlight Generation...")
    print("=" * 50)
    
    if not ANNOTATED_DIR.exists():
        print(f"❌ Error: Could not find annotations directory at {ANNOTATED_DIR}")
        return

    # Loop through all JSON files created by the AI team
    for ann_file in ANNOTATED_DIR.glob("*.json"):
        doc_key = ann_file.stem  # Example: '01_04'

        if highlights_exist(doc_key):
            print(f"⏭️  Skipping {doc_key}: highlights already exist.\n")
            continue

        print(f"🔍 Searching for PDF for document: {doc_key}...")
        matched_pdf = find_pdf_for_document(doc_key)
        
        if matched_pdf:
            print(f"✅ Found PDF: {matched_pdf.name}")
            print(f"🎨 Drawing bounding boxes for {doc_key}...")
            
            # Construct the command to run Pablo's highlighter
            # FIX: Using sys.executable forces subprocess to use the venv Python!
            cmd = [
                sys.executable, "-m", "app.cli", "highlight-document",
                "--annotated-dir", "annotated",
                "--document-key", doc_key,
                "--pdf", str(matched_pdf),
                "--output-dir", str(OUTPUT_DIR)
            ]
            
            # Execute the command
            try:
                subprocess.run(cmd, check=True)
                print(f"✨ Successfully generated images for {doc_key}\n")
            except subprocess.CalledProcessError as e:
                print(f"❌ Error generating images for {doc_key}: {e}\n")
        else:
            print(f"⚠️ Warning: Could not find the PDF file for '{doc_key}'.")
            print("   Please make sure the PDF is inside the 'data/' or 'uploads/' folder.\n")

    print("=" * 50)
    print("🎉 All done! Now refresh your dashboard in the browser.")

if __name__ == "__main__":
    generate_all_highlights()