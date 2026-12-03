"""Build a versioned editorial reference revision from the original SOP PDFs."""

import argparse
import csv
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import unicodedata

from .ground_truth import GroundTruthCase, load_ground_truth


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def excerpt(page_text, start, end):
    text = normalize(page_text)
    left = text.index(start)
    right = text.index(end, left) + len(end)
    return text[left:right]


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(workbook, specification, pdfs, output):
    import pymupdf
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    workbook, specification, pdfs, output = map(Path, (workbook, specification, pdfs, output))
    targets = ['original_sop_ground_truth_qa.csv', 'sop_ground_truth_qa_v2.csv',
               'sop_ground_truth_qa_v2.xlsx', 'reference_changes.csv', 'source_manifest.json']
    if workbook.resolve() in {(output / name).resolve() for name in targets}:
        raise ValueError('Output must not overwrite the original dataset')
    before = sha256(workbook)
    spec = json.loads(specification.read_text(encoding='utf-8'))
    original = load_ground_truth(workbook)
    mapping = {case.qa_id: case for case in original}
    if len(mapping) != len(original):
        raise ValueError('Original dataset has duplicate QA IDs')
    ids = [item['qa_id'] for item in spec['references']]
    if ids != [f'PDF_GT_QA_{i:04d}' for i in range(1, 41)]:
        raise ValueError('Revision must contain exactly the original 40 ordered SOP IDs')
    old, revised, changes, provenance = [], [], [], []
    for item in spec['references']:
        case = mapping[item['qa_id']]
        if case.document_type != 'SOP':
            raise ValueError(f'{case.qa_id}: not a SOP case')
        pdf = pdfs / case.document_name
        if pdf.parent.resolve() != pdfs.resolve():
            raise ValueError('PDF must be a direct child of the PDF directory')
        with pymupdf.open(pdf) as document:
            page_text = document[case.page_number - 1].get_text()
        try:
            evidence = excerpt(page_text, item['start'], item['end'])
        except ValueError as exc:
            raise ValueError(f'{case.qa_id}: evidence anchors not found on physical PDF page {case.page_number}') from exc
        old.append(case.to_dict())
        revised.append({**case.to_dict(), 'ground_truth_answer': item['answer'],
                        'source_text': evidence,
                        'notes': f"PDF-only editorial reference revision {spec['version']}; "
                                 'question, ID and page unchanged; independent clinical review pending.'})
        changes.append({'qa_id': case.qa_id, 'old_answer': case.ground_truth_answer,
                        'revised_answer': item['answer'], 'reason': item['reason'],
                        'review_status': 'pending_independent_review'})
        provenance.append({'qa_id': case.qa_id, 'document_name': case.document_name,
                           'physical_page': case.page_number, 'pdf_sha256': sha256(pdf),
                           'page_text_sha256': hashlib.sha256(normalize(page_text).encode()).hexdigest(),
                           'start_anchor': item['start'], 'end_anchor': item['end'],
                           'source_text': evidence})
    assert sha256(workbook) == before
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'original_sop_ground_truth_qa.csv', old)
    write_csv(output / 'sop_ground_truth_qa_v2.csv', revised)
    write_csv(output / 'reference_changes.csv', changes)
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = 'Ground_Truth_QA'
    headers = [field.name for field in fields(GroundTruthCase)]
    sheet.append(headers)
    for row in revised:
        sheet.append([row[key] for key in headers])
    sheet.freeze_panes = 'A2'
    sheet.auto_filter.ref = sheet.dimensions
    for cell in sheet[1]:
        cell.font = Font(color='FFFFFF', bold=True)
        cell.fill = PatternFill('solid', fgColor='24566B')
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical='top', wrap_text=True)
        sheet.row_dimensions[row[0].row].height = 140
    for letter, width in {'A': 23, 'B': 44, 'C': 13, 'D': 12, 'E': 27, 'F': 16,
                          'G': 62, 'H': 85, 'I': 100, 'J': 15, 'K': 50}.items():
        sheet.column_dimensions[letter].width = width
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = 'landscape'
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    book.save(output / 'sop_ground_truth_qa_v2.xlsx')
    manifest = {'version': spec['version'], 'review_status': spec['review_status'],
                'cases': len(revised), 'original_workbook_sha256': before,
                'specification_sha256': sha256(specification),
                'reference_csv_sha256': sha256(output / 'sop_ground_truth_qa_v2.csv'),
                'normalization': 'Unicode NFC and whitespace only; source line-break hyphens retained.',
                'method': 'Post-hoc PDF-grounded editorial revision of all 40 references. '
                          'Not blinded, not independent clinical adjudication. '
                          'No candidate answers, annotations or judge outputs are loaded by this builder.',
                'sources': provenance}
    (output / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    assert sha256(workbook) == before
    return revised


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=root / 'data/ground_truth/rag_ground_truth_qa.xlsx')
    parser.add_argument('--specification', type=Path, default=root / 'data/ground_truth/sop_reference_v2/references.json')
    parser.add_argument('--pdfs', type=Path, default=root / 'uploads')
    parser.add_argument('--output', type=Path, default=root / 'data/ground_truth/sop_reference_v2')
    args = parser.parse_args()
    rows = build(args.original, args.specification, args.pdfs, args.output)
    print(f'Built {len(rows)} PDF-grounded draft references in {args.output}; original workbook unchanged.')


if __name__ == '__main__':
    main()
