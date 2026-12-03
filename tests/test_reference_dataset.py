"""Software checks for reference versioning, not medical validation."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.chatbot_eval.ground_truth import load_ground_truth
from src.chatbot_eval.reference_dataset import build, excerpt, normalize, sha256


class ReferenceDatasetTests(unittest.TestCase):
    def test_excerpt_is_whitespace_normalized_without_silently_rewriting_hyphens(self):
        text = 'Header\n Essential source-\n text with details.\nFooter'
        self.assertEqual(excerpt(text, 'Essential', 'details.'), 'Essential source- text with details.')
        self.assertEqual(normalize(' e\u0301\ntext '), '\u00e9 text')
        with self.assertRaises(ValueError):
            excerpt(text, 'Missing anchor', 'details.')

    def test_output_must_not_overwrite_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'original_sop_ground_truth_qa.csv'
            path.write_text('Original source', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                build(path, Path(folder) / 'spec.json', folder, folder)
            self.assertEqual(path.read_text(), 'Original source')

    def test_build_preserves_all_case_identities_and_original_input(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            document = pymupdf.open()
            document.new_page().insert_text((72, 72), 'Header Essential evidence complete. Footer')
            document.save(root / 'sample.pdf')
            document.close()
            original = root / 'original.csv'
            rows = [{'qa_id': f'PDF_GT_QA_{i:04d}', 'document_name': 'sample.pdf',
                     'document_type': 'SOP', 'page_number': 1, 'question': f'Question {i}?',
                     'ground_truth_answer': 'Old fragment.'} for i in range(1, 41)]
            with original.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            spec = root / 'spec.json'
            spec.write_text(json.dumps({'version': 'fixture', 'review_status': 'pending',
                'references': [{'qa_id': row['qa_id'], 'answer': 'Complete reference.',
                                'start': 'Essential', 'end': 'complete.', 'reason': 'Fixture.'}
                               for row in rows]}), encoding='utf-8')
            before = sha256(original)
            output = root / 'revision'
            built = build(original, spec, root, output)
            self.assertEqual(sha256(original), before)
            cases = load_ground_truth(output / 'sop_ground_truth_qa_v2.csv')
            self.assertEqual(len(cases), 40)
            self.assertEqual([c.question for c in cases], [r['question'] for r in rows])
            self.assertTrue(all(c.source_text == 'Essential evidence complete.' for c in cases))
            self.assertEqual([c.to_dict() for c in cases], built)
            self.assertEqual([c.to_dict() for c in load_ground_truth(output / 'sop_ground_truth_qa_v2.xlsx')], built)
            manifest = json.loads((output / 'source_manifest.json').read_text())
            self.assertEqual(manifest['review_status'], 'pending')
            self.assertEqual(manifest['reference_csv_sha256'], sha256(output / 'sop_ground_truth_qa_v2.csv'))


if __name__ == '__main__':
    unittest.main()
