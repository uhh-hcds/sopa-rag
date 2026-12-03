"""Format-only recovery fixtures; no model or clinical judgments."""

from dataclasses import fields
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.chatbot_eval.ground_truth import GroundTruthCase
from src.chatbot_eval.paper_recover import recover, recover_extra_quote


class PaperRecoverTests(unittest.TestCase):
    def raw(self):
        return '```json\n' + json.dumps({'answer': 'Original answer.', 'abstained': False,
            'citations': [{'document_name': 'sample.pdf', 'page': 2,
                           'annotation_id': None, 'quote': 'Original source.'}]})[:-3] + '"}]}\n```'

    def test_one_extra_quote_is_deleted_without_changing_content(self):
        parsed, audit = recover_extra_quote(self.raw())
        self.assertEqual(parsed['answer'], 'Original answer.')
        self.assertEqual(parsed['citations'][0]['quote'], 'Original source.')
        old, new, pos = audit['unfenced_original'], audit['repaired_json'], audit['offset_in_unfenced_json']
        self.assertEqual(old[:pos] + old[pos + 1:], new)
        self.assertEqual(len(old) - len(new), 1)

    def test_other_json_failures_are_not_guessed(self):
        for raw in ['{"answer":"truncated', '{"answer":"a" "abstained":false}',
                    '{"answer":"a", "abstained":false, "citations":[]}']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                recover_extra_quote(raw)

    def fixture(self, root):
        source = root / 'source'
        case = source / 'case_0001'
        case.mkdir(parents=True)
        row = {field.name: '' for field in fields(GroundTruthCase)}
        row.update(qa_id='q13', document_name='sample.pdf', page_number=3, question='Question?',
                   ground_truth_answer='Expected answer.', mode='baseline', answer='', abstained=None,
                   error="ValueError: Synthesis: Expecting ',' delimiter", elapsed_seconds=1,
                   citations=[], selection_has_invalid_ids=False, selection_warnings=[])
        (source / 'results.json').write_text(json.dumps([row]))
        (source / 'manifest.json').write_text(json.dumps({'mode': 'baseline'}))
        (case / 'calls.json').write_text(json.dumps([{'stage': 'synthesis', 'finish_reason': 'stop',
            'parse_error': "Expecting ',' delimiter", 'raw_response': self.raw()}]))
        (case / 'context.json').write_text(json.dumps([{'document_name': 'sample.pdf', 'page': 2,
            'annotation_id': None, 'text': 'Original source.'}]))
        return source

    def test_recovery_preserves_original_and_rescores_only_citations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.fixture(root)
            before = (source / 'results.json').read_bytes()
            with patch('src.chatbot_eval.paper_recover.write_outputs') as writer:
                rows = recover(source, root / 'recovered', 'q13')
            self.assertEqual(before, (source / 'results.json').read_bytes())
            self.assertEqual(rows[0]['answer'], 'Original answer.')
            self.assertEqual(rows[0]['error'], '')
            self.assertEqual(rows[0]['expected_source_match'], 0.7)
            self.assertEqual(rows[0]['citation_source_validity'], 1)
            self.assertEqual(rows[0]['citation_quote_validity'], 1)
            self.assertNotIn('llm_judge_score', rows[0])
            writer.assert_called_once()
            self.assertTrue((root / 'recovered/recovery_audit.json').is_file())

    def test_truncated_synthesis_and_existing_outputs_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'separate sibling'):
                recover(source, source / 'nested', 'q13')
            log = source / 'case_0001/calls.json'
            calls = json.loads(log.read_text())
            calls[-1]['finish_reason'] = 'length'
            log.write_text(json.dumps(calls))
            with self.assertRaisesRegex(ValueError, 'completed final synthesis'):
                recover(source, root / 'recovered', 'q13')
            out = root / 'exists'
            out.mkdir()
            with self.assertRaisesRegex(ValueError, 'already exists'):
                recover(source, out, 'q13')

    def test_recovered_run_writes_reports_without_a_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self.fixture(root)
            with patch('requests.Session.post') as post:
                recover(source, root / 'recovered', 'q13')
            post.assert_not_called()
            summary = json.loads((root / 'recovered/summary.json').read_text())
            self.assertEqual(summary['cases'], 1)
            self.assertEqual(summary['errors'], 0)
            self.assertEqual(summary['answered'], 1)
            self.assertTrue((root / 'recovered/report.pdf').is_file())


if __name__ == '__main__':
    unittest.main()
