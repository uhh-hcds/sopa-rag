"""Offline fixtures for the shared judge adapter; not model-quality results."""

import argparse
import csv
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import requests

from src.chatbot_eval.paper_judge import load_shared_judge, run


class PaperJudgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / 'source'
        self.folder.mkdir()
        self.rows = [
            {'qa_id': 'q1', 'question': 'Welche Therapie?', 'answer': 'Therapie A.',
             'ground_truth_answer': 'Therapie A.', 'error': '', 'abstained': False,
             'citation_source_validity': 0.5},
            {'qa_id': 'q2', 'question': 'Wann pausieren?', 'answer': 'Keine Information.',
             'ground_truth_answer': 'Am Vortag.', 'error': '', 'abstained': True},
            {'qa_id': 'q3', 'question': 'Welche Dosis?', 'answer': '',
             'ground_truth_answer': 'Die angegebene Dosis.', 'error': 'Invalid generation JSON',
             'abstained': None},
        ]
        self.write_source()
        (self.folder / 'manifest.json').write_text(json.dumps({
            'mode': 'baseline', 'corpus_documents': ['sample.pdf'],
            'generation_protocol': 'fixture',
        }), encoding='utf-8')
        self.shared = load_shared_judge()

    def write_source(self):
        (self.folder / 'results.json').write_text(json.dumps(self.rows), encoding='utf-8')

    def args(self, **changes):
        values = dict(run=self.folder, output=None, limit=None, prepare_only=False,
                      judge_url='http://fixture.invalid/v1/chat/completions',
                      judge_model='Qwen/Qwen3.6-27B', judge_max_tokens=2048, judge_timeout=1)
        return argparse.Namespace(**(values | changes))

    def evaluate(self, options):
        with redirect_stdout(io.StringIO()), patch(
            'src.chatbot_eval.paper_judge.load_shared_judge', return_value=self.shared
        ):
            return run(options)

    @staticmethod
    def response(score):
        response = Mock(ok=True, status_code=200)
        response.json.return_value = {'model': 'fixture', 'choices': [
            {'finish_reason': 'stop', 'message': {'content': json.dumps(
                {'score': score, 'status': 'graded', 'reason': 'Fixture comparison.'})}}
        ]}
        return response

    def test_prepare_preserves_source_and_creates_no_model_results(self):
        before = hashlib.sha256((self.folder / 'results.json').read_bytes()).hexdigest()
        with patch('requests.Session.post') as post:
            self.assertEqual(self.evaluate(self.args(prepare_only=True)), 0)
        post.assert_not_called()
        output = self.folder / 'llm_judge'
        self.assertTrue((output / 'answers.csv').exists())
        self.assertTrue((output / 'case_mapping.json').exists())
        self.assertFalse((output / 'judgments_binary.csv').exists())
        self.assertEqual(before, hashlib.sha256((self.folder / 'results.json').read_bytes()).hexdigest())

    def test_shared_prompt_and_transport_are_used_without_changes(self):
        with patch('requests.Session.post', side_effect=[self.response(1), self.response(0)]) as post:
            self.assertEqual(self.evaluate(self.args()), 1)  # Third source case is a generation error.
        self.assertEqual(post.call_count, 2)
        payload = post.call_args_list[0].kwargs['json']
        expected = self.shared.JUDGE_PROMPT + '\nINPUT JSON:\n' + json.dumps({
            'question': self.rows[0]['question'], 'candidate_answer': self.rows[0]['answer'],
            'reference_answer': self.rows[0]['ground_truth_answer'],
        }, ensure_ascii=False)
        self.assertEqual(payload['messages'], [{'role': 'user', 'content': expected}])
        self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})
        self.assertEqual(payload['temperature'], 0)
        output = self.folder / 'llm_judge'
        result = json.loads((output / 'paper_judged_results.json').read_text(encoding='utf-8'))
        self.assertEqual([r['qa_id'] for r in result], ['q1', 'q2', 'q3'])
        self.assertEqual([r['llm_judge_score'] for r in result], [1, 0, None])
        self.assertEqual(result[0]['citation_source_validity'], 0.5)
        self.assertEqual(result[2]['llm_judge_status'], 'generation_error')
        summary = json.loads((output / 'judgments_binary.summary.json').read_text())
        self.assertEqual(summary['accuracy_on_gradable_answers'], 0.5)
        self.assertIsNone(summary['accuracy_all_questions'])

    def test_adapter_and_direct_shared_judge_have_identical_requests_and_counts(self):
        with patch('requests.Session.post', side_effect=[self.response(1), self.response(0)]) as post:
            self.evaluate(self.args())
        adapter_requests = [(call.args, call.kwargs) for call in post.call_args_list]
        adapter_folder = self.folder / 'llm_judge'
        direct_folder = Path(self.temp.name) / 'direct'
        direct_folder.mkdir()
        answers = direct_folder / 'answers.csv'
        answers.write_bytes((adapter_folder / 'answers.csv').read_bytes())
        direct_args = argparse.Namespace(answers=answers, judgments=direct_folder / 'judgments_binary.csv',
            judge_url='http://fixture.invalid/v1/chat/completions',
            judge_model='Qwen/Qwen3.6-27B', judge_max_tokens=2048, judge_timeout=1)
        with redirect_stdout(io.StringIO()), patch(
            'requests.Session.post', side_effect=[self.response(1), self.response(0)]
        ) as post:
            self.assertEqual(self.shared.judge(direct_args), 1)
        self.assertEqual(adapter_requests, [(call.args, call.kwargs) for call in post.call_args_list])
        summaries = [json.loads((folder / 'judgments_binary.summary.json').read_text())
                     for folder in (adapter_folder, direct_folder)]
        for summary in summaries:
            summary.pop('answers_file')
            summary.pop('judgments_file')
        self.assertEqual(*summaries)
        self.assertEqual(summaries[0]['total'], 3)
        self.assertEqual(summaries[0]['graded'], 2)
        self.assertEqual(summaries[0]['correct'], 1)
        self.assertEqual(summaries[0]['incorrect'], 1)
        self.assertEqual(summaries[0]['generation_error'], 1)
        self.assertEqual(summaries[0]['accuracy_on_gradable_answers'], 0.5)
        self.assertEqual((adapter_folder / 'judgments_binary.csv').read_bytes(),
                         direct_args.judgments.read_bytes())

    def test_completed_judgments_resume_without_new_requests(self):
        with patch('requests.Session.post', side_effect=[self.response(1), self.response(0)]):
            self.evaluate(self.args())
        with patch('requests.Session.post') as post:
            self.evaluate(self.args())
        post.assert_not_called()

    def test_request_failure_is_not_converted_to_score_zero(self):
        with patch('requests.Session.post', side_effect=requests.ConnectionError('Fixture offline')) as post, \
             patch('time.sleep'):
            self.assertEqual(self.evaluate(self.args(limit=1)), 1)
        self.assertEqual(post.call_count, 3)
        output = self.folder / 'llm_judge'
        result = json.loads((output / 'paper_judged_results.json').read_text(encoding='utf-8'))
        self.assertEqual(result[0]['llm_judge_status'], 'judge_error')
        self.assertIsNone(result[0]['llm_judge_score'])

    def test_changed_reference_or_settings_cannot_reuse_previous_output(self):
        self.evaluate(self.args(prepare_only=True))
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.evaluate(self.args(prepare_only=True, judge_model='different'))
        self.rows[0]['ground_truth_answer'] = 'Changed reference.'
        self.write_source()
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.evaluate(self.args(prepare_only=True))

    def test_existing_unrelated_output_is_not_overwritten(self):
        output = self.folder / 'llm_judge'
        output.mkdir()
        note = output / 'keep.txt'
        note.write_text('Original file.')
        with self.assertRaisesRegex(ValueError, 'not empty'):
            self.evaluate(self.args(prepare_only=True))
        self.assertEqual(note.read_text(), 'Original file.')

    def test_missing_reference_and_duplicate_ids_are_rejected(self):
        self.rows[0]['ground_truth_answer'] = ''
        self.write_source()
        with self.assertRaisesRegex(ValueError, 'ground_truth_answer'):
            self.evaluate(self.args(prepare_only=True))
        self.rows[0]['ground_truth_answer'] = 'Reference.'
        self.rows[1]['qa_id'] = self.rows[0]['qa_id']
        self.write_source()
        with self.assertRaisesRegex(ValueError, 'unique'):
            self.evaluate(self.args(prepare_only=True))

    def test_binary_parser_does_not_accept_boolean_null_or_abstention(self):
        for score, status in [(None, 'graded'), (True, 'graded'), (0.5, 'graded'), (1, 'abstained')]:
            with self.subTest(score=score, status=status), self.assertRaises(ValueError):
                self.shared.parse_judgment(json.dumps({'score': score, 'status': status, 'reason': 'Fixture'}))

    def reference_file(self, **changes):
        path = Path(self.temp.name) / 'references.csv'
        values = [{'qa_id': row['qa_id'], 'question': row['question'],
                   'document_name': '', 'page_number': '',
                   'ground_truth_answer': f'Revised answer {i}.', 'source_text': 'PDF evidence.'}
                  for i, row in enumerate(self.rows)]
        values[0].update(changes)
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
        return path

    def add_case_metadata(self):
        for row in self.rows:
            row.update(document_name='', page_number=None)
        self.write_source()

    def test_reference_revision_changes_only_reference_input_not_saved_answers_or_metrics(self):
        self.add_case_metadata()
        path = self.reference_file()
        before = (self.folder / 'results.json').read_bytes()
        out = self.folder / 'revised_judge'
        with patch('requests.Session.post', side_effect=[self.response(0), self.response(1)]) as post:
            self.assertEqual(self.evaluate(self.args(references=path, output=out)), 1)
        payload = post.call_args_list[0].kwargs['json']['messages'][0]['content']
        data = json.loads(payload.split('\nINPUT JSON:\n', 1)[1])
        self.assertEqual(data['candidate_answer'], self.rows[0]['answer'])
        self.assertEqual(data['reference_answer'], 'Revised answer 0.')
        rows = json.loads((out / 'paper_judged_results.json').read_text(encoding='utf-8'))
        self.assertEqual(rows[0]['original_ground_truth_answer'], self.rows[0]['ground_truth_answer'])
        self.assertEqual(rows[0]['citation_source_validity'], 0.5)
        self.assertEqual(rows[2]['llm_judge_status'], 'generation_error')
        self.assertEqual(before, (self.folder / 'results.json').read_bytes())
        manifest = json.loads((out / 'paper_judge_manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['signature']['reference_revision_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_reference_revision_requires_separate_output_and_unchanged_case_identity(self):
        self.add_case_metadata()
        path = self.reference_file()
        with self.assertRaisesRegex(ValueError, 'explicit new'):
            self.evaluate(self.args(references=path, prepare_only=True))
        for field, value in [('question', 'Changed?'), ('document_name', 'other.pdf'), ('page_number', 3)]:
            with self.subTest(field=field):
                path = self.reference_file(**{field: value})
                with self.assertRaisesRegex(ValueError, f'changed {field}'):
                    self.evaluate(self.args(references=path, output=self.folder / 'revised', prepare_only=True))

    def test_reference_revision_rejects_duplicate_or_missing_ids_before_limiting(self):
        self.add_case_metadata()
        for qa_id, message in [('q2', 'unique'), ('other', 'complete source')]:
            with self.subTest(qa_id=qa_id):
                path = self.reference_file(qa_id=qa_id)
                with self.assertRaisesRegex(ValueError, message):
                    self.evaluate(self.args(references=path, limit=1, output=self.folder / 'revised', prepare_only=True))

    def test_changed_revision_cannot_reuse_prepared_output(self):
        self.add_case_metadata()
        path = self.reference_file()
        args = self.args(references=path, output=self.folder / 'revised', prepare_only=True)
        self.evaluate(args)
        self.reference_file(ground_truth_answer='Another revision.')
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.evaluate(args)


if __name__ == '__main__':
    unittest.main()
