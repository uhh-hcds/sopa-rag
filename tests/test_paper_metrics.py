"""Offline checks for reference alignment and the official Ragas integration."""

import argparse
import asyncio
from contextlib import redirect_stdout
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.chatbot_eval.paper_factual import QwenStructuredAdapter, create_backend, run
from src.chatbot_eval.paper_metric_inputs import load_cases, summarize, valid_precision, write_csv


class MetricFixtures(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.refs = self.root / 'references.csv'
        with self.refs.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['qa_id', 'question', 'ground_truth_answer',
                                                       'document_name', 'page_number'])
            writer.writeheader()
            writer.writerows([dict(qa_id=f'q{i}', question=f'Question {i}?', ground_truth_answer=f'Fact {i}.',
                                   document_name='fixture.pdf', page_number=i) for i in (1, 2)])
        self.rows = [dict(qa_id=f'q{i}', question=f'Question {i}?', answer=f'Fact {i}.',
                          ground_truth_answer=f'Fact {i}.', document_name='fixture.pdf',
                          page_number=i, error='', abstained=False) for i in (1, 2)]
        self.source = self.root / 'source.json'
        self.save()

    def save(self):
        self.source.write_text(json.dumps(self.rows), encoding='utf-8')

    def args(self, **changes):
        return argparse.Namespace(**(dict(input=self.source, references=self.refs, output=self.root / 'scored',
            judge_url='http://fixture.invalid', judge_model='fixture-Qwen', max_tokens=2048,
            timeout=1, limit=None, prepare_only=False) | changes))


class InputTests(MetricFixtures):
    def test_ids_not_row_order_and_csv_round_trip(self):
        self.rows.reverse()
        self.save()
        rows = load_cases(self.source, self.refs)
        self.assertEqual([r['qa_id'] for r in rows], ['q1', 'q2'])
        path = self.root / 'canonical.csv'
        write_csv(path, rows)
        self.assertEqual(load_cases(path, self.refs), rows)

    def test_changed_or_missing_or_duplicate_cases_are_rejected(self):
        for changed in ([self.rows[0]], [self.rows[0], self.rows[0]],
                        [self.rows[0] | {'question': 'Different?'}, self.rows[1]],
                        [self.rows[0] | {'page_number': 9}, self.rows[1]]):
            self.source.write_text(json.dumps(changed), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_cases(self.source, self.refs)

    def test_old_binary_scores_cannot_be_relabelled_with_new_references(self):
        self.rows[0].update(llm_judge_status='graded', llm_judge_score=1, ground_truth_answer='Old reference')
        self.save()
        with self.assertRaisesRegex(ValueError, 'reference differs'):
            load_cases(self.source, self.refs)

    def test_unjudged_answers_may_be_rejudged_against_revised_references(self):
        self.rows[0]['ground_truth_answer'] = 'Old reference'
        self.save()
        self.assertEqual(load_cases(self.source, self.refs)[0]['reference'], 'Fact 1.')

    def test_explicit_rejudging_discards_old_scores_but_not_answers_or_failures(self):
        self.rows[0].update(llm_judge_status='graded', llm_judge_score=1,
                            ground_truth_answer='Old reference', factual_status='scored', factual_precision=1)
        self.rows[1].update(answer='', error='Generation failure')
        self.save()
        rows = load_cases(self.source, self.refs, reuse_scores=False)
        self.assertEqual(rows[0]['answer'], self.rows[0]['answer'])
        self.assertEqual(rows[0]['reference'], 'Fact 1.')
        self.assertIsNone(rows[0]['accuracy_score'])
        self.assertEqual(rows[0]['accuracy_status'], 'pending')
        self.assertNotIn('factual_precision', rows[0])
        self.assertEqual(rows[1]['generation_error'], 'Generation failure')

    def test_shared_csv_without_ids_uses_unique_exact_questions(self):
        path = self.root / 'shared.csv'
        write_csv(path, [{'question': r['question'], 'medgemma answer': r['answer'],
                         'ground truth answer': r['ground_truth_answer'], 'status': 'graded',
                         'score': i} for i, r in enumerate(self.rows)])
        self.assertEqual([r['accuracy_score'] for r in load_cases(path, self.refs)], [0, 1])

    def test_abstention_can_be_graded_but_operational_failure_cannot(self):
        self.rows[0].update(answer='No information.', abstained=True, llm_judge_status='graded', llm_judge_score=0)
        self.rows[1].update(answer='', error='Transport failure')
        self.save()
        stats = summarize(load_cases(self.source, self.refs))
        self.assertEqual(stats['accuracy']['graded'], 1)
        self.assertEqual(stats['accuracy']['value'], 0)
        self.assertEqual(stats['generation_errors'], 1)
        self.assertEqual(stats['abstentions'], 1)

    def test_invalid_scores_are_not_coerced(self):
        self.rows[0].update(llm_judge_status='graded', llm_judge_score=True)
        self.save()
        with self.assertRaises(ValueError):
            load_cases(self.source, self.refs)
        for bad in (True, float('nan'), 2):
            with self.assertRaises(ValueError):
                valid_precision({'factual_status': 'scored', 'factual_precision': bad})


class FactualRunnerTests(MetricFixtures):
    def backend(self, config):
        adapter = SimpleNamespace(claims=None, calls=[], close=lambda: None)
        def reset():
            adapter.calls = []
            adapter.claims = None
        adapter.reset = reset
        async def score(**kwargs):
            adapter.claims = ['A.', 'B.']
            adapter.calls = [{'schema': 'NLIStatementOutput', 'parsed': {'statements': [
                {'statement': 'A.', 'verdict': 1}, {'statement': 'B.', 'verdict': 0}]}}]
            return SimpleNamespace(value=0.5)
        return SimpleNamespace(ascore=score), adapter, {'fixture': 'not-real-ragas'}

    def evaluate(self, args, backend=None):
        with redirect_stdout(io.StringIO()):
            return run(args, backend_factory=backend or self.backend)

    def test_prepare_only_never_loads_metric_or_calls_endpoint(self):
        with patch('requests.Session.post') as post:
            self.assertEqual(self.evaluate(self.args(prepare_only=True), lambda _: self.fail('Backend loaded')), 0)
        post.assert_not_called()
        self.assertFalse((self.root / 'scored/results.json').exists())
        self.assertEqual(len(json.loads((self.root / 'scored/prepared_cases.json').read_text())), 2)

    def test_resume_preserves_scores_and_rejects_changed_settings(self):
        self.assertEqual(self.evaluate(self.args()), 0)
        metric, adapter, implementation = self.backend({})
        async def fail(**kwargs):
            self.fail('Successful case was rescored')
        metric.ascore = fail
        self.assertEqual(self.evaluate(self.args(), lambda _: (metric, adapter, implementation)), 0)
        stats = json.loads((self.root / 'scored/summary.json').read_text())
        self.assertEqual(stats['factual_precision']['value'], 0.5)
        self.assertIsNone(stats['accuracy']['value'])
        with self.assertRaisesRegex(ValueError, 'settings changed'):
            self.evaluate(self.args(max_tokens=4096))

    def test_errors_are_null_and_generation_failures_are_skipped(self):
        self.rows[1].update(answer='', error='Failed generation')
        self.save()
        metric, adapter, implementation = self.backend({})
        async def fail(**kwargs):
            raise RuntimeError('Offline transport fixture')
        metric.ascore = fail
        self.assertEqual(self.evaluate(self.args(), lambda _: (metric, adapter, implementation)), 1)
        rows = json.loads((self.root / 'scored/results.json').read_text())
        self.assertEqual([r['factual_status'] for r in rows], ['error', 'generation_error'])
        self.assertEqual([r['factual_precision'] for r in rows], [None, None])

    def test_failed_factual_calls_are_retried_without_erasing_other_results(self):
        metric, adapter, implementation = self.backend({})
        async def fail(**kwargs):
            raise RuntimeError('Temporary fixture outage')
        metric.ascore = fail
        self.assertEqual(self.evaluate(self.args(), lambda _: (metric, adapter, implementation)), 1)
        self.assertEqual(self.evaluate(self.args()), 0)
        stats = json.loads((self.root / 'scored/summary.json').read_text())
        self.assertEqual(stats['factual_errors'], 0)
        self.assertEqual(stats['factual_precision']['scored'], 2)

    def test_empty_claims_receive_explicit_zero_not_missing(self):
        metric, adapter, implementation = self.backend({})
        async def empty(**kwargs):
            adapter.claims = []
            return SimpleNamespace(value=0)
        metric.ascore = empty
        self.assertEqual(self.evaluate(self.args(), lambda _: (metric, adapter, implementation)), 0)
        rows = json.loads((self.root / 'scored/results.json').read_text())
        self.assertTrue(all(r['factual_status'] == 'no_claims' for r in rows))
        self.assertEqual(summarize(rows)['factual_precision']['value'], 0)

    def test_cached_answer_tampering_is_rejected(self):
        self.evaluate(self.args())
        saved = self.root / 'scored/cases/q1.json'
        row = json.loads(saved.read_text())
        row['answer'] = 'Changed answer'
        saved.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, 'Cached case differs'):
            self.evaluate(self.args())


class RagasAdapterTests(unittest.TestCase):
    def setUp(self):
        self.adapter = QwenStructuredAdapter(dict(url='http://fixture.invalid', model='Qwen-fixture',
                                                 max_tokens=2048, timeout=1))
        self.addCleanup(self.adapter.close)

    def test_verdicts_must_cover_every_claim_exactly_once(self):
        self.adapter.validate({'claims': ['A.', 'B.']}, 'ClaimDecompositionOutput')
        for values in ([{'statement': 'A.', 'verdict': 1}],
                       [{'statement': 'A.', 'verdict': True}, {'statement': 'B.', 'verdict': 0}],
                       [{'statement': 'Changed.', 'verdict': 1}, {'statement': 'B.', 'verdict': 0}]):
            with self.assertRaises(ValueError):
                self.adapter.validate({'statements': values}, 'NLIStatementOutput')

    @unittest.skipUnless(importlib.util.find_spec('ragas'), 'Optional Ragas package not installed')
    def test_actual_official_metric_with_mocked_local_transport(self):
        metric, adapter, implementation = create_backend(self.adapter.config)
        self.addCleanup(adapter.close)
        responses = [dict(text=json.dumps({'claims': ['A.', 'B.']}), finish_reason='stop'),
                     dict(text=json.dumps({'statements': [
                         {'statement': 'A.', 'reason': 'Supported.', 'verdict': 1},
                         {'statement': 'B.', 'reason': 'Not supported.', 'verdict': 0}]}), finish_reason='stop')]
        with patch.object(adapter.shared, 'completion', side_effect=responses) as completion:
            self.assertEqual(asyncio.run(metric.ascore(response='A. B.', reference='A.')).value, 0.5)
        self.assertEqual(completion.call_count, 2)
        self.assertEqual(len(implementation), 2)
        self.assertEqual(adapter.calls[-1]['schema'], 'NLIStatementOutput')

    @unittest.skipUnless(importlib.util.find_spec('ragas'), 'Optional Ragas package not installed')
    def test_actual_metric_retries_incomplete_audit_without_inflating_score(self):
        metric, adapter, _ = create_backend(self.adapter.config)
        self.addCleanup(adapter.close)
        values = [{'claims': ['A.', 'B.']}, {'statements': [
            {'statement': 'A.', 'reason': 'Supported.', 'verdict': 1}]}, {'statements': [
            {'statement': 'A.', 'reason': 'Supported.', 'verdict': 1},
            {'statement': 'B.', 'reason': 'Not supported.', 'verdict': 0}]}]
        with patch.object(adapter.shared, 'completion', side_effect=[
                dict(text=json.dumps(value), finish_reason='stop') for value in values]):
            self.assertEqual(asyncio.run(metric.ascore(response='A. B.', reference='A.')).value, 0.5)
        self.assertIn('omitted', adapter.calls[1]['error'])
        self.assertEqual(len(adapter.calls[-1]['parsed']['statements']), 2)

    @unittest.skipUnless(importlib.util.find_spec('ragas'), 'Optional Ragas package not installed')
    def test_actual_metric_empty_decomposition_has_zero_score(self):
        metric, adapter, _ = create_backend(self.adapter.config)
        self.addCleanup(adapter.close)
        with patch.object(adapter.shared, 'completion', return_value=dict(
                text='{"claims": []}', finish_reason='stop')) as completion:
            self.assertEqual(asyncio.run(metric.ascore(response='No information.', reference='A.')).value, 0)
        self.assertEqual(completion.call_count, 1)


if __name__ == '__main__':
    unittest.main()
