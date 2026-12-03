"""Four-condition orchestration checks with no live models or real study results."""

import argparse
from contextlib import redirect_stdout
import importlib.util
import io
import json
from unittest.mock import Mock, patch

from src.chatbot_eval import paper_batch
from tests.test_paper_metrics import MetricFixtures


class BatchTests(MetricFixtures):
    def options(self, **changes):
        paths = {}
        for name in paper_batch.CONDITIONS:
            path = self.root / f'{name}.json'
            path.write_text(json.dumps(self.rows), encoding='utf-8')
            paths[name] = path
        return argparse.Namespace(**(paths | dict(references=self.refs, output=self.root / 'batch',
            judge_url='http://fixture.invalid', judge_model='Qwen-fixture', max_tokens=2048,
            timeout=1, expected_cases=2, prepare_only=True) | changes))

    def evaluate(self, args):
        with redirect_stdout(io.StringIO()):
            return paper_batch.run(args)

    def test_prepare_all_four_without_calling_models_or_creating_scores(self):
        self.rows[0].update(llm_judge_status='graded', llm_judge_score=0,
                            ground_truth_answer='Old reference')
        args = self.options()
        with patch('requests.Session.post') as post:
            self.assertEqual(self.evaluate(args), 0)
        post.assert_not_called()
        for name in paper_batch.CONDITIONS:
            rows = json.loads((args.output / name / 'input/results.json').read_text())
            self.assertEqual(rows[0]['answer'], self.rows[0]['answer'])
            self.assertEqual(rows[0]['ground_truth_answer'], 'Fact 1.')
            self.assertNotIn('llm_judge_score', rows[0])
            self.assertFalse((args.output / name / 'factual/results.json').exists())

    def test_all_inputs_are_validated_before_any_output_or_network_request(self):
        args = self.options()
        args.ai_annotations.write_text(json.dumps(self.rows[:1]))
        with patch('requests.Session.post') as post, self.assertRaises(ValueError):
            self.evaluate(args)
        post.assert_not_called()
        self.assertFalse(args.output.exists())

    def test_changed_inputs_cannot_overwrite_prepared_batch(self):
        args = self.options()
        self.evaluate(args)
        args.judge_model = 'Different model'
        with self.assertRaisesRegex(ValueError, 'settings changed'):
            self.evaluate(args)

    @staticmethod
    def response(*args, **kwargs):
        prompt = kwargs['json']['messages'][0]['content']
        if 'OUTPUT SCHEMA:' not in prompt:
            value = dict(score=1, status='graded', reason='Software fixture.')
        elif 'ClaimDecompositionOutput' in prompt:
            value = dict(claims=['Fixture fact.'])
        else:
            value = dict(statements=[dict(statement='Fixture fact.', verdict=1, reason='Software fixture.')])
        response = Mock(ok=True, status_code=200)
        response.json.return_value = dict(model='Qwen-fixture', choices=[
            dict(finish_reason='stop', message=dict(content=json.dumps(value)))])
        return response

    @patch('requests.Session.post', side_effect=response)
    def test_unavailable_judge_keeps_checkpoints_without_calling_factual_metric(self, post):
        args = self.options(prepare_only=False)
        # Simulate a saved judge error, without waiting through real network retries.
        def failed_judge(options):
            rows = [r | dict(llm_judge_status='judge_error', llm_judge_score=None) for r in self.rows]
            options.output.mkdir(parents=True)
            (options.output / 'paper_judged_results.json').write_text(json.dumps(rows))
            return 1
        with patch.object(paper_batch.paper_judge, 'run', side_effect=failed_judge), patch.object(
                paper_batch.paper_factual, 'run') as factual:
            self.assertEqual(self.evaluate(args), 1)
        factual.assert_not_called()
        post.assert_not_called()
        self.assertFalse((args.output / 'comparison').exists())

    def test_complete_offline_batch_with_actual_metric_and_resume(self):
        if not all(importlib.util.find_spec(name) for name in ('ragas', 'matplotlib_venn')):
            self.skipTest('Optional metric and figure dependencies not installed')
        args = self.options()
        self.evaluate(args)
        args.prepare_only = False
        with patch('requests.Session.post', side_effect=self.response) as post:
            self.assertEqual(self.evaluate(args), 0)
        self.assertEqual(post.call_count, 24)  # 8 binary, 8 decomposition, 8 NLI calls.
        stats = json.loads((args.output / 'comparison/comparison.json').read_text())
        self.assertEqual(set(stats['conditions']), set(paper_batch.CONDITIONS))
        self.assertEqual(stats['venn']['region_counts']['111'], 2)
        self.assertEqual(stats['protocol_warnings'], [])
        self.assertTrue((args.output / 'comparison/metrics_table.tex').exists())
        with patch('requests.Session.post') as post:
            self.assertEqual(self.evaluate(args), 0)
        post.assert_not_called()
