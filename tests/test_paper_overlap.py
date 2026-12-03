"""Synthetic matched-question comparisons, never experimental study results."""

import argparse
from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from src.chatbot_eval.paper_overlap import MAIN, compare_cases, run, verify_protocols
from tests.test_paper_metrics import MetricFixtures


def row(qa_id, score):
    return dict(qa_id=qa_id, question=qa_id + '?', reference='Fixture reference.', answer='Fixture answer.',
                accuracy_status='graded' if score is not None else 'judge_error', accuracy_score=score,
                accuracy_reason='Fixture.', generation_error='', abstained=False)


class OverlapTests(unittest.TestCase):
    def test_all_regions_and_same_totals_with_different_positive_questions(self):
        masks = ['100', '010', '110', '001', '101', '011', '111', '000']
        conditions = {name: [row(f'q{i}', int(mask[column])) for i, mask in enumerate(masks)]
                      for column, name in enumerate(MAIN)}
        conditions['ai_annotations'].reverse()
        stats, paired = compare_cases(conditions)
        self.assertEqual(stats['venn']['region_counts'], {mask: 1 for mask in masks})
        pair = stats['pairwise']['docling__ai_annotations']
        self.assertEqual(len(pair['left_only_positive']), 2)
        self.assertFalse(pair['left_positives_subset_of_right'])
        self.assertEqual(len(paired), 8)

    def test_missing_judgment_is_excluded_not_counted_as_incorrect(self):
        conditions = {name: [row('q1', 1), row('q2', 0)] for name in MAIN}
        conditions['docling'][1] = row('q2', None)
        stats, _ = compare_cases(conditions)
        self.assertEqual(stats['venn']['jointly_graded'], 1)
        self.assertEqual(stats['venn']['excluded_ids'], ['q2'])
        self.assertEqual(stats['conditions']['docling']['accuracy']['value'], 1)

    def test_different_references_and_missing_ids_are_rejected(self):
        conditions = {name: [row('q1', 1)] for name in MAIN}
        changed = copy.deepcopy(conditions)
        changed['ai_annotations'][0]['reference'] = 'Different'
        with self.assertRaises(ValueError):
            compare_cases(changed)
        conditions['docling'].append(row('extra', 0))
        with self.assertRaises(ValueError):
            compare_cases(conditions)


class ComparisonFilesTests(MetricFixtures):
    @unittest.skipUnless(importlib.util.find_spec('matplotlib_venn'), 'Optional figure package not installed')
    def test_exports_table_paired_data_and_watermarked_figure(self):
        paths = {}
        for column, name in enumerate(MAIN):
            folder = self.root / name
            folder.mkdir()
            paths[name] = folder / 'paper_judged_results.json'
            rows = [r | dict(llm_judge_status='graded', llm_judge_score=int(i == column % 2))
                    for i, r in enumerate(self.rows)]
            paths[name].write_text(json.dumps(rows), encoding='utf-8')
        args = argparse.Namespace(**paths, references=self.refs, output=self.root / 'comparison',
                                  no_context=None, expected_cases=2, fixture=True)
        with redirect_stdout(io.StringIO()):
            stats = run(args)
        self.assertEqual(stats['cases'], 2)
        for name in ('metrics.csv', 'paired_cases.csv', 'comparison.json', 'metrics_table.tex',
                     'report.md', 'overlap.png', 'overlap.pdf'):
            self.assertTrue((args.output / name).exists(), name)
        table = (args.output / 'metrics_table.tex').read_text()
        self.assertIn('Software fixture only', table)
        self.assertIn('Factual precision & --', table)
        self.assertNotIn('Ragas factual precision', table)

    def test_different_judge_models_are_rejected(self):
        paths = {}
        for i, name in enumerate(MAIN):
            folder = self.root / name
            folder.mkdir()
            paths[name] = folder / 'results.json'
            (folder / 'paper_judge_manifest.json').write_text(json.dumps({'signature': {
                'judge_model': f'Model-{i}', 'judge_prompt_sha256': 'fixture', 'temperature': 0,
                'judge_max_tokens': 2048, 'judge_timeout': 300}}))
        with self.assertRaisesRegex(ValueError, 'settings differ'):
            verify_protocols(paths)


if __name__ == '__main__':
    unittest.main()
