"""Offline checks; model responses are fixtures, never scientific results."""

import argparse
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from src.chatbot_eval.ground_truth import GroundTruthCase
from src.chatbot_eval.paper_context import load_documents, pack_sources
from src.chatbot_eval.paper_model import call_model, check_endpoint, evidence_units, parse_evidence, parse_response, validate_citations
from src.chatbot_eval.paper_runner import consolidate, evaluate, run, score
from src.chatbot_eval.paper_compare import compare
from src.chatbot_eval.paper_pilot import snapshot_document


def case():
    return GroundTruthCase('q1', 'sample.pdf', 'SOP', 1, '', '', 'Frage?',
                           'expected secret answer', 'secret evidence', 'text', '')


def args(**overrides):
    values = dict(mode='baseline', context_chars=1000, overflow='windowed', limit=1,
                  top_k=10, max_tokens=100, temperature=0, timeout=1,
                  api_url='http://unused', model='fixture', prepare_only=False)
    return argparse.Namespace(**(values | overrides))


class PaperTests(unittest.TestCase):
    def test_excess_evidence_is_consolidated_with_source_audit(self):
        sources = [{'document_name': 'sample.pdf', 'page': n+1, 'annotation_id': None,
                    'text': f'Original source {n}. ' + 'Evidence. ' * 30} for n in range(35)]
        def fake(question, context, config):
            self.assertEqual(config['stage'], 'reduction')
            return {'parsed': {'answer': '', 'abstained': False, 'citations': [
                {'document_name': s['document_name'], 'page': s['page'], 'annotation_id': None,
                 'quote': s['text']} for s in context]}}
        calls = []
        with tempfile.TemporaryDirectory() as temp, patch('src.chatbot_eval.paper_runner.call_model', side_effect=fake):
            result = consolidate('Question?', sources, 2000, {}, calls, Path(temp))
            self.assertTrue((Path(temp) / 'calls.json').exists())
        self.assertEqual(len(pack_sources(result, 2000)), 1)
        self.assertTrue(all(source in sources for source in result))
        self.assertTrue(all('input_sources' in record and 'retained_citations' in record for record in calls))
        self.assertGreater(len(calls), 0)

    def test_consolidation_errors_are_not_silently_discarded(self):
        sources = [{'document_name': 'sample.pdf', 'page': n, 'text': 'A' * 800,
                    'annotation_id': None} for n in (1, 2, 3)]
        with tempfile.TemporaryDirectory() as temp, patch('src.chatbot_eval.paper_runner.call_model',
                return_value={'parse_error': 'bad JSON'}):
            with self.assertRaisesRegex(ValueError, 'bad JSON'):
                consolidate('Question?', sources, 1500, {}, [], Path(temp))

    def test_format_retry_keeps_original_response_without_using_reference_answer(self):
        bad = {'parse_error': 'Invalid JSON', 'raw_response': 'broken', 'finish_reason': 'stop'}
        good = {'parsed': {'answer': 'valid', 'abstained': False, 'citations': []}, 'raw_response': '{}'}
        with patch('src.chatbot_eval.paper_model._call_model_once', side_effect=[bad, good]) as call:
            result = call_model('Original question', [{'text': 'original context'}], {'model': 'fixture'})
        self.assertEqual(result['previous_attempts'], [bad])
        self.assertNotIn('parse_error', result)
        self.assertEqual(call.call_args_list[0].args[:2], call.call_args_list[1].args[:2])
        self.assertTrue(call.call_args_list[1].args[2]['_format_retry'])

    def test_unrecoverable_format_error_remains_a_failure(self):
        bad = {'parse_error': 'Still invalid', 'raw_response': 'broken'}
        with patch('src.chatbot_eval.paper_model._call_model_once', side_effect=[dict(bad), dict(bad)]):
            result = call_model('Question', [], {})
        self.assertEqual(result['parse_error'], 'Still invalid')
        self.assertEqual(len(result['previous_attempts']), 1)

    def test_extraction_maps_source_indices_and_rejects_fabricated_quotes(self):
        sources = [{'document_name': 'sample.pdf', 'page': 3, 'annotation_id': None,
                    'text': 'Condition A. Exception B.'}]
        parsed = parse_evidence('{"selected_ids":[0]}', sources)
        self.assertEqual(parsed['citations'][0]['page'], 3)
        self.assertFalse(parsed['abstained'])
        self.assertEqual(parsed['citations'][0]['quote'], sources[0]['text'])
        self.assertTrue(parse_evidence('{"selected_ids":[]}', sources)['abstained'])
        for text in ('{"selected_ids":[1]}', '{"selected_ids":[true]}'):
            result = parse_evidence(text, sources)
            self.assertTrue(result['invalid_selected_ids'])
            self.assertEqual(result['citations'], [])

    def test_mixed_invalid_ids_keep_only_real_sources_and_record_warning(self):
        sources = [{'document_name': 'sample.pdf', 'page': 1, 'text': 'Original.', 'annotation_id': None}]
        result = parse_evidence('{"selected_ids":[999,0,-1,"0"]}', sources)
        self.assertEqual(result['invalid_selected_ids'], [999, -1, '0'])
        self.assertEqual(len(result['citations']), 1)
        self.assertEqual(result['citations'][0]['quote'], 'Original.')

    def test_invalid_id_after_retry_does_not_abort_other_windows(self):
        windows = [[{'document_name': 'sample.pdf', 'page': p,
                     'annotation_id': None, 'text': 'Original.'}] for p in (1, 2)]
        def fake(question, context, config):
            if config.get('stage') == 'extraction' and context[0]['page'] == 1:
                return {'parsed': {'answer': '', 'abstained': True,
                                   'citations': [], 'invalid_selected_ids': [999]}}
            return {'parsed': {'answer': 'Final answer.', 'abstained': False, 'citations': [
                {'document_name': 'sample.pdf', 'page': 2, 'annotation_id': None, 'quote': 'Original.'}]}}
        with tempfile.TemporaryDirectory() as temp, patch('src.chatbot_eval.paper_runner.call_model', side_effect=fake):
            result = evaluate(case(), [s for w in windows for s in w], args(), {}, Path(temp), windows)
        self.assertEqual(result['answer'], 'Final answer.')
        self.assertEqual(result['error'], '')
        self.assertTrue(result['selection_has_invalid_ids'])
        self.assertEqual(result['selection_warnings'][0]['invalid_ids'], [999])
        self.assertEqual(result['model_calls'], 3)

    def test_fixed_spans_cover_every_word_and_copy_only_source_text(self):
        text = ' '.join(f'word{i}' for i in range(137))
        source = {'document_name': 'sample.pdf', 'page': 1, 'text': text, 'annotation_id': None}
        spans = evidence_units([source])
        self.assertEqual(set(text.split()), {word for span in spans for word in span['text'].split()})
        self.assertTrue(all(span['text'] in text for span in spans))
        self.assertEqual(len(parse_evidence('{"selected_ids":[0,0]}', spans)['citations']), 1)

    def test_selection_http_sends_ids_and_question_last(self):
        from unittest.mock import Mock
        response = Mock(ok=True)
        response.json.return_value = {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"selected_ids":[]}'}}]}
        config = {'api_url': 'http://unused', 'model': 'fixture', 'temperature': 0,
                  'max_tokens': 0, 'timeout': 1, 'stage': 'extraction', 'json_mode': 'prompt'}
        with patch('src.chatbot_eval.paper_model.requests.post', return_value=response) as post:
            record = call_model('Precise question?', [{'document_name': 'sample.pdf', 'page': 1, 'text': 'irrelevant'}], config)
        self.assertTrue(record['parsed']['abstained'])
        payload = post.call_args.kwargs['json']
        self.assertEqual(payload['max_tokens'], 256)
        self.assertGreater(payload['messages'][0]['content'].rfind('Precise question?'),
                           payload['messages'][0]['content'].rfind('irrelevant'))

    def test_all_54_windows_are_extracted_before_one_final_answer(self):
        windows = [[{'document_name': 'sample.pdf', 'page': n+1,
                     'annotation_id': None, 'text': 'Relevant condition.' if n == 20 else 'Other text.'}]
                   for n in range(54)]
        observed = []
        def fake(question, context, config):
            stage = config.get('stage', 'synthesis')
            observed.append(stage)
            refs = [{'document_name': 'sample.pdf', 'page': 21, 'annotation_id': None,
                     'quote': 'Relevant condition.'}] if context[0]['page'] == 21 else []
            return {'parsed': {'answer': '' if stage == 'extraction' else 'Final answer.',
                               'abstained': not refs, 'citations': refs}}
        with tempfile.TemporaryDirectory() as temp, \
             patch('src.chatbot_eval.paper_runner.call_model', side_effect=fake):
            result = evaluate(case(), [s for w in windows for s in w], args(), {}, Path(temp), windows)
        self.assertEqual(observed, ['extraction'] * 54 + ['synthesis'])
        self.assertEqual(result['answer'], 'Final answer.')
        self.assertEqual(result['model_calls'], 55)
        self.assertFalse(result['error'])

    def test_explicit_refusal_without_citations_is_normalized(self):
        self.assertEqual(parse_response('{"answer":"Keine Information", "abstained":true}')['citations'], [])
        for raw in ('{"answer":"Answer", "abstained":false}',
                    '{"answer":"No answer", "abstained":true, "citations":null}',
                    '{"answer":"unfinished'):
            with self.assertRaises(ValueError):
                parse_response(raw)

    def test_schema_mode_and_no_client_output_cap(self):
        from unittest.mock import Mock
        response = Mock(ok=True)
        response.json.return_value = {'choices': [{'finish_reason': 'stop', 'message': {
            'content': '{"answer":"Keine Information", "abstained":true, "citations":[]}'}}]}
        config = {'model': 'fixture', 'api_url': 'http://unused', 'temperature': 0,
                  'max_tokens': 0, 'timeout': 1}
        with patch('src.chatbot_eval.paper_model.requests.post', return_value=response) as post:
            record = call_model('Question', [], config)
        payload = post.call_args.kwargs['json']
        self.assertNotIn('max_tokens', payload)
        self.assertIn('citations', payload['structured_outputs']['json']['required'])
        self.assertNotIn('parse_error', record)
        config['json_mode'] = 'prompt'
        with patch('src.chatbot_eval.paper_model.requests.post', return_value=response) as post:
            call_model('Question', [], config)
        self.assertNotIn('structured_outputs', post.call_args.kwargs['json'])

    def test_baseline_resume_reuses_completed_cases_and_keeps_failed_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs = root / 'docs'
            docs.mkdir()
            (docs / 'sample.json').write_text(json.dumps({'doc_id': 'sample.pdf', 'pages': [
                {'pageNumber': 0, 'blobs': [{'type': 'text', 'value': 'Evidence.'}]}]}))
            gt = root / 'gt.csv'
            gt.write_text('qa_id,document_name,page_number,question,ground_truth_answer\n'
                          'q1,sample.pdf,1,Question 1,Expected\nq2,sample.pdf,1,Question 2,Expected\n')
            options = dict(ground_truth=str(gt), documents=str(docs), db=str(root / 'unused.db'),
                           output=str(root / 'runs'), limit=None)
            reply = {'parsed': {'answer': 'Answer', 'abstained': False, 'citations': []}}
            with patch('src.chatbot_eval.paper_runner.check_endpoint', return_value={'id': 'fixture'}), \
                 patch('src.chatbot_eval.paper_runner.call_model', side_effect=[reply, KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):
                    run(args(**options))
            folder = next((root / 'runs').iterdir())
            with patch('src.chatbot_eval.paper_runner.check_endpoint', return_value={'id': 'fixture'}), \
                 patch('src.chatbot_eval.paper_runner.call_model', side_effect=RuntimeError('Test error')) as call:
                self.assertEqual(run(args(**options, resume=str(folder))), folder)
                call.assert_called_once()
                self.assertEqual(call.call_args.args[0], 'Question 2')
                with self.assertRaisesRegex(ValueError, 'different config'):
                    run(args(**options, resume=str(folder), max_tokens=101))
            records = json.loads((folder / 'results.json').read_text(encoding='utf-8'))
            self.assertEqual([r['qa_id'] for r in records], ['q1', 'q2'])
            self.assertIn('Test error', records[1]['error'])

    def test_pilot_snapshot_only_contains_selected_eligible_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            original, snapshot = Path(temp, 'original.db'), Path(temp, 'pilot.db')
            with sqlite3.connect(original) as db:
                db.execute('CREATE TABLE rules (id TEXT, filename TEXT, eligible INT)')
                db.executemany('INSERT INTO rules VALUES (?,?,?)',
                               [('keep', 'sample.pdf', 1), ('reject', 'sample.pdf', 0), ('other', 'other.pdf', 1)])
                db.execute('CREATE VIEW rag_export_ready AS SELECT * FROM rules WHERE eligible = 1')
                db.execute('CREATE TABLE chatbot_chunks (id TEXT)')
            db.close()
            snapshot_document(original, snapshot, 'sample.pdf')
            with sqlite3.connect(snapshot) as db:
                self.assertEqual(db.execute('SELECT id FROM rag_export_ready').fetchall(), [('keep',)])
                self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='chatbot_chunks'").fetchone())
            db.close()

    def test_http_payload_and_raw_response(self):
        from unittest.mock import Mock
        payload = {'answer': 'a', 'abstained': False, 'citations': []}
        response = Mock(ok=True)
        response.json.return_value = {'choices': [{'finish_reason': 'stop',
                                                  'message': {'content': json.dumps(payload)}}],
                                      'usage': {'prompt_tokens': 40}}
        config = {'model': 'fixture', 'api_url': 'http://unused', 'temperature': 0,
                  'max_tokens': 100, 'timeout': 1}
        with patch('src.chatbot_eval.paper_model.requests.post', return_value=response) as post:
            record = call_model('question', [{'text': 'context'}], config)
        self.assertEqual(record['parsed'], payload)
        self.assertEqual(record['usage']['prompt_tokens'], 40)
        self.assertEqual([m['role'] for m in post.call_args.kwargs['json']['messages']], ['user'])
        response.json.return_value['choices'][0]['finish_reason'] = 'length'
        with patch('src.chatbot_eval.paper_model.requests.post', return_value=response):
            record = call_model('question', [], config)
        self.assertIn('max_tokens', record['parse_error'])

    def test_preflight_model_mismatch(self):
        from unittest.mock import Mock
        response = Mock()
        response.json.return_value = {'data': [{'id': 'wrong-model'}]}
        with patch('src.chatbot_eval.paper_model.requests.get', return_value=response):
            with self.assertRaises(ValueError):
                check_endpoint({'api_url': 'http://unused/v1/chat/completions', 'timeout': 1, 'model': 'fixture'})

    def test_docling_pages_and_excluded_images(self):
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, 'doc.json').write_text(json.dumps({'doc_id': 'sample.pdf', 'pages': [
                {'pageNumber': 0, 'blobs': [{'type': 'text', 'value': 'evidence'},
                                           {'type': 'picture', 'value': 'not text'}]}]}))
            sources, manifest = load_documents(temp)
            self.assertEqual(sources[0]['page'], 1)
            self.assertEqual(sources[0]['text'], 'evidence')
            self.assertEqual(manifest[0]['image_blobs_excluded'], 1)

    def test_windows_cover_all_text(self):
        text = ('German text.\n' * 500) + 'END'
        windows = pack_sources([{'document_name': 'sample.pdf', 'page': 1,
                                 'annotation_id': None, 'text': text}], 700)
        self.assertEqual(''.join(s['text'] for w in windows for s in w), text)
        self.assertTrue(all(len(json.dumps(w, ensure_ascii=False)) <= 700 for w in windows))

    def test_quote_check_rejects_invented_evidence(self):
        sources = [{'document_name': 'sample.pdf', 'page': 1, 'text': 'Actual evidence.', 'annotation_id': None}]
        citations = [{'document_name': 'sample.pdf', 'page': 1, 'quote': 'Invented evidence.'},
                     {'document_name': 'other.pdf', 'page': 1, 'quote': 'Actual evidence.'}]
        checked = validate_citations(citations, sources)
        self.assertTrue(checked[0]['source_valid'])
        self.assertFalse(checked[0]['quote_valid'])
        self.assertFalse(checked[1]['source_valid'])
        self.assertFalse(checked[1]['quote_valid'])

    def test_response_schema(self):
        with self.assertRaises(ValueError):
            parse_response('{"answer":"a", "citations":[], "abstained":"false"}')

    def test_no_retrieval_score_for_baseline(self):
        self.assertIsNone(score(case(), {}, [], 'baseline', '')['retrieval_hit'])
        self.assertFalse(score(case(), {}, [], 'rag', '')['retrieval_hit'])

    def test_single_window_and_no_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            sources = [{'document_name': 'sample.pdf', 'page': 1, 'text': 'data', 'annotation_id': None}]
            with patch('src.chatbot_eval.paper_runner.call_model', return_value={
                    'parsed': {'answer': 'uncited', 'abstained': False, 'citations': []}}):
                result = evaluate(case(), sources, args(), {}, Path(temp))
            self.assertEqual(result['error'], '')
            self.assertEqual(result['citations'], [])
            self.assertEqual(result['expected_source_match'], 0)

    def test_overflow_is_error_without_network(self):
        with tempfile.TemporaryDirectory() as temp:
            sources = [{'document_name': 'sample.pdf', 'page': 1, 'text': 'x' * 3000, 'annotation_id': None}]
            with patch('src.chatbot_eval.paper_runner.call_model') as mock:
                result = evaluate(case(), sources, args(overflow='error'), {}, Path(temp))
            self.assertIn('windows', result['error'])
            mock.assert_not_called()

    def test_complete_offline_runs_and_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'docs').mkdir()
            (root / 'docs' / 'sample.json').write_text(json.dumps({'doc_id': 'sample.pdf', 'pages': [
                {'pageNumber': 0, 'blobs': [{'type': 'text', 'value': 'Actual evidence.'}]}]}))
            gt = root / 'gt.csv'
            gt.write_text('qa_id,document_name,page_number,question,ground_truth_answer\nq1,sample.pdf,1,Frage?,secret\n')
            options = dict(ground_truth=str(gt), documents=str(root / 'docs'),
                           db=str(root / 'unused.db'), output=str(root / 'runs'))
            def fake(question, sources, config):
                self.assertEqual(question, 'Frage?')
                self.assertNotIn('secret', json.dumps(sources))
                return {'parsed': {'answer': 'Answer', 'abstained': False,
                                   'citations': [{'document_name': 'sample.pdf', 'page': 1,
                                                 'annotation_id': None, 'quote': 'Actual evidence.'}]}}
            with patch('src.chatbot_eval.paper_runner.call_model', side_effect=fake), \
                 patch('src.chatbot_eval.paper_runner.check_endpoint', return_value={'id': 'fixture'}):
                baseline = run(args(**options))
            self.assertFalse(Path(options['db']).exists())
            for artifact in ('results.json', 'results.csv', 'summary.json', 'report.pdf', 'report.md', 'manifest.json'):
                self.assertTrue((baseline / artifact).exists())
            # Build a matched RAG output fixture to exercise pairing and guards.
            import shutil
            rag = root / 'rag'
            shutil.copytree(baseline, rag)
            manifest = json.loads((rag / 'manifest.json').read_text())
            manifest['mode'] = 'rag'
            (rag / 'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(len(compare(baseline, rag, root / 'comparison')), 1)
            manifest['config']['model'] = 'different-model'
            (rag / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                compare(baseline, rag, root / 'invalid')

    def test_windowed_scan_and_synthesis(self):
        sources = [{'document_name': 'sample.pdf', 'page': n, 'text': 'fact' * 170,
                    'annotation_id': None} for n in (1, 2)]
        calls = []
        def fake(question, context, config):
            calls.append(context)
            return {'parsed': {'answer': 'a', 'abstained': False, 'citations': [
                {'document_name': s['document_name'], 'page': s['page'], 'quote': 'fact',
                 'annotation_id': None} for s in context]}}
        with tempfile.TemporaryDirectory() as temp, patch('src.chatbot_eval.paper_runner.call_model', side_effect=fake):
            result = evaluate(case(), sources, args(), {}, Path(temp))
        self.assertFalse(result['error'])
        self.assertEqual(result['model_calls'], 3)
        self.assertEqual({s['page'] for s in calls[-1]}, {1, 2})


if __name__ == '__main__':
    unittest.main()
