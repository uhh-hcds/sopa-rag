"""Paper comparison: direct Docling context versus eligible-annotation RAG.

Run with python -m src.chatbot_eval.paper_runner --help.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time

from requests.exceptions import ConnectionError as ModelConnectionError, Timeout as ModelTimeout

from .ground_truth import load_ground_truth
from .metrics import _citation_accuracy, _grounding_score, _retrieval_hit
from .paper_context import digest, load_documents, pack_sources
from .paper_model import EVIDENCE_PROMPT, PROMPT, call_model, check_endpoint, validate_citations


MANUAL = ('manual_correctness', 'manual_completeness',
          'manual_citation_accuracy', 'manual_hallucination_check', 'manual_notes')
SOURCE_METRICS = ('legacy_citation_accuracy', 'legacy_grounding_proxy',
                  'expected_source_match', 'citation_source_validity', 'citation_quote_validity')


def save_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.writing')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    pending.replace(path)


def rag_sources(question, db, top_k):
    from src.chatbot.retriever import hybrid_search
    chunks = hybrid_search(question, db_file=str(db), top_k=top_k)
    return [{'document_name': c.get('filename') or c.get('document_id'),
             'page': c.get('page'), 'annotation_id': c.get('annotation_id'),
             'text': c.get('chunk_text') or c.get('text') or c.get('source_excerpt') or '',
             'acceptance_level': c.get('acceptance_level'),
             'confirmed_count': c.get('confirmed_count')} for c in chunks]


def score(case, parsed, sources, mode, error):
    refs = validate_citations(parsed.get('citations', []), sources)
    valid = [c for c in refs if c['source_valid']]
    n = len(refs)
    return {'citations': refs,
            'legacy_citation_accuracy': 0.0 if error else _citation_accuracy(case, refs),
            'legacy_grounding_proxy': _grounding_score(parsed.get('answer', ''), refs, error),
            'expected_source_match': 0.0 if error else _citation_accuracy(case, valid),
            'citation_source_validity': sum(c['source_valid'] for c in refs) / n if n else 0.0,
            'citation_quote_validity': sum(c['quote_valid'] for c in refs) / n if n else 0.0,
            'citation_presence': bool(refs),
            'retrieval_hit': _retrieval_hit(case, [dict(s, filename=s['document_name']) for s in sources])
                             if mode == 'rag' else None}


def consolidate(question, candidates, budget, config, calls, case_dir):
    """Hierarchical top-two selection. All omitted candidates remain in the audit."""
    for level in range(1, 13):
        groups = pack_sources(candidates, budget)
        if len(groups) <= 1:
            return candidates
        before = len(json.dumps(candidates, ensure_ascii=False))
        retained = []
        for index, group in enumerate(groups):
            print(f'  consolidation {level}: group {index + 1}/{len(groups)}', flush=True)
            record = call_model(question, group, {**config, 'stage': 'reduction'})
            record.update(stage='reduction', level=level, group=index, input_sources=group)
            calls.append(record)
            save_json(case_dir / 'calls.json', calls)
            if record.get('parse_error'):
                raise ValueError(f"Consolidation {level}/{index}: {record['parse_error']}")
            refs = validate_citations(record['parsed']['citations'], group)
            if any(not r['source_valid'] or not r['quote_valid'] for r in refs):
                raise ValueError('Consolidation returned evidence outside its input')
            limit = min(2, max(1, len(group) // 2))
            chosen = [] if record['parsed']['abstained'] else refs[:limit]
            record['retained_citations'] = chosen
            record['selection_limit'] = limit
            save_json(case_dir / 'calls.json', calls)
            retained.extend({'document_name': c['document_name'], 'page': c['page'],
                             'annotation_id': c.get('annotation_id'), 'text': c['quote']}
                            for c in chosen)
        candidates = list({json.dumps(c, sort_keys=True): c for c in retained}.values())
        if not candidates:
            return []
        if len(json.dumps(candidates, ensure_ascii=False)) >= before:
            raise ValueError('Consolidation made no size reduction; refusing to truncate source text')
    raise ValueError('Consolidation exceeded 12 levels')


def evaluate(case, sources, args, config, case_dir, prepared_windows=None):
    start = time.monotonic()
    parsed = {'answer': '', 'citations': [], 'abstained': None}
    error = ''
    calls = []
    windows = prepared_windows or pack_sources(sources, args.context_chars)
    try:
        if args.overflow == 'error' and len(windows) > 1:
            raise ValueError(f'Context needs {len(windows)} windows. Use --overflow windowed explicitly.')
        if not sources:
            parsed = {'answer': 'Keine relevante Information im Kontext gefunden.',
                      'citations': [], 'abstained': True}
        else:
            for index, window in enumerate(windows):
                print(f"  {case.qa_id}: evidence {index + 1}/{len(windows)}", flush=True)
                record = call_model(case.question, window, {**config, 'stage': 'extraction'})
                record['window'] = index
                calls.append(record)
                save_json(case_dir / 'calls.json', calls)
                if record.get('parse_error'):
                    raise ValueError(f"Window {index}: {record['parse_error']}")
                record['parsed']['citations'] = validate_citations(record['parsed']['citations'], window)
            candidates = []
            for record in calls:
                result = record['parsed']
                if result['abstained']:
                    continue
                for c in result['citations']:
                    if c['source_valid'] and c['quote_valid']:
                        candidates.append({'document_name': c['document_name'], 'page': c['page'],
                                           'annotation_id': c.get('annotation_id'), 'text': c['quote']})
            candidates = list({json.dumps(c, sort_keys=True): c for c in candidates}.values())
            save_json(case_dir / 'selected_evidence.json', candidates)
            candidates = consolidate(case.question, candidates, args.context_chars, config, calls, case_dir)
            save_json(case_dir / 'synthesis_context.json', candidates)
            if not candidates:
                if any(c.get('parsed', {}).get('invalid_selected_ids') for c in calls):
                    raise ValueError('No usable evidence after unresolved invalid selections; not a safe abstention')
                parsed = {'answer': 'Keine zitierbare Information im Kontext gefunden.',
                          'citations': [], 'abstained': True}
            else:
                print(f'  {case.qa_id}: final synthesis', flush=True)
                record = call_model(case.question, candidates, config)
                record['stage'] = 'synthesis'
                calls.append(record)
                save_json(case_dir / 'calls.json', calls)
                if record.get('parse_error'):
                    raise ValueError(f"Synthesis: {record['parse_error']}")
                parsed = record['parsed']
    except Exception as exc:
        if args.mode == 'baseline' and isinstance(exc, (ModelConnectionError, ModelTimeout)):
            raise
        error = f'{type(exc).__name__}: {exc}'
    return {**case.to_dict(), 'mode': args.mode, 'answer': parsed['answer'],
            'abstained': parsed['abstained'], 'error': error,
            'elapsed_seconds': round(time.monotonic() - start, 3),
            'model_calls': len(calls), 'context_windows': len(windows),
            'model_requests': sum(1 + len(c.get('previous_attempts', []))
                                  + int(bool(c.get('retry_error'))) for c in calls),
            'format_retries': sum(len(c.get('previous_attempts', []))
                                  + int(bool(c.get('retry_error'))) for c in calls),
            'consolidation_calls': sum(c.get('stage') == 'reduction' for c in calls),
            'selection_has_invalid_ids': any(c.get('parsed', {}).get('invalid_selected_ids') for c in calls),
            'selection_warnings': [
                {'stage': c.get('stage'), 'window': c.get('window'), 'level': c.get('level'),
                 'group': c.get('group'), 'invalid_ids': c['parsed']['invalid_selected_ids']}
                for c in calls if c.get('parsed', {}).get('invalid_selected_ids')],
            **score(case, parsed, sources, args.mode, error),
            **{key: '' for key in MANUAL}}


def write_outputs(folder, results, manifest, prepared=False):
    save_json(folder / 'results.json', results)
    if results:
        with (folder / 'results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            for row in results:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                                 for k, v in row.items()})
    n = len(results)
    summary = {'mode': manifest['mode'], 'prepared_only': prepared, 'cases': n,
               'errors': sum(bool(r['error']) for r in results),
               'abstentions': sum(r['abstained'] is True for r in results),
               'answered': sum(bool(r['answer']) and not r['error'] and not r['abstained'] for r in results),
               'selection_warning_cases': sum(bool(r.get('selection_has_invalid_ids')) for r in results),
               'clean_answered': sum(bool(r['answer']) and not r['error'] and not r['abstained']
                                     and not r.get('selection_has_invalid_ids') for r in results),
               'metrics': {key: round(sum(float(r.get(key) or 0) for r in results) / n, 4) if n else None
                           for key in SOURCE_METRICS},
               'retrieval_hit_rate': sum(bool(r['retrieval_hit']) for r in results) / n
                                     if n and manifest['mode'] == 'rag' else None,
               'clinical_review': 'Pending: complete manual columns in results.csv. No clinical accuracy or hallucination-free claim is computed.'}
    save_json(folder / 'summary.json', summary)
    lines = ['# Paper evaluation', '', f"Mode: {manifest['mode']}",
             f"Status: {'PREPARATION ONLY - no model answers' if prepared else 'Executed'}", '',
             '```json', json.dumps(summary, indent=2), '```', '',
             'Expected-source match reuses the legacy document/page heuristic (1, 0.7, 0.4, 0).',
             'Legacy metrics are calculated on model-returned references, without UI fallback citations.',
             'Citation source validity checks membership in supplied context.',
             'Quote validity checks literal text after whitespace normalization; it does not prove entailment.',
             'Retrieval is N/A for the document baseline. No combined reliability score is reported.',
             'Errors remain in the metric denominator. Abstentions are reported separately.',
             'Selection warnings remain explicit; answered includes partial-evidence responses, clean_answered excludes them.',
             'Use the same manual rubric for both variants; review answers blind to mode where practical.',
             '', '## Cases', '', '| ID | Error | Abstained | Source match |', '|---|---|---|---|']
    lines += [f"| {r['qa_id']} | {r['error'].replace('|', '/')} | {r['abstained']} | {r['expected_source_match']} |" for r in results]
    (folder / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    pdf = canvas.Canvas(str(folder / 'report.pdf'), pagesize=A4)
    pdf.setTitle('Paper evaluation summary')
    y = 800
    for line in ['Paper evaluation - ' + manifest['mode'],
                 'PREPARATION ONLY' if prepared else 'Model run',
                 f'Cases: {n} | Errors: {summary["errors"]} | Abstentions: {summary["abstentions"]}',
                 f'Selection-warning cases: {summary["selection_warning_cases"]} | Clean answers: {summary["clean_answered"]}',
                 *[f'{key}: {value}' for key, value in summary['metrics'].items()],
                 f'Retrieval hit rate: {summary["retrieval_hit_rate"]}',
                 'Clinical correctness/completeness: pending manual review.',
                 'Literal quotes and citations do not prove absence of hallucinations.',
                 'See results.csv, report.md and manifest.json for details.']:
        pdf.setFont('Helvetica', 11)
        pdf.drawString(40, y, line)
        y -= 28
    pdf.save()


def run(args):
    resume = getattr(args, 'resume', None)
    if resume and (args.mode != 'baseline' or args.prepare_only):
        raise ValueError('--resume is supported only for real baseline runs')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    if args.top_k < 1 or args.max_tokens < 0:
        raise ValueError('top-k must be positive and max-tokens must be non-negative')
    cases = load_ground_truth(args.ground_truth, limit=args.limit)
    if not cases or len({c.qa_id for c in cases}) != len(cases):
        raise ValueError('Ground truth must contain cases with unique IDs')
    config = {k: getattr(args, k) for k in ('api_url', 'model', 'max_tokens', 'temperature', 'timeout')}
    config['json_mode'] = getattr(args, 'json_mode', 'schema')
    config['evidence_max_tokens'] = getattr(args, 'evidence_max_tokens', 256)
    config['consolidation_top_k'] = 2
    if config['evidence_max_tokens'] < 1:
        raise ValueError('evidence-max-tokens must be positive')
    if args.prepare_only and args.mode != 'baseline':
        raise ValueError('--prepare-only requires --mode baseline')
    endpoint = check_endpoint(config) if not args.prepare_only else None
    folder = Path(resume) if resume else Path(args.output) / (
        args.mode + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    manifest = {'mode': args.mode, 'created_at': datetime.now(timezone.utc).isoformat(),
                'config': config, 'arguments': vars(args), 'ground_truth_sha256': digest(args.ground_truth),
                'prompt_sha256': hashlib.sha256((EVIDENCE_PROMPT + '\n' + PROMPT).encode()).hexdigest(),
                'generation_protocol': 'source_span_ids_hierarchical_top2_v5_invalid_id_audit',
                'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
                'working_tree': subprocess.run(['git', 'status', '--short'], capture_output=True, text=True).stdout,
                'page_convention': 'Docling zero-based pageNumber + 1 = physical PDF page',
                'scope': 'all supplied documents; no ground-truth source filtering',
                'text_only': True}
    manifest['endpoint_model'] = endpoint
    manifest['evaluation_code_sha256'] = {
        p.name: digest(p) for p in Path(__file__).parent.glob('paper_*.py')}
    all_sources, baseline_windows = [], None
    if args.mode == 'baseline':
        all_sources, manifest['documents'] = load_documents(args.documents)
        manifest['corpus_documents'] = sorted({s['document_name'] for s in all_sources})
        baseline_windows = pack_sources(all_sources, args.context_chars)
        manifest['windows_per_question'] = len(baseline_windows)
        locations = {(s['document_name'], s['page']) for s in all_sources}
        manifest['preparation'] = {
            'questions': len(cases), 'text_pages': len(locations),
            'window_calls_before_synthesis': len(cases) * len(baseline_windows),
            'references_without_text_page': [c.qa_id for c in cases
                                             if (c.document_name, c.page_number) not in locations],
        }
        if not args.prepare_only and args.overflow == 'error' and len(baseline_windows) > 1:
            raise ValueError('Baseline exceeds one window. Use --overflow windowed.')
    if resume:
        previous = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if previous['mode'] != 'baseline' or previous['arguments'].get('prepare_only'):
            raise ValueError('Resume requires a previous model baseline run')
        for key in ('config', 'ground_truth_sha256', 'prompt_sha256', 'evaluation_code_sha256', 'preparation'):
            if previous.get(key) != manifest[key]:
                raise ValueError(f'Cannot resume with different {key}')
        original_docs = [(d['document'], d['sha256']) for d in previous['documents']]
        if original_docs != [(d['document'], d['sha256']) for d in manifest['documents']]:
            raise ValueError('Cannot resume with different Docling files')
        for key in ('context_chars', 'overflow', 'limit'):
            if previous['arguments'][key] != getattr(args, key):
                raise ValueError(f'Cannot resume with different {key}')
        for key in ('id', 'root', 'max_model_len'):
            if previous['endpoint_model'].get(key) != endpoint.get(key):
                raise ValueError(f'Cannot resume with different model {key}')
        manifest = previous
    else:
        folder.mkdir(parents=True)
        shutil.copyfile(args.ground_truth, folder / ('ground_truth' + Path(args.ground_truth).suffix))
    if args.mode == 'rag':
        from .runner import _validate_database
        from src.chatbot.indexer import build_indexes
        _validate_database(Path(args.db))
        manifest['database_sha256_before_indexing'] = digest(args.db)
        manifest['index_stats'] = build_indexes(args.db)
        with sqlite3.connect(args.db) as conn:
            manifest['acceptance_counts'] = dict(conn.execute(
                'SELECT acceptance_level, COUNT(*) FROM rag_export_ready GROUP BY acceptance_level').fetchall())
            eligible = conn.execute('SELECT id, filename, final_data FROM rag_export_ready ORDER BY id').fetchall()
            manifest['corpus_documents'] = sorted({row[1] for row in eligible})
            save_json(folder / 'eligible_annotations_snapshot.json', eligible)
            manifest['eligible_annotations_sha256'] = digest(folder / 'eligible_annotations_snapshot.json')
    (folder / 'prompt.txt').write_text(PROMPT, encoding='utf-8')
    (folder / 'extraction_prompt.txt').write_text(EVIDENCE_PROMPT, encoding='utf-8')
    save_json(folder / 'manifest.json', manifest)
    print(f'Output: {folder}', flush=True)
    if args.prepare_only:
        if args.mode == 'baseline':
            save_json(folder / 'context_windows.json', baseline_windows)
        write_outputs(folder, [], manifest, prepared=True)
        save_json(folder / 'preflight.json', manifest['preparation'])
        print(f'Prepared {len(cases)} questions; no model was called.', flush=True)
        return folder
    results = []
    for pos, case in enumerate(cases, 1):
        print(f'[{pos}/{len(cases)}] {case.qa_id}', flush=True)
        case_dir = folder / f'case_{pos:04d}'
        saved = case_dir / 'result.json'
        if resume and saved.exists():
            result = json.loads(saved.read_text(encoding='utf-8'))
            if result['qa_id'] != case.qa_id or result['question'] != case.question:
                raise ValueError(f'Checkpoint does not match {case.qa_id}')
            results.append(result)
            continue
        case_dir.mkdir(exist_ok=bool(resume))
        interrupted_calls = case_dir / 'calls.json'
        if resume and interrupted_calls.exists():
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            interrupted_calls.rename(case_dir / f'calls_interrupted_{stamp}.json')
        # Retrieval failures are retained as error cases, not silently skipped.
        try:
            sources = all_sources if args.mode == 'baseline' else rag_sources(case.question, args.db, args.top_k)
            save_json(case_dir / 'context.json', sources)
            result = evaluate(case, sources, args, config, case_dir, baseline_windows)
        except (ModelConnectionError, ModelTimeout) as exc:
            raise RuntimeError(f'Model connection interrupted. Reconnect, then resume with --resume "{folder}".') from exc
        except Exception as exc:
            result = {**case.to_dict(), 'mode': args.mode, 'answer': '', 'abstained': None,
                      'error': str(exc), 'elapsed_seconds': 0, 'model_calls': 0, 'context_windows': 0,
                      **score(case, {}, [], args.mode, str(exc)), **{key: '' for key in MANUAL}}
        results.append(result)
        pending = saved.with_suffix('.tmp')
        save_json(pending, result)
        pending.replace(saved)
        write_outputs(folder, results, manifest)
    if resume:
        csv_path = folder / 'results.csv'
        saved_ids = []
        if csv_path.is_file():
            with csv_path.open(encoding='utf-8-sig', newline='') as stream:
                saved_ids = [row['qa_id'] for row in csv.DictReader(stream)]
        if saved_ids != [r['qa_id'] for r in results] or not (folder / 'report.pdf').exists():
            write_outputs(folder, results, manifest)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('baseline', 'rag'), required=True)
    parser.add_argument('--ground-truth', default='data/ground_truth/rag_ground_truth_qa.xlsx')
    parser.add_argument('--documents', default='data/conversion_output')
    parser.add_argument('--db', default='uke_database.db')
    parser.add_argument('--output', default='outputs/paper_evaluation')
    parser.add_argument('--api-url', default=os.environ.get('CHATBOT_API_URL', 'http://ltgpu3:8001/v1/chat/completions'))
    parser.add_argument('--model', default=os.environ.get('CHATBOT_MODEL', 'medgemma-4b'))
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--context-chars', type=int, default=10000,
                        help='Serialized source budget only; allow room for prompt and output in model token window.')
    parser.add_argument('--max-tokens', type=int, default=0,
                        help='0 removes the client output cap; server/context limits still apply.')
    parser.add_argument('--json-mode', choices=('schema', 'prompt'), default='schema',
                        help='schema asks vLLM to constrain JSON; prompt is an explicit compatibility mode.')
    parser.add_argument('--evidence-max-tokens', type=int, default=256,
                        help='Budget for literal-quote extraction, separate from final answer length.')
    parser.add_argument('--temperature', type=float, default=0)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--overflow', choices=('error', 'windowed'), default='error',
                        help='windowed scans all fixed windows then synthesizes literal evidence; no query ranking.')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', help='Continue an interrupted baseline in its existing output folder.')
    try:
        run(parser.parse_args())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(1, f'Paper evaluation: {exc}\n')


if __name__ == '__main__':
    main()
