"""Re-evaluate saved answers from four conditions with one frozen reference set."""

import argparse
import json
import os
from pathlib import Path

from . import paper_factual, paper_judge, paper_overlap
from .paper_metric_inputs import load_cases

CONDITIONS = ('docling', 'ai_annotations', 'reviewed_annotations', 'no_context')


def run(args):
    references = Path(args.references).resolve()
    output = Path(args.output).resolve()
    paths = {name: Path(getattr(args, name)).resolve() for name in CONDITIONS}
    paths = {name: path / 'results.json' if path.is_dir() else path for name, path in paths.items()}
    # Validate all four datasets before writing files or making any model request.
    cases = {name: load_cases(path, references, reuse_scores=False) for name, path in paths.items()}
    if any(len(rows) != args.expected_cases for rows in cases.values()):
        raise ValueError(f'Every condition must contain {args.expected_cases} matching reference questions')
    metadata = {name: {str(p): paper_judge.digest(p) for p in sorted({
        path.parent / 'manifest.json', path.with_suffix('.run.json'), path.parent / 'answers.run.json'
    }, key=str) if p.exists()} for name, path in paths.items()}
    signature = {'references_sha256': paper_judge.digest(references),
                 'inputs': {name: paper_judge.digest(path) for name, path in paths.items()},
                 'source_metadata': metadata,
                 'code': {p.name: paper_judge.digest(p) for p in [
                     Path(__file__), Path(paper_factual.__file__), Path(paper_judge.__file__),
                     Path(paper_overlap.__file__), Path(__file__).with_name('paper_metric_inputs.py'),
                     paper_judge.JUDGE_SOURCE]},
                 'judge_url': args.judge_url, 'judge_model': args.judge_model,
                 'max_tokens': args.max_tokens, 'timeout': args.timeout}
    marker = output / 'batch_manifest.json'
    if marker.exists():
        if json.loads(marker.read_text(encoding='utf-8'))['signature'] != signature:
            raise ValueError('Batch inputs, code or settings changed; use a new output directory')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('Batch output is not empty; use a new output directory')
    for path in paths.values():
        if output == path.parent or output in path.parents:
            raise ValueError('Batch output must not contain or overwrite a source input')
    shared = paper_judge.load_shared_judge()
    output.mkdir(parents=True, exist_ok=True)
    shared.write_json(marker, {'signature': signature, 'inputs': {n: str(p) for n, p in paths.items()},
        'references': str(references), 'prepared_only': args.prepare_only,
        'note': 'Saved answers are unchanged. Prior scores are not reused: all conditions are judged '
                'against this reference version. No generation endpoint is called.'})
    for name, rows in cases.items():
        folder = output / name / 'input'
        normalized = [{'qa_id': row['qa_id'], 'question': row['question'], 'answer': row['answer'],
                       'document_name': row['document_name'], 'page_number': row['page_number'],
                       'ground_truth_answer': row['reference'], 'error': row['generation_error'],
                       'abstained': row['abstained']} for row in rows]
        shared.write_json(folder / 'results.json', normalized)
        original = paths[name].parent / 'manifest.json'
        generation = json.loads(original.read_text(encoding='utf-8')) if original.exists() else {}
        shared.write_json(folder / 'manifest.json', {**generation, 'imported_condition': name,
            'original_answers_file': str(paths[name]), 'original_answers_sha256': signature['inputs'][name],
            'original_metadata_files': metadata[name],
            'references_sha256': signature['references_sha256'],
            'note': 'Normalized saved answers for rejudging; not a new MedGemma generation run.'})
    print(f'Validated {args.expected_cases} saved answers in each of four conditions: {output}', flush=True)
    if args.prepare_only:
        print('Offline preparation complete. Rerun the same command without --prepare-only when Qwen is available.')
        return 0
    results = {}
    factual_errors = False
    for name in CONDITIONS:
        folder = output / name
        print(f'\n=== {name}: task accuracy ===', flush=True)
        paper_judge.run(argparse.Namespace(run=folder / 'input', references=references,
            output=folder / 'accuracy', limit=None, prepare_only=False, judge_url=args.judge_url,
            judge_model=args.judge_model, judge_max_tokens=args.max_tokens, judge_timeout=args.timeout))
        judged = folder / 'accuracy' / 'paper_judged_results.json'
        rows = json.loads(judged.read_text(encoding='utf-8'))
        if any(row['llm_judge_status'] == 'judge_error' for row in rows):
            print('Judge errors remain. Restore Qwen and rerun the same batch; completed judgments are reused.')
            return 1
        print(f'\n=== {name}: factual precision ===', flush=True)
        paper_factual.run(argparse.Namespace(input=judged, references=references, output=folder / 'factual',
            judge_url=args.judge_url, judge_model=args.judge_model, max_tokens=args.max_tokens,
            timeout=args.timeout, limit=None, prepare_only=False))
        results[name] = folder / 'factual' / 'results.json'
        rows = json.loads(results[name].read_text(encoding='utf-8'))
        factual_errors |= any(row.get('factual_status') == 'error' for row in rows)
    if factual_errors:
        print('Factual-scoring errors remain. Rerun this batch to retry failed calls before exporting the comparison.')
        return 1
    summary = paper_overlap.run(argparse.Namespace(**results, references=references,
        output=output / 'comparison', expected_cases=args.expected_cases, fixture=False))
    print(f'Final table and appendix figure: {output / "comparison"}', flush=True)
    return int(any(s['generation_errors'] for s in summary['conditions'].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in CONDITIONS:
        parser.add_argument('--' + name.replace('_', '-'), required=True, type=Path,
                            help='Saved JSON/CSV answers, or a generation folder containing results.json')
    parser.add_argument('--references', type=Path,
                        default=Path('data/ground_truth/sop_reference_v2/sop_ground_truth_qa_v2.csv'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--judge-url', default=os.getenv('JUDGE_API_URL', 'http://ltgpu3:8010/v1/chat/completions'))
    parser.add_argument('--judge-model', default=os.getenv('JUDGE_MODEL', 'Qwen/Qwen3.6-27B'))
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--expected-cases', type=int, default=40)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.max_tokens < 1 or args.timeout <= 0 or args.expected_cases < 1:
        parser.error('Budgets, timeout and expected case count must be positive')
    try:
        raise SystemExit(run(args))
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.exit(1, f'Four-condition evaluation: {exc}\n')


if __name__ == '__main__':
    main()
