"""Apply the shared no-context LLM judge to saved paper evaluation answers.

Answers are never regenerated and source run files are never modified.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app_config import load_env_file

load_env_file()


JUDGE_SOURCE = Path(__file__).resolve().parents[1] / 'no context eval' / 'evaluate.py'


def load_shared_judge():
    """Reuse the upstream implementation, including its exact prompt and retries."""
    if not JUDGE_SOURCE.is_file():
        raise FileNotFoundError(f'Shared judge implementation not found: {JUDGE_SOURCE}')
    spec = importlib.util.spec_from_file_location('uke_shared_reference_judge', JUDGE_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def revise_references(rows, reference_path):
    from .ground_truth import load_ground_truth

    cases = load_ground_truth(reference_path)
    replacements = {case.qa_id: case for case in cases}
    if len(replacements) != len(cases):
        raise ValueError('Revised references must have unique QA IDs.')
    if set(replacements) != {row['qa_id'] for row in rows}:
        raise ValueError('Revised references must match the complete source QA ID set exactly.')
    revised = []
    for row in rows:
        case = replacements[row['qa_id']]
        for key in ('question', 'document_name', 'page_number'):
            if row.get(key) != getattr(case, key):
                raise ValueError(f'{case.qa_id}: revised references changed {key}; pairing refused.')
        revised.append({**row,
                        'original_ground_truth_answer': row['ground_truth_answer'],
                        'original_source_text': row.get('source_text', ''),
                        'ground_truth_answer': case.ground_truth_answer,
                        'source_text': case.source_text,
                        'reference_revision_notes': case.notes})
    return revised


def load_answers(run_folder, limit=None, references=None):
    path = Path(run_folder) / 'results.json'
    rows = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Source results.json must contain a non-empty list of cases.')
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Every source result must be an object.')
        qa_id = row.get('qa_id')
        if not isinstance(qa_id, str) or not qa_id or qa_id in seen:
            raise ValueError('Source results must have unique, non-empty QA IDs.')
        seen.add(qa_id)
        for key in ('question', 'ground_truth_answer'):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f'{qa_id}: missing {key}; no reference is invented.')
        if row.get('answer') is not None and not isinstance(row['answer'], str):
            raise ValueError(f'{qa_id}: answer must be text or null.')
    if references is not None:
        rows = revise_references(rows, references)
    rows = rows[:limit] if limit else rows
    answers = [
        {'question': row['question'],
         'medgemma answer': '' if row.get('error') else (row.get('answer') or ''),
         'ground truth answer': row['ground_truth_answer']}
        for row in rows
    ]
    return rows, answers


def run(args):
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive.')
    if args.judge_max_tokens < 1 or args.judge_timeout <= 0:
        raise ValueError('Judge token budget and timeout must be positive.')
    references = getattr(args, 'references', None)
    if references is not None and args.output is None:
        raise ValueError('Revised references require an explicit new --output directory.')
    source = Path(args.run).resolve()
    output = Path(args.output).resolve() if args.output else source / 'llm_judge'
    shared = load_shared_judge()
    rows, answers = load_answers(source, args.limit, references)
    source_manifest_path = source / 'manifest.json'
    source_manifest = (json.loads(source_manifest_path.read_text(encoding='utf-8'))
                       if source_manifest_path.exists() else {})
    signature = {
        'results_sha256': digest(source / 'results.json'),
        'source_manifest_sha256': digest(source_manifest_path) if source_manifest_path.exists() else None,
        'case_ids': [row['qa_id'] for row in rows],
        'shared_implementation_sha256': digest(JUDGE_SOURCE),
        'judge_prompt_sha256': hashlib.sha256(shared.JUDGE_PROMPT.encode()).hexdigest(),
        'judge_url': args.judge_url,
        'judge_model': args.judge_model,
        'temperature': 0.0,
        'judge_max_tokens': args.judge_max_tokens,
        'judge_timeout': args.judge_timeout,
    }
    if references is not None:
        signature['reference_revision_sha256'] = digest(references)
    manifest_path = output / 'paper_judge_manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous['signature'] != signature:
            raise ValueError('Inputs, judge code or settings changed; use a new --output directory.')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('Output is not empty and has no matching manifest; use a new directory.')
    output.mkdir(parents=True, exist_ok=True)
    shared.write_json(manifest_path, {
        'signature': signature,
        'source_run': str(source),
        'source_mode': source_manifest.get('mode'),
        'source_documents': source_manifest.get('corpus_documents'),
        'source_generation_protocol': source_manifest.get('generation_protocol'),
        'judge_prompt': shared.JUDGE_PROMPT,
        'prepared_only': args.prepare_only,
        'reference_revision': {'file': str(Path(references).resolve()),
                               'sha256': digest(references),
                               'note': 'Post-hoc reference revision; original references are retained '
                                       'in enriched results. No clinical approval is implied.'}
                              if references is not None else None,
        'note': 'Same binary reference-based judge as the no-context experiment. '
                'No answer regeneration, citation fallback, or changes to source scores. '
                'A score of 1 is model-judged agreement with the supplied reference, not clinical validation.',
    })
    answers_path = output / 'answers.csv'
    judgments_path = output / 'judgments_binary.csv'
    shared.write_csv(answers_path, answers, shared.ANSWER_FIELDS)
    shared.write_json(output / 'case_mapping.json', [
        {'row_number': index + 1, 'qa_id': row['qa_id'],
         'generation_error': row.get('error') or '',
         'abstained': row.get('abstained')}
        for index, row in enumerate(rows)
    ])
    print(f'Judge output: {output}', flush=True)
    print(f'Prepared {len(rows)} saved answers; no generation calls.', flush=True)
    if args.prepare_only:
        return 0
    failed = shared.judge(argparse.Namespace(
        answers=answers_path, judgments=judgments_path,
        judge_url=args.judge_url, judge_model=args.judge_model,
        judge_max_tokens=args.judge_max_tokens, judge_timeout=args.judge_timeout,
    ))
    with judgments_path.open(encoding='utf-8-sig', newline='') as stream:
        judgments = list(csv.DictReader(stream))
    if len(judgments) != len(rows):
        raise ValueError('Judge output row count does not match the saved answers.')
    enriched = []
    for row, answer, judgment in zip(rows, answers, judgments):
        if any(judgment[key] != answer[key] for key in shared.ANSWER_FIELDS):
            raise ValueError(f'Judge row does not match source case {row["qa_id"]}.')
        status = judgment['status']
        score = int(judgment['score']) if status == 'graded' else None
        if status == 'graded' and score not in (0, 1):
            raise ValueError('Invalid binary score in judge output.')
        enriched.append({**row, 'llm_judge_score': score, 'llm_judge_status': status,
                         'llm_judge_reason': judgment['reason'],
                         'llm_judge_reference_issue': judgment.get('reference_issue', '')})
    shared.write_json(output / 'paper_judged_results.json', enriched)
    fields = list(dict.fromkeys(key for row in enriched for key in row))
    shared.write_csv(output / 'paper_judged_results.csv', [
        {key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
         for key, value in row.items()} for row in enriched
    ], fields)
    print('Saved paper_judged_results.csv/json; source evaluation files are unchanged.', flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Completed paper run containing results.json.')
    parser.add_argument('--references', type=Path,
                        help='Optional versioned .csv/.xlsx references. Must match all source IDs, '
                             'questions, documents and pages. Requires a new --output directory.')
    parser.add_argument('--output', type=Path, help='Default: a new llm_judge subfolder of the source run.')
    parser.add_argument('--judge-url', default=os.getenv('JUDGE_API_URL', 'http://127.0.0.1:8010/v1/chat/completions'))
    parser.add_argument('--judge-model', default=os.getenv('JUDGE_MODEL', 'Qwen/Qwen3.6-27B'))
    parser.add_argument('--judge-max-tokens', type=int, default=2048)
    parser.add_argument('--judge-timeout', type=float, default=300)
    parser.add_argument('--limit', type=int, help='Pilot only; omit for judging every saved question.')
    parser.add_argument('--prepare-only', action='store_true', help='Export inputs without calling a model.')
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f'Paper judge: {exc}\n')


if __name__ == '__main__':
    main()
