"""Align saved answers with one frozen reference dataset, never by row position."""

import csv
import json
import math
from pathlib import Path
import re

from .ground_truth import load_ground_truth
from .paper_judge import load_shared_judge


def read_rows(path):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))
    values = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(values, list):
        raise ValueError('Expected a JSON list of saved cases')
    return values


def binary_score(value):
    if type(value) not in (int, str) or value not in (0, 1, '0', '1'):
        raise ValueError('A graded accuracy score must be 0 or 1')
    return int(value)


def load_cases(path, references, *, reuse_scores=True):
    """Require stable case identities; drop prior scores only for explicit rejudging."""
    reference_cases = load_ground_truth(references)
    refs = {case.qa_id: case for case in reference_cases}
    if not refs or len(refs) != len(reference_cases):
        raise ValueError('References need a nonempty unique QA-ID set')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', qa_id) for qa_id in refs):
        raise ValueError('QA IDs must be safe alphanumeric identifiers')
    by_question = {}
    for case in reference_cases:
        by_question.setdefault(case.question, []).append(case.qa_id)
    result = {}
    for row in read_rows(path):
        if not isinstance(row, dict):
            raise ValueError('Every saved case must be an object')
        question = row.get('question', '')
        if not isinstance(question, str):
            raise ValueError('Saved question must be text')
        question = question.strip()
        qa_id = row.get('qa_id')
        if not qa_id:
            matches = by_question.get(question, [])
            if len(matches) != 1:
                raise ValueError('CSV question is missing or ambiguous; supply stable QA IDs')
            qa_id = matches[0]
        if qa_id not in refs or qa_id in result:
            raise ValueError(f'Unexpected or duplicate QA ID: {qa_id}')
        ref = refs[qa_id]
        if question != ref.question:
            raise ValueError(f'{qa_id}: question changed; do not reuse its saved answer')
        for key in ('document_name', 'page_number'):
            value = row.get(key)
            if key == 'page_number' and value is not None and value != '':
                value = int(value)
            if key in row and value != getattr(ref, key):
                raise ValueError(f'{qa_id}: source identity changed: {key}')
        answer = row.get('answer', row.get('medgemma answer', ''))
        if answer is None:
            answer = ''
        if not isinstance(answer, str):
            raise ValueError(f'{qa_id}: answer must be text')
        source_status = row.get('accuracy_status', row.get('llm_judge_status', row.get('status', 'pending')))
        if source_status not in ('pending', 'graded', 'generation_error', 'judge_error'):
            raise ValueError(f'{qa_id}: unknown accuracy status')
        status = source_status if reuse_scores else 'pending'
        value = row.get('accuracy_score', row.get('llm_judge_score', row.get('score')))
        score = binary_score(value) if status == 'graded' else None
        old_ref = row.get('reference', row.get('ground_truth_answer', row.get('ground truth answer', '')))
        if reuse_scores and (status != 'pending' or row.get('factual_status') in ('scored', 'no_claims')) and old_ref != ref.ground_truth_answer:
            raise ValueError(f'{qa_id}: judged reference differs; re-judge with the frozen references first')
        error = row.get('generation_error', row.get('error', '')) or ''
        if source_status == 'generation_error' or not answer.strip():
            error = error or 'No usable generated answer'
        if error and status == 'graded':
            raise ValueError(f'{qa_id}: cannot grade a generation failure')
        if error:
            status = 'generation_error'
        abstained = row.get('abstained')
        if isinstance(abstained, str):
            abstained = {'true': True, 'false': False}.get(abstained.lower())
        result[qa_id] = {
            'qa_id': qa_id, 'question': ref.question, 'document_name': ref.document_name,
            'page_number': ref.page_number, 'answer': answer, 'reference': ref.ground_truth_answer,
            'accuracy_status': status, 'accuracy_score': score,
            'accuracy_reason': row.get('accuracy_reason', row.get('llm_judge_reason', row.get('reason', ''))) if reuse_scores else '',
            'generation_error': error, 'abstained': abstained,
        }
        for key in ('factual_precision', 'factual_status', 'factual_error', 'claims_total', 'claims_supported'):
            if reuse_scores and key in row:
                result[qa_id][key] = row[key]
    if set(result) != set(refs):
        raise ValueError('Saved cases must match the complete reference QA-ID set exactly')
    return [result[case.qa_id] for case in reference_cases]


def judge_protocol(path):
    path = Path(path)
    manifest = path.parent / 'paper_judge_manifest.json'
    if manifest.exists():
        sig = json.loads(manifest.read_text(encoding='utf-8'))['signature']
        return {'model': sig['judge_model'], 'prompt_sha256': sig['judge_prompt_sha256'],
                'temperature': sig['temperature'], 'max_tokens': sig['judge_max_tokens'],
                'thinking': False, 'timeout': sig['judge_timeout']}
    manifest = path.parent / 'metrics_manifest.json'
    if manifest.exists():
        return json.loads(manifest.read_text(encoding='utf-8')).get('binary_judge_protocol')
    checkpoint = path.with_suffix('.run.json')
    if checkpoint.exists():
        sig = json.loads(checkpoint.read_text(encoding='utf-8'))['signature']
        if sig.get('stage') == 'judge':
            import hashlib
            cfg = sig['settings']
            return {'model': cfg['model'], 'prompt_sha256': hashlib.sha256(sig['prompt'].encode()).hexdigest(),
                    'temperature': cfg['temperature'], 'max_tokens': cfg['max_tokens'],
                    'thinking': cfg['qwen_thinking'], 'timeout': cfg['timeout']}
    return None


def valid_precision(row):
    if row.get('factual_status') not in ('scored', 'no_claims'):
        return None
    value = row.get('factual_precision')
    if type(value) is bool:
        raise ValueError('Factual precision cannot be boolean')
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('Scored factual precision must be numeric') from exc
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Factual precision must be finite and in [0,1]')
    return value


def summarize(rows):
    scored = [r for r in rows if r['accuracy_status'] == 'graded']
    positives = sum(r['accuracy_score'] for r in scored)
    factual = [v for r in rows if (v := valid_precision(r)) is not None]
    return {'cases': len(rows), 'accuracy': {
                'value': positives / len(scored) if scored else None,
                'positive': positives, 'negative': len(scored) - positives, 'graded': len(scored),
                'coverage': len(scored) / len(rows) if rows else 0},
            'factual_precision': {'value': sum(factual) / len(factual) if factual else None,
                                  'scored': len(factual), 'aggregation': 'macro mean over scored questions'},
            'generation_errors': sum(bool(r['generation_error']) for r in rows),
            'judge_errors': sum(r['accuracy_status'] == 'judge_error' for r in rows),
            'factual_errors': sum(r.get('factual_status') == 'error' for r in rows),
            'abstentions': sum(r['abstained'] is True for r in rows),
            'note': 'Accuracy is the shared binary LLM judge, not Ragas AnswerAccuracy or clinical validation. '
                    'Missing/operational-error scores are not fabricated as zero.'}


def write_csv(path, rows):
    shared = load_shared_judge()
    fields = list(dict.fromkeys(key for row in rows for key in row))
    shared.write_csv(Path(path), [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                                  for k, v in row.items()} for row in rows], fields)
