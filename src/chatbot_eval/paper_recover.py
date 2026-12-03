"""Recover one narrowly defined JSON-format failure in a separate saved run."""

import argparse
import copy
from dataclasses import fields
import hashlib
import json
from pathlib import Path

from .ground_truth import GroundTruthCase
from .paper_model import parse_response
from .paper_runner import score, write_outputs


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recover_extra_quote(raw):
    try:
        parse_response(raw)
    except json.JSONDecodeError as exc:
        text, pos = exc.doc, exc.pos
        following = text[pos + 1:].lstrip()
        if (exc.msg != "Expecting ',' delimiter" or pos < 1
                or text[pos - 1:pos + 1] != '""'
                or not following or following[0] not in '}]'):
            raise ValueError('Not the supported single extra closing-quote error') from exc
        repaired = text[:pos] + text[pos + 1:]
        parsed = parse_response(repaired)
        return parsed, {'operation': 'delete_one_extra_closing_quote',
                        'offset_in_unfenced_json': pos, 'deleted_character': '"',
                        'unfenced_original': text, 'repaired_json': repaired}
    raise ValueError('JSON is already valid; no supported recovery is needed')


def recover(run, output, qa_id):
    source, output = Path(run).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError('Recovery output must be a separate sibling directory, not inside the original run')
    if output.exists():
        raise ValueError('Recovery output already exists; choose a new directory')
    results_path = source / 'results.json'
    before = sha256(results_path)
    rows = json.loads(results_path.read_text(encoding='utf-8'))
    ids = [row['qa_id'] for row in rows]
    if len(ids) != len(set(ids)) or ids.count(qa_id) != 1:
        raise ValueError('Source must contain unique QA IDs and exactly one requested case')
    index = ids.index(qa_id)
    original = rows[index]
    if not original.get('error') or original.get('answer'):
        raise ValueError('Only an errored case without a saved answer may be recovered')
    case_dir = source / f'case_{index + 1:04d}'
    calls_path, context_path = case_dir / 'calls.json', case_dir / 'context.json'
    calls = json.loads(calls_path.read_text(encoding='utf-8'))
    if not calls:
        raise ValueError('No saved calls')
    last = calls[-1]
    if last.get('stage') != 'synthesis' or last.get('finish_reason') != 'stop':
        raise ValueError('Only completed final synthesis may be recovered; truncated output is refused')
    if not last.get('parse_error') or last['parse_error'] not in original['error']:
        raise ValueError('Saved parse error does not match the source case error')
    parsed, patch = recover_extra_quote(last['raw_response'])
    sources = json.loads(context_path.read_text(encoding='utf-8'))
    case = GroundTruthCase(**{field.name: original[field.name] for field in fields(GroundTruthCase)})
    revised = copy.deepcopy(rows)
    revised[index] = {**original, 'answer': parsed['answer'], 'abstained': parsed['abstained'],
                      'error': '', **score(case, parsed, sources, original['mode'], '')}
    manifest_path = source / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    audit = {'kind': 'offline_format_recovery', 'qa_id': qa_id, 'source_run': str(source),
             'source_results_sha256': before, 'source_manifest_sha256': sha256(manifest_path),
             'calls_sha256': sha256(calls_path), 'context_sha256': sha256(context_path),
             'original_case': original, 'recovered_case': revised[index], 'repair': patch,
             'original_raw_response': last['raw_response'],
             'note': 'No model requests, no semantic answer edits and no new judge scores. '
                     'Original outputs are unchanged. Citation diagnostics are recalculated '
                     'for the recovered case using the original initial source context. '
                     'Recovery does not establish answer correctness.'}
    manifest = {**manifest, 'postprocessing': audit}
    output.mkdir(parents=True)
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (output / 'recovery_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    write_outputs(output, revised, manifest)
    if sha256(results_path) != before:
        raise RuntimeError('Original source changed during recovery')
    print(f'Recovered {qa_id} without model calls: {output}')
    print('Original run unchanged. The recovered answer still requires content assessment.')
    return revised


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--qa-id', default='PDF_GT_QA_0013')
    args = parser.parse_args()
    try:
        recover(args.run, args.output, args.qa_id)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Format recovery: {exc}\n')


if __name__ == '__main__':
    main()
