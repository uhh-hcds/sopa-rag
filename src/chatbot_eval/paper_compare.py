"""Pair paper runs by question and export transparent comparisons."""

import argparse
import csv
import json
from pathlib import Path
from .paper_runner import MANUAL, SOURCE_METRICS, save_json


def compare(baseline, rag, output):
    folders = [Path(baseline), Path(rag)]
    manifests = [json.loads((f / 'manifest.json').read_text(encoding='utf-8')) for f in folders]
    if [m['mode'] for m in manifests] != ['baseline', 'rag']:
        raise ValueError('Supply baseline first and rag second')
    for key in ('ground_truth_sha256', 'prompt_sha256'):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f'Runs differ in {key}; comparison refused')
    if all('corpus_documents' in m for m in manifests):
        if manifests[0]['corpus_documents'] != manifests[1]['corpus_documents']:
            raise ValueError('Runs use different source documents; comparison refused')
    for key in ('model', 'temperature', 'max_tokens', 'json_mode', 'evidence_max_tokens', 'consolidation_top_k'):
        if manifests[0]['config'][key] != manifests[1]['config'][key]:
            raise ValueError(f'Model settings differ: {key}')
    for key in ('context_chars', 'overflow'):
        if manifests[0]['arguments'][key] != manifests[1]['arguments'][key]:
            raise ValueError(f'Context protocols differ: {key}')
    rows = []
    for folder in folders:
        with (folder / 'results.csv').open(encoding='utf-8-sig', newline='') as stream:
            values = list(csv.DictReader(stream))
        mapping = {r['qa_id']: r for r in values}
        if len(mapping) != len(values):
            raise ValueError('Duplicate QA IDs')
        rows.append(mapping)
    if not rows[0] or rows[0].keys() != rows[1].keys():
        raise ValueError('Runs must contain the same non-empty QA ID set')
    paired = []
    aggregates = {}
    for qa_id, base in rows[0].items():
        other = rows[1][qa_id]
        if base['question'] != other['question']:
            raise ValueError(f'Question changed: {qa_id}')
        row = {'qa_id': qa_id, 'question': base['question']}
        for name, value in [('baseline', base), ('rag', other)]:
            for key in ('answer', 'error', 'abstained', 'selection_has_invalid_ids',
                        'selection_warnings', *SOURCE_METRICS, *MANUAL):
                row[f'{name}_{key}'] = value.get(key, '')
        paired.append(row)
    for key in (*SOURCE_METRICS, *MANUAL[:-1]):
        pairs = []
        for row in paired:
            b, r = row[f'baseline_{key}'], row[f'rag_{key}']
            for value in (b, r):
                if value != '' and not 0 <= float(value) <= 1:
                    raise ValueError(f'{key} must be blank or in [0,1]')
            if b != '' and r != '':
                pairs.append((float(b), float(r)))
        aggregates[key] = {'reviewed_pairs': len(pairs),
                           'baseline_mean': sum(b for b, _ in pairs) / len(pairs) if pairs else None,
                           'rag_mean': sum(r for _, r in pairs) / len(pairs) if pairs else None,
                           'mean_paired_delta': sum(r-b for b, r in pairs) / len(pairs) if pairs else None}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'paired_results.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    save_json(output / 'comparison.json', {'cases': len(paired),
                                          'automatic_metrics': {k: aggregates[k] for k in SOURCE_METRICS},
                                          'manual_metrics': {k: aggregates[k] for k in MANUAL[:-1]},
                                          'runs': [str(f) for f in folders]})
    (output / 'comparison.md').write_text(
        '# Paired paper evaluation\n\nSame questions and generation settings. '
        'Positive deltas favour RAG. Manual hallucination check uses 1 = no unsupported claims.\n\n'
        + json.dumps(aggregates, indent=2), encoding='utf-8')
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--rag', required=True)
    parser.add_argument('--output', default='outputs/paper_evaluation/comparison')
    args = parser.parse_args()
    compare(args.baseline, args.rag, args.output)


if __name__ == '__main__':
    main()
