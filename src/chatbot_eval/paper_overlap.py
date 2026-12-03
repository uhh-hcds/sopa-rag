"""Compare matched question outcomes and export a compact paper table and Venn."""

import argparse
from itertools import combinations
import json
from pathlib import Path

from .paper_judge import digest, load_shared_judge
from .paper_metric_inputs import judge_protocol, load_cases, summarize, valid_precision, write_csv

MAIN = ('docling', 'ai_annotations', 'reviewed_annotations')
LABELS = {'docling': 'Docling', 'ai_annotations': 'AI annotations',
          'reviewed_annotations': 'Reviewed annotations', 'no_context': 'No context'}


def compare_cases(conditions):
    names = list(conditions)
    ids = [row['qa_id'] for row in conditions[names[0]]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Cases must have unique nonempty IDs')
    mappings = {name: {row['qa_id']: row for row in rows} for name, rows in conditions.items()}
    for name, rows in conditions.items():
        if len(mappings[name]) != len(rows) or set(mappings[name]) != set(ids):
            raise ValueError('All conditions must use the exact same QA-ID set')
    paired = []
    for qa_id in ids:
        first = mappings[names[0]][qa_id]
        record = {'qa_id': qa_id, 'question': first['question'], 'reference': first['reference']}
        for name in names:
            row = mappings[name][qa_id]
            if row['question'] != first['question'] or row['reference'] != first['reference']:
                raise ValueError(f'{qa_id}: question/reference mismatch')
            for key in ('accuracy_score', 'accuracy_status', 'accuracy_reason', 'answer',
                        'generation_error', 'abstained', 'factual_precision', 'factual_status', 'factual_error'):
                record[f'{name}_{key}'] = row.get(key)
        paired.append(record)
    pairwise = {}
    for left, right in combinations(names, 2):
        eligible = [q for q in ids if all(mappings[n][q]['accuracy_status'] == 'graded' for n in (left, right))]
        positive_left = {q for q in eligible if mappings[left][q]['accuracy_score'] == 1}
        positive_right = {q for q in eligible if mappings[right][q]['accuracy_score'] == 1}
        pairwise[f'{left}__{right}'] = {
            'jointly_graded': len(eligible), 'excluded_ids': sorted(set(ids) - set(eligible)),
            'both_positive': sorted(positive_left & positive_right),
            'left_only_positive': sorted(positive_left - positive_right),
            'right_only_positive': sorted(positive_right - positive_left),
            'both_negative': sorted(set(eligible) - positive_left - positive_right),
            'left_positives_subset_of_right': positive_left <= positive_right,
            'right_positives_subset_of_left': positive_right <= positive_left}
    eligible = [q for q in ids if all(mappings[n][q]['accuracy_status'] == 'graded' for n in MAIN)]
    regions = {key: [] for key in ('100', '010', '110', '001', '101', '011', '111', '000')}
    for qa_id in eligible:
        key = ''.join(str(mappings[n][qa_id]['accuracy_score']) for n in MAIN)
        regions[key].append(qa_id)
    return {'cases': len(ids), 'conditions': {n: summarize(rows) for n, rows in conditions.items()},
            'pairwise': pairwise, 'venn': {
                'condition_order': list(MAIN), 'jointly_graded': len(eligible),
                'excluded_ids': sorted(set(ids) - set(eligible)),
                'regions': regions, 'region_counts': {k: len(v) for k, v in regions.items()},
                'note': 'Only jointly graded cases enter this diagram. Missing scores are not incorrect answers.'}}, paired


def plot_venn(summary, output, fixture=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib_venn import venn3

    venn = summary['venn']
    if not venn['jointly_graded']:
        return
    counts = venn['region_counts']
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    fig.subplots_adjust(top=0.79, bottom=0.24, left=0.06, right=0.94)
    # Fixed layout: labels, not areas, encode counts, including zero-count regions.
    drawing = venn3(subsets=(1, 1, 1, 1, 1, 1, 1),
                    set_labels=('Docling', 'AI annotations', 'Reviewed annotations'), ax=ax,
                    set_colors=('#2878A0', '#38966F', '#D8903A'), alpha=0.30)
    for region in ('100', '010', '110', '001', '101', '011', '111'):
        drawing.get_label_by_id(region).set_text(str(counts[region]))
        drawing.get_label_by_id(region).set_fontsize(10)
    for label in drawing.set_labels:
        label.set_fontsize(10)
    fig.text(0.5, 0.92, f'Overlap of positive judgments\n{venn["jointly_graded"]} jointly graded questions',
             ha='center', va='top', fontsize=12)
    fig.text(0.5, 0.10, f'No positive judgment: {counts["000"]}  |  Excluded: {len(venn["excluded_ids"])}',
             ha='center', fontsize=9)
    fig.text(0.5, 0.025, 'Schematic: circle areas are not proportional to counts.', ha='center', fontsize=8)
    if fixture:
        fig.text(0.5, 0.99, 'SOFTWARE FIXTURE - NOT EXPERIMENTAL RESULTS', ha='center', va='top', color='#A02020', fontsize=9)
    elif summary.get('protocol_warnings'):
        fig.text(0.5, 0.99, 'Protocol metadata incomplete: descriptive comparison only', ha='center', va='top', fontsize=8)
    fig.savefig(output / 'overlap.pdf', bbox_inches='tight')
    fig.savefig(output / 'overlap.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


def verify_protocols(paths):
    protocols = {name: judge_protocol(path) for name, path in paths.items()}
    known = [value for value in protocols.values() if value is not None]
    if any(value != known[0] for value in known[1:]):
        raise ValueError('Binary judge model, prompt or settings differ across supplied runs')
    warnings = [f'{name}: binary judge protocol unavailable; comparability not fully verified'
                for name, value in protocols.items() if value is None]
    factual = {}
    for name, path in paths.items():
        manifest_path = Path(path).parent / 'metrics_manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            factual[name] = {'config': manifest['signature']['config'],
                             'implementation': manifest.get('ragas_implementation')}
        else:
            factual[name] = None
    available = [v for v in factual.values() if v is not None]
    if any(value != available[0] for value in available[1:]):
        raise ValueError('Ragas configurations or installed implementations differ across supplied runs')
    return protocols, factual, warnings


def run(args):
    paths = {name: Path(getattr(args, name)).resolve() for name in MAIN}
    if getattr(args, 'no_context', None):
        paths['no_context'] = Path(args.no_context).resolve()
    refs, output = Path(args.references).resolve(), Path(args.output).resolve()
    conditions = {name: load_cases(path, refs) for name, path in paths.items()}
    summary, paired = compare_cases(conditions)
    if summary['cases'] != args.expected_cases:
        raise ValueError(f'Expected {args.expected_cases} questions, found {summary["cases"]}')
    protocols, factual, warnings = verify_protocols(paths)
    for name, rows in conditions.items():
        if any(valid_precision(row) is not None for row in rows) and factual[name] is None:
            warnings.append(f'{name}: factual scores have no Ragas provenance manifest')
    summary['protocol_warnings'] = warnings
    signature = {'references_sha256': digest(refs), 'inputs': {n: digest(p) for n, p in paths.items()},
                 'comparison_code_sha256': digest(__file__), 'binary_protocols': protocols,
                 'factual_protocols': factual, 'software_fixture': args.fixture}
    marker = output / 'comparison_manifest.json'
    if marker.exists():
        if json.loads(marker.read_text(encoding='utf-8'))['signature'] != signature:
            raise ValueError('Comparison inputs changed; use a new output directory')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('Comparison output is not empty')
    output.mkdir(parents=True, exist_ok=True)
    shared = load_shared_judge()
    shared.write_json(marker, {'signature': signature, 'warnings': warnings})
    shared.write_json(output / 'comparison.json', summary)
    write_csv(output / 'paired_cases.csv', paired)
    metrics = []
    for name, values in summary['conditions'].items():
        metrics.append({'condition': name, 'accuracy': values['accuracy']['value'],
                        'accuracy_graded': values['accuracy']['graded'], 'total': values['cases'],
                        'positive': values['accuracy']['positive'],
                        'factual_precision': values['factual_precision']['value'],
                        'factual_scored': values['factual_precision']['scored'],
                        'generation_errors': values['generation_errors'], 'judge_errors': values['judge_errors'],
                        'factual_errors': values['factual_errors'], 'abstentions': values['abstentions']})
    write_csv(output / 'metrics.csv', metrics)
    headings = ['Metric'] + [LABELS[n] for n in paths]
    tex_headings = {'docling': 'Docling', 'ai_annotations': '\\shortstack{AI\\\\annotations}',
                    'reviewed_annotations': '\\shortstack{Reviewed\\\\annotations}',
                    'no_context': '\\shortstack{No\\\\context}'}
    latex = ['\\begin{table}[t]', '\\centering', '\\small', '\\setlength{\\tabcolsep}{3pt}',
             '\\begin{tabularx}{\\columnwidth}{@{}X' + 'r' * len(paths) + '@{}}', '\\toprule',
             'Metric & ' + ' & '.join(tex_headings[n] for n in paths) + ' \\\\', '\\midrule']
    lines = ['# Matched QA evaluation', '',
             'SOFTWARE FIXTURE - NOT EXPERIMENTAL RESULTS' if args.fixture else 'Two primary answer-content metrics.', '',
             'Accuracy is the shared binary LLM judge, not the official Ragas AnswerAccuracy metric. '
             'Factual precision uses Ragas FactualCorrectness in precision mode. '
             'Neither is independent clinical validation. Missing scores remain missing.', '',
             '| ' + ' | '.join(headings) + ' |', '|---|' + '---|' * len(paths)]
    for title, section in [('Accuracy', 'accuracy'), ('Factual precision', 'factual_precision')]:
        cells, tex_cells = [], []
        for name in paths:
            item = summary['conditions'][name][section]
            n = item.get('graded', item.get('scored'))
            cells.append(f'{item["value"]:.3f} ({n}/{summary["cases"]} scored)' if item['value'] is not None else 'Not scored')
            tex_cells.append(f'{item["value"]:.3f}' if item['value'] is not None else '--')
        lines.append('| ' + ' | '.join([title] + cells) + ' |')
        latex.append(title + ' & ' + ' & '.join(tex_cells) + ' \\\\')
    coverage = '; '.join(f'{LABELS[n]}: accuracy {s["accuracy"]["graded"]}/{s["cases"]}, '
                         f'factual precision {s["factual_precision"]["scored"]}/{s["cases"]}'
                         for n, s in summary['conditions'].items())
    latex += ['\\bottomrule', '\\end{tabularx}', '\\caption{LLM-judged task accuracy and factual precision '
              '(macro means, 0--1). Scored cases: ' + coverage + '. Operational failures remain unscored. '
              + ('Software fixture only. ' if args.fixture else '')
              + ('Protocol verification incomplete; see the comparison report. ' if warnings else '') + '}', '\\end{table}']
    (output / 'metrics_table.tex').write_text('\n'.join(latex) + '\n', encoding='utf-8')
    lines += ['', '## Pairwise positive judgments']
    for name, item in summary['pairwise'].items():
        lines += ['', f'### {name}', f'Jointly graded: {item["jointly_graded"]}. '
                  f'Both positive: {len(item["both_positive"])}; left only: {len(item["left_only_positive"])}; '
                  f'right only: {len(item["right_only_positive"])}; both negative: {len(item["both_negative"])}.',
                  'Left-only IDs: ' + ', '.join(item['left_only_positive']),
                  'Right-only IDs: ' + ', '.join(item['right_only_positive'])]
    lines += ['', '## Protocol checks', *(warnings or ['Available judge protocols match.']), '',
              'The Venn includes only cases graded in all three context conditions; '
              'no-context is optional and appears in the metric table and pairwise comparisons, not the three-set figure. '
              'Circle areas are schematic. IDs and full answers are in paired_cases.csv, not the paper table. '
              'Different source representations and generation settings still require methodological review.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    plot_venn(summary, output, fixture=args.fixture)
    print(f'Compared {summary["cases"]} cases: {output}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docling', required=True, type=Path)
    parser.add_argument('--ai-annotations', required=True, type=Path)
    parser.add_argument('--reviewed-annotations', required=True, type=Path)
    parser.add_argument('--no-context', type=Path)
    parser.add_argument('--references', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--expected-cases', type=int, default=40)
    parser.add_argument('--fixture', action='store_true', help='Watermark demonstration/software-test figures')
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(1, f'Paper comparison: {exc}\n')


if __name__ == '__main__':
    main()
