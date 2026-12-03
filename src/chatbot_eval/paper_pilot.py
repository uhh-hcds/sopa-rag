"""Run the paper comparison on a declared single-document pilot corpus."""

import argparse
from contextlib import closing
from datetime import datetime
from pathlib import Path
import shutil
import sqlite3

from .ground_truth import load_ground_truth
from .paper_compare import compare
from .paper_context import load_documents
from .paper_runner import run


def snapshot_document(source, target, document):
    """Copy only eligible rows for this document; do not reuse existing indexes."""
    with closing(sqlite3.connect(target, uri=True)) as conn, conn:
        conn.execute('ATTACH DATABASE ? AS source', (Path(source).resolve().as_uri() + '?mode=ro',))
        conn.execute('CREATE TABLE ai_annotations AS SELECT * FROM source.rag_export_ready WHERE filename = ?',
                     (document,))
        if not conn.execute('SELECT 1 FROM ai_annotations LIMIT 1').fetchone():
            raise ValueError(f'No eligible annotations for {document}')
        conn.execute('CREATE VIEW rag_export_ready AS SELECT * FROM ai_annotations')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ground-truth', required=True)
    parser.add_argument('--docling-json', required=True)
    parser.add_argument('--db', default='uke_database.db')
    parser.add_argument('--output', default='outputs/paper_evaluation')
    parser.add_argument('--api-url', default='http://127.0.0.1:18001/v1/chat/completions')
    parser.add_argument('--model', default='medgemma-4b')
    parser.add_argument('--max-tokens', type=int, default=0)
    parser.add_argument('--json-mode', choices=('schema', 'prompt'), default='schema')
    cli = parser.parse_args()
    cases = load_ground_truth(cli.ground_truth)
    docs = {case.document_name for case in cases}
    if len(cases) != 5 or len(docs) != 1:
        parser.error('The pilot needs exactly five questions from one document.')
    document = docs.pop()
    folder = Path(cli.output) / datetime.now().strftime('pilot_%Y%m%d_%H%M%S_%f')
    documents = folder / 'docling'
    documents.mkdir(parents=True)
    shutil.copy(cli.docling_json, documents)
    _, manifest = load_documents(documents)
    if [entry['document'] for entry in manifest] != [document]:
        parser.error('The Docling document must match the pilot questions.')
    db = folder / 'rag_snapshot.db'
    snapshot_document(cli.db, db, document)
    common = dict(ground_truth=cli.ground_truth, db=str(db), documents=str(documents),
                  output=str(folder), api_url=cli.api_url, model=cli.model,
                  limit=None, prepare_only=False, top_k=10, context_chars=10000,
                  max_tokens=cli.max_tokens, json_mode=cli.json_mode,
                  temperature=0, timeout=180, overflow='error')
    baseline = run(argparse.Namespace(mode='baseline', **common))
    rag = run(argparse.Namespace(mode='rag', **common))
    compare(baseline, rag, folder / 'comparison')
    print(f'Pilot: {folder}', flush=True)


if __name__ == '__main__':
    main()
