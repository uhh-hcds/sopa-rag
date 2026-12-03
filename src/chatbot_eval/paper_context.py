"""Deterministic document context for the paper's non-annotation baseline."""

import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_documents(folder):
    """Read Docling page blobs; pageNumber is zero-based in this export."""
    sources, manifest = [], []
    for path in sorted(Path(folder).glob('*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or not isinstance(data.get('pages'), list):
            raise ValueError(f'Not a Docling page export: {path}')
        document = data.get('doc_id') or path.with_suffix('.pdf').name
        pages = []
        images = 0
        for page in data['pages']:
            number = int(page['pageNumber']) + 1
            values = []
            for blob in page.get('blobs', []):
                if blob.get('type') in ('picture', 'image'):
                    images += 1
                    continue
                value = blob.get('value')
                if isinstance(value, str) and value.strip():
                    values.append(value.strip())
            text = '\n'.join(values)
            if text:
                pages.append(number)
                sources.append({'document_name': document, 'page': number,
                                'text': text, 'annotation_id': None})
        manifest.append({'file': str(path), 'sha256': digest(path),
                         'document': document, 'pages': pages,
                         'image_blobs_excluded': images})
    if not sources:
        raise ValueError(f'No textual Docling pages found in {folder}')
    return sources, manifest


def pack_sources(sources, budget):
    """Cover every character in stable page order, without question-based selection."""
    if budget < 500:
        raise ValueError('Context character budget must be at least 500')
    windows, current, used = [], [], 0
    for source in sources:
        # Bounded segments retain the same physical page citation.
        header_size = len(json.dumps({**source, 'text': ''}, ensure_ascii=False)) + 30
        size = budget - header_size
        if size < 100:
            raise ValueError('Source metadata exceeds the context budget')
        text = source['text']
        for start in range(0, len(text), size):
            part = {**source, 'text': text[start:start + size]}
            cost = len(json.dumps(part, ensure_ascii=False)) + 2
            if cost > budget:
                # JSON escaping can expand newlines. Split using serialized size.
                midpoint = max(1, len(part['text']) // 2)
                smaller = [{**part, 'text': part['text'][:midpoint]},
                           {**part, 'text': part['text'][midpoint:]}]
                nested = pack_sources(smaller, budget)
                if current:
                    windows.append(current)
                    current, used = [], 0
                windows.extend(nested)
                continue
            if current and used + cost > budget:
                windows.append(current)
                current, used = [], 0
            current.append(part)
            used += cost
    if current:
        windows.append(current)
    return windows
