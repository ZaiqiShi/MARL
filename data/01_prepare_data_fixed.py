"""Stage 01 | Dataset preparation for private-evidence multi-agent QA.
Run next to datasets/: python 01_prepare_data.py
Raw data is read-only. No LLM calls or simulated feedback in this stage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from bisect import insort
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
QUOTAS = {
    'hotpotqa': {'train': {'bridge': 80, 'comparison': 20},
                 'val': {'bridge': 24, 'comparison': 6},
                 'test': {'bridge': 80, 'comparison': 20}},
    'musique': {'train': {'2': 40, '3': 35, '4': 25},
                'val': {'2': 12, '3': 10, '4': 8},
                'test': {'2': 40, '3': 35, '4': 25}},
}


def digest(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def question_key(q):
    return ' '.join(unicodedata.normalize('NFKC', q).casefold().split())


def source_id(row):
    value = row.get('id', row.get('_id'))
    if value is None or not str(value).strip():
        raise ValueError('Missing original question ID')
    return str(value)


def read_rows(paths):
    for path in paths:
        if path.suffix == '.parquet':
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise RuntimeError('Install pyarrow: python -m pip install pyarrow') from exc
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                yield from batch.to_pylist()
        else:
            with path.open(encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)


def stratum(dataset, row):
    if dataset == 'hotpotqa':
        return row.get('type')
    decomp = row.get('question_decomposition')
    if row.get('answerable') is not True or not isinstance(decomp, list):
        return None
    return str(len(decomp))


def select(dataset, paths, limits, seed, source_split, excluded_ids=(), excluded_questions=()):
    """Deterministic hash-ranked sampling, without replacement, bounded memory.
    Deduplicate by original ID and normalized question before sampling.
    """
    buckets = {k: [] for k in limits}
    seen_ids, seen_questions = set(excluded_ids), set(excluded_questions)
    stats = Counter()
    for row in read_rows(paths):
        stats['scanned'] += 1
        group = stratum(dataset, row)
        if group not in limits:
            stats['ineligible_stratum'] += 1
            continue
        rid = source_id(row)
        question = row.get('question')
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f'{dataset}/{rid}: missing question')
        qkey = question_key(question)
        if rid in seen_ids or qkey in seen_questions:
            stats['duplicate_or_excluded'] += 1
            continue
        seen_ids.add(rid)
        seen_questions.add(qkey)
        stats[f'eligible_{group}'] += 1
        rank = digest(seed, dataset, source_split, rid)
        bucket = buckets[group]
        # rid is unique: the row dict is never used as a comparison key.
        insort(bucket, (rank, rid, row))
        if len(bucket) > limits[group]:
            bucket.pop()
    for group, count in limits.items():
        if len(buckets[group]) != count:
            raise ValueError(f'{dataset}/{source_split}/{group}: need {count}, '
                             f'found {len(buckets[group])}. Check raw files and labels.')
    return {k: [r[2] for r in v] for k, v in buckets.items()}, dict(stats)


def unpack_pairs(value, left, right):
    """Handle Arrow struct-of-lists, list-of-structs and original pair lists."""
    if isinstance(value, dict):
        a, b = value[left], value[right]
        if len(a) != len(b):
            raise ValueError(f'Unequal lengths: {left}, {right}')
        return list(zip(a, b))
    if isinstance(value, list):
        return [(x[left], x[right]) if isinstance(x, dict) else tuple(x) for x in value]
    raise ValueError(f'Unsupported pair format for {left}/{right}')


def normalize(dataset, row, split, source_split):
    """Produce three separate records: question, environment-only corpus, offline gold."""
    rid = source_id(row)
    uid = dataset + '_' + digest(dataset, rid)[:24]
    question = {'qid': uid, 'question': row['question']}
    answer = row.get('answer')
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f'{dataset}/{rid}: missing answer; use labeled data')
    documents, support_docs, facts = [], set(), []
    gold = {'qid': uid, 'dataset': dataset, 'split': split,
            'source_split': source_split, 'source_id': rid, 'answer': answer,
            'answer_aliases': [], 'gold_decomposition': None}
    if dataset == 'hotpotqa':
        titles = {}
        for i, (title, sentences) in enumerate(unpack_pairs(row['context'], 'title', 'sentences')):
            did = f'd{i:02d}'
            if title in titles:
                raise ValueError(f'{rid}: ambiguous duplicate title {title!r}')
            titles[title] = did
            if not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
                raise ValueError(f'{rid}: invalid sentence list')
            documents.append({'doc_id': did, 'title': title,
                              'text': ' '.join(s.strip() for s in sentences),
                              'sentences': sentences})
        by_doc = {d['doc_id']: d for d in documents}
        for title, index in unpack_pairs(row['supporting_facts'], 'title', 'sent_id'):
            did = titles[title]
            index = int(index)
            if not 0 <= index < len(by_doc[did]['sentences']):
                raise ValueError(f'{rid}: invalid supporting sentence index')
            support_docs.add(did)
            facts.append({'doc_id': did, 'sent_id': index})
        gold.update(hop_count=2, question_type=row['type'], level=row.get('level'),
                    supporting_facts=facts)
    else:
        index_map = {}
        for i, para in enumerate(row['paragraphs']):
            idx = para['idx']
            if idx in index_map:
                raise ValueError(f'{rid}: duplicate paragraph index')
            did = f'd{i:02d}'
            index_map[idx] = did
            text = para['paragraph_text']
            if not isinstance(text, str):
                raise ValueError(f'{rid}: invalid paragraph text')
            documents.append({'doc_id': did, 'title': para['title'], 'text': text})
            flag = para.get('is_supporting')
            if type(flag) is not bool:
                raise ValueError(f'{rid}: missing paragraph support flag')
            if flag:
                support_docs.add(did)
        decomp = []
        for node in row['question_decomposition']:
            did = index_map.get(node.get('paragraph_support_idx'))
            if did not in support_docs:
                raise ValueError(f'{rid}: decomposition points to non-supporting/missing paragraph')
            decomp.append({'source_node_id': node.get('id'), 'question': node['question'],
                           'answer': node['answer'], 'support_doc_id': did})
        gold.update(hop_count=len(decomp), question_type=None, answerable=True,
                    answer_aliases=row.get('answer_aliases') or [], gold_decomposition=decomp,
                    supporting_facts=None)
    if not support_docs or len(documents) < 2:
        raise ValueError(f'{rid}: insufficient annotated evidence')
    gold['supporting_doc_ids'] = sorted(support_docs)
    corpus = {'qid': uid, 'documents': documents}
    return question, corpus, gold


def split_dataset(dataset, sources, seed):
    q = QUOTAS[dataset]
    dev_name = 'validation' if dataset == 'hotpotqa' else 'dev'
    dev_limits = {k: q['test'][k] + q['val'][k] for k in q['test']}
    heldout, dev_stats = select(dataset, sources[dev_name], dev_limits, seed, dev_name)
    test, val = [], []
    for k, rows in heldout.items():
        test.extend(rows[:q['test'][k]])
        val.extend(rows[q['test'][k]:])
    dev_rows = test + val
    train_groups, train_stats = select(
        dataset, sources['train'], q['train'], seed, 'train',
        excluded_ids=[source_id(r) for r in dev_rows],
        excluded_questions=[question_key(r['question']) for r in dev_rows])
    train = [r for rows in train_groups.values() for r in rows]
    splits = {'train': train, 'val': val, 'test': test}
    all_rows = train + val + test
    if len({source_id(r) for r in all_rows}) != len(all_rows) or \
       len({question_key(r['question']) for r in all_rows}) != len(all_rows):
        raise RuntimeError(f'{dataset}: split overlap detected')
    return {s: sorted(rows, key=lambda r: digest(seed, dataset, 'order', source_id(r)))
            for s, rows in splits.items()}, {'train': train_stats, dev_name: dev_stats}


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def get_sources(root):
    hp, mu = root / 'hotpotqa', root / 'musique'
    sources = {
        'hotpotqa': {'train': sorted(hp.glob('distractor_train_*.parquet')),
                     'validation': sorted(hp.glob('distractor_validation_*.parquet'))},
        'musique': {'train': [mu / 'musique_ans_v1.0_train.jsonl'],
                    'dev': [mu / 'musique_ans_v1.0_dev.jsonl']},
    }
    for dataset, splits in sources.items():
        for split, paths in splits.items():
            if not paths or not all(p.is_file() for p in paths):
                raise FileNotFoundError(f'Missing {dataset}/{split} under {root}: {paths}')
    return sources


def locate_data_root(explicit=None):
    if explicit is not None:
        root = explicit.expanduser().resolve()
        get_sources(root)
        return root
    candidates = []
    for start in (Path.cwd(), ROOT):
        for parent in (start, *start.parents):
            candidate = parent / 'datasets'
            if candidate not in candidates:
                candidates.append(candidate)
    for candidate in candidates:
        try:
            get_sources(candidate)
        except FileNotFoundError:
            continue
        return candidate.resolve()
    raise FileNotFoundError('Cannot locate datasets with both required datasets. '
                            'Use --data-root /absolute/path/to/datasets. Checked: '
                            + ', '.join(map(str, candidates)))


def check_existing(output, sources, data_root, seed):
    """Only reuse a complete and verified fixed split; never overwrite it."""
    manifest_path = output / 'manifest.json'
    if not manifest_path.is_file():
        return False
    try:
        m = json.loads(manifest_path.read_text(encoding='utf-8'))
        if m['seed'] != seed or m['quotas'] != QUOTAS or m['schema_version'] != '1.0':
            raise ValueError('seed, quotas or schema differ')
        if m['total_questions'] != sum(sum(q.values()) for d in QUOTAS.values() for q in d.values()):
            raise ValueError('total_questions differs')
        seen_ids = set()
        for dataset, splits in sources.items():
            info = m['datasets'][dataset]
            for split, paths in splits.items():
                expected = [{'path': str(p.relative_to(data_root)), 'sha256': sha256_file(p)} for p in paths]
                if info['source_files'][split] != expected:
                    raise ValueError(f'{dataset}/{split}: source file changed')
            for split, quotas in QUOTAS[dataset].items():
                entry = info['splits'][split]
                if entry['n'] != sum(quotas.values()) or entry['strata'] != quotas:
                    raise ValueError(f'{dataset}/{split}: quota mismatch')
                expected_names = {'questions.jsonl', 'corpus_env_only.jsonl', 'gold_offline_only.jsonl'}
                if set(entry['files_sha256']) != expected_names:
                    raise ValueError(f'{dataset}/{split}: missing output checksums')
                for name, checksum in entry['files_sha256'].items():
                    path = output / dataset / split / name
                    if not path.is_file() or sha256_file(path) != checksum:
                        raise ValueError(f'{path}: missing or changed')
                ids = entry['qids']
                if len(ids) != entry['n'] or len(set(ids)) != len(ids) or seen_ids.intersection(ids):
                    raise ValueError(f'{dataset}/{split}: invalid or duplicate qids')
                seen_ids.update(ids)
        if len(seen_ids) != m['total_questions']:
            raise ValueError('qid count mismatch')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f'Existing split cannot be reused: {output}: {exc}. '
                           'Existing files are untouched. Use --output with a NEW directory only if rebuilding intentionally.') from exc
    print(f'PASS: reused verified fixed split ({len(seen_ids)} questions).')
    for dataset in QUOTAS:
        for split in QUOTAS[dataset]:
            e = m['datasets'][dataset]['splits'][split]
            print(f'{dataset:10s} {split:5s} n={e["n"]:3d} strata={e["strata"]}')
    print(f'Output: {output}')
    return True


def prepare(data_root, output, seed):
    sources = get_sources(data_root)
    if output == data_root or data_root in output.parents or output in data_root.parents:
        raise ValueError('Output must not be the raw datasets directory, its child, or its ancestor.')
    print(f'Input:  {data_root}', flush=True)
    print(f'Target: {output}', flush=True)
    for dataset, splits in sources.items():
        for split, paths in splits.items():
            print(f'  {dataset}/{split}: {len(paths)} source file(s)', flush=True)
    if output.exists():
        if not output.is_dir():
            raise ValueError(f'Output path is not a directory: {output}')
        if check_existing(output, sources, data_root, seed):
            return
        if any(output.iterdir()):
            original = output
            i = 1
            while True:
                output = original.with_name(f'{original.name}_run_{i:03d}')
                if not output.exists():
                    break
                if output.is_dir() and check_existing(output, sources, data_root, seed):
                    return
                i += 1
            print(f'NOTE: existing nonempty directory preserved: {original}', flush=True)
            print(f'New output directory: {output}', flush=True)
        else:
            print('Existing empty output directory will be used.', flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'schema_version': '1.0', 'seed': seed, 'quotas': QUOTAS,
                'sampling': 'stratified SHA256 rank; test then val; normalized question dedup per dataset',
                'official_test_used': False, 'datasets': {}}
    with TemporaryDirectory(prefix='.prepare-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'data'
        stage.mkdir()
        global_ids = set()
        cross_split_questions = {}
        for dataset, src in sources.items():
            splits, stats = split_dataset(dataset, src, seed)
            info = {'scan_stats': stats, 'splits': {}, 'source_files': {}}
            for s, paths in src.items():
                info['source_files'][s] = [{'path': str(p.relative_to(data_root)),
                                            'sha256': sha256_file(p)} for p in paths]
            for split, rows in splits.items():
                questions, corpora, golds = [], [], []
                src_split = 'train' if split == 'train' else ('validation' if dataset == 'hotpotqa' else 'dev')
                for row in rows:
                    question, corpus, gold = normalize(dataset, row, split, src_split)
                    uid = question['qid']
                    if uid in global_ids:
                        raise RuntimeError(f'Duplicate qid: {uid}')
                    global_ids.add(uid)
                    key = question_key(question['question'])
                    old_split = cross_split_questions.setdefault(key, split)
                    if old_split != split:
                        raise RuntimeError('Exact normalized question overlap across datasets/splits; '
                                           'resolve explicitly before joint training.')
                    questions.append(question)
                    corpora.append(corpus)
                    golds.append(gold)
                base = stage / dataset / split
                write_jsonl(base / 'questions.jsonl', questions)
                write_jsonl(base / 'corpus_env_only.jsonl', corpora)
                write_jsonl(base / 'gold_offline_only.jsonl', golds)
                counts = Counter(str(stratum(dataset, r)) for r in rows)
                if dict(counts) != QUOTAS[dataset][split]:
                    raise RuntimeError(f'Quota mismatch: {dataset}/{split}')
                info['splits'][split] = {'n': len(rows), 'strata': dict(counts),
                    'support_doc_counts': dict(Counter(str(len(g['supporting_doc_ids'])) for g in golds)),
                    'qids': [r['qid'] for r in questions],
                    'original_ids': [g['source_id'] for g in golds],
                    'files_sha256': {p.name: sha256_file(p) for p in sorted(base.glob('*.jsonl'))}}
                print(f'{dataset:10s} {split:5s} n={len(rows):3d} strata={dict(sorted(counts.items()))}')
            manifest['datasets'][dataset] = info
        manifest['total_questions'] = len(global_ids)
        with (stage / 'manifest.json').open('w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        # On POSIX an existing empty directory can be replaced atomically.
        # A nonempty directory cannot be overwritten by rename.
        stage.rename(output)
    print(f'PASS: {manifest["total_questions"]} unique qids; no exact cross-split question overlap.')
    print(f'Output: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    try:
        data_root = locate_data_root(args.data_root)
        output = (args.output.expanduser().resolve() if args.output is not None
                  else data_root.parent / 'data_processed')
        prepare(data_root, output, args.seed)
    except Exception as exc:
        print(f'FAILED [{type(exc).__name__}]: {exc}', file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    main()
