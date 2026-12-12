import argparse
import json
import random
from pathlib import Path
from collections import Counter

import pandas as pd


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('--dirty', required=True)
    ap.add_argument('--clean', required=True)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--exclude-rows', type=Path,
                    help='Optional JSON array of additional excluded original row indices')
    a = ap.parse_args()
    f = a.folder
    if a.n < 1:
        raise ValueError('--n must be positive')
    outputs = [f / 'cl_acquisition.json', f / 'cl_large.json']
    if any(p.exists() for p in outputs):
        raise FileExistsError('Archive existing acquisition CL files first.')
    d = pd.read_csv(a.dirty, dtype=str, keep_default_na=False)
    c = pd.read_csv(a.clean, dtype=str, keep_default_na=False)
    cols = load(f / 'columns.json')
    old = load(f / 'cl.json')
    rows = load(f / 'split.json')['test_row_numbers']
    if len(d) != len(c) or len(set(rows)) != len(rows):
        raise ValueError('Invalid data lengths or duplicate test indices')
    if not all(type(i) is int and 0 <= i < len(d) for i in rows):
        raise ValueError('Expected zero-based original row indices')
    if len(set(cols)) != len(cols):
        raise ValueError('Duplicate target columns')
    # Verify original row indexing against the existing held-out files.
    for original, filename in [(d, 'test_dirty.csv'), (c, 'test_clean.csv')]:
        test = pd.read_csv(f / filename, dtype=str, keep_default_na=False)
        if not original.iloc[rows][cols].reset_index(drop=True).equals(test[cols].reset_index(drop=True)):
            raise ValueError(f'Original row mapping does not match {filename}')
    if 'id' in d and 'id' in c and not d['id'].equals(c['id']):
        raise ValueError('Dirty and clean IDs are not aligned')
    excluded = set(rows)
    if a.exclude_rows:
        extra = load(a.exclude_rows)
        if not all(type(i) is int and 0 <= i < len(d) for i in extra):
            raise ValueError('Invalid additional excluded indices')
        excluded.update(extra)
    used = set()
    ids = set()
    for e in old:
        i, attr = e['row'], e['attr']
        if type(i) is not int or not 0 <= i < len(d) or i in excluded or attr not in cols:
            raise ValueError(f'Invalid existing CL case: {e["id"]}')
        if (i, attr) in used or e['id'] in ids:
            raise ValueError('Duplicate existing CL case or ID')
        if e['dirty'] != d.at[i, attr] or e['clean'] != c.at[i, attr] or e['dirty'] == e['clean']:
            raise ValueError(f'Existing CL does not match original data: {e["id"]}')
        used.add((i, attr))
        ids.add(e['id'])
    counts = Counter(e['attr'] for e in old)
    if any(counts[attr] != 10 for attr in cols):
        raise ValueError('Expected exactly 10 existing cases per attribute')
    rng = random.Random(a.seed)
    new = []
    for attr in cols:
        pool = [i for i in range(len(d)) if i not in excluded
                and (i, attr) not in used and d.at[i, attr] != c.at[i, attr]]
        if len(pool) < a.n:
            raise ValueError(f'{attr}: only {len(pool)} eligible cases; need {a.n}')
        for i in sorted(rng.sample(pool, a.n)):
            cid = f'A{len(new)+1}'
            if cid in ids:
                raise ValueError(f'Case ID collision: {cid}')
            new.append(dict(id=cid, attr=attr, dirty=d.at[i, attr],
                            clean=c.at[i, attr],
                            context={k: d.at[i, k] for k in cols if k != attr}, row=i))
        print(f'{attr}: retained={counts[attr]}, eligible={len(pool)}, acquired={a.n}, total={counts[attr]+a.n}')
    for path, data in zip(outputs, [new, old + new]):
        with open(path, 'x', encoding='utf-8') as out:
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.write('\n')
        print(f'{path}: {len(data)} cases')


if __name__ == '__main__':
    main()
