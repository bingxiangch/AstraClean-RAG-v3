#!/usr/bin/env python3
"""Sample the Correction Log from the knowledge part.

    python make_cl.py out/addresstable --columns road,house_number,postcode,locality,region,country,country_code
    python make_cl.py out/beers          # auto-detect columns with knowledge-part errors

For every column: list the cells where knowledge_dirty != knowledge_clean and draw up to --per-column of them
uniformly at random (no filtering by error type; missing values included).
Context = the other evaluated columns of the same row, with their DIRTY values (what a reviewer sees).
Writes cl.json:  [{"id": "C1", "attr": ..., "dirty": ..., "clean": ..., "context": {...}, "row": <row number>}, ...]
"""
import argparse, json, random
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('folder')
ap.add_argument('--columns', default='', help='columns to clean; saved in columns.json for the later scripts. Omit to auto-detect columns with knowledge-part errors.')
ap.add_argument('--per-column', type=int, default=10); ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()

f = Path(a.folder)
d = pd.read_csv(f / 'knowledge_dirty.csv', dtype=str, keep_default_na=False)
c = pd.read_csv(f / 'knowledge_clean.csv', dtype=str, keep_default_na=False)
rows = json.load(open(f / 'split.json'))['knowledge_row_numbers']   # original row numbers, for traceability
if a.columns.strip():
    cols = [name.strip() for name in a.columns.split(',') if name.strip()]
    missing = [name for name in cols if name not in d.columns or name not in c.columns]
    if missing:
        raise SystemExit(f'columns missing from knowledge files: {missing}')
else:
    test_dirty_path = f / 'test_dirty.csv'
    test_clean_path = f / 'test_clean.csv'
    test_d = pd.read_csv(test_dirty_path, dtype=str, keep_default_na=False) if test_dirty_path.exists() else None
    test_c = pd.read_csv(test_clean_path, dtype=str, keep_default_na=False) if test_clean_path.exists() else None
    cols = []
    for name in d.columns:
        if name not in c.columns:
            continue
        has_error = bool((d[name] != c[name]).any())
        if not has_error and test_d is not None and test_c is not None:
            has_error = name in test_d.columns and name in test_c.columns and bool((test_d[name] != test_c[name]).any())
        if has_error:
            cols.append(name)
    if not cols:
        raise SystemExit('no columns with errors in either partition; pass --columns explicitly')
    print(f'auto-detected dirty columns: {cols}')
json.dump(cols, open(Path(a.folder) / 'columns.json', 'w'))
rng = random.Random(a.seed)

cl = []
for col in cols:
    errors = [i for i in range(len(d)) if d.at[i, col] != c.at[i, col]]
    for i in sorted(rng.sample(errors, min(a.per_column, len(errors)))):
        cl.append(dict(id=f'C{len(cl)+1}', attr=col, dirty=d.at[i, col], clean=c.at[i, col],
                       context={k: d.at[i, k] for k in cols if k != col}, row=rows[i]))
    print(f'{col}: {len(errors)} errors in knowledge part, {min(a.per_column, len(errors))} sampled')

json.dump(cl, open(f / 'cl.json', 'w'), indent=1, ensure_ascii=False)
print(f'{len(cl)} CL entries -> {f / "cl.json"}')
