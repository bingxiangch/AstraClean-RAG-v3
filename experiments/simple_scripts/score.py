#!/usr/bin/env python3
"""Precision, recall and F1 of one or more cleaned tables.

    # one cleaned file
    python score.py dirty.csv ground_truth.csv cleaned.csv --per-column

    # several cleaned files in one table
    python score.py dirty.csv ground_truth.csv \
        cleaned_local_llm.csv cleaned_local_full.csv cleaned_strong_llm.csv --per-column

    # score every cleaned_*.csv next to the dirty file
    python score.py out/addresstable/test_dirty.csv out/addresstable/test_clean.csv --all --per-column

Three file roles:
  dirty         the input that was cleaned (needed to know which cells were wrong and which were changed)
  ground_truth  the reference values
  cleaned       the output of the cleaning
N = cells where dirty != ground truth (errors)
S = cells where cleaned != dirty      (changes made)
C = cells where cleaned != dirty and cleaned == ground truth (correct changes)
precision = C/S, recall = C/N, F1 = 2C/(S+N). Values are compared as exact strings.
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('dirty')
ap.add_argument('ground_truth')
ap.add_argument('cleaned', nargs='*', help='one or more cleaned CSVs')
ap.add_argument('--all', action='store_true', help='score every cleaned_*.csv next to the dirty file')
ap.add_argument('--columns', default='', help='comma-separated; default: columns.json next to the dirty file, else all common columns')
ap.add_argument('--per-column', action='store_true')
ap.add_argument('--out', default='', help='optional CSV output path')
a = ap.parse_args()

if a.all and a.cleaned:
    ap.error('use either explicit cleaned files or --all, not both')
if not a.all and not a.cleaned:
    ap.error('provide at least one cleaned CSV, or pass --all')

read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
d, g = read(a.dirty), read(a.ground_truth)

if a.all:
    cleaned_paths = sorted(Path(a.dirty).resolve().parent.glob('cleaned_*.csv'))
    if not cleaned_paths:
        ap.error(f'no cleaned_*.csv found next to {a.dirty}')
else:
    cleaned_paths = [Path(p) for p in a.cleaned]

_split = os.path.join(os.path.dirname(os.path.abspath(a.dirty)), 'columns.json')
if a.columns:
    cols = a.columns.split(',')
elif os.path.exists(_split):
    cols = json.load(open(_split))
else:
    cols = [x for x in d.columns if x in g.columns]


def metrics(c, cs):
    err, chg = (d[cs] != g[cs]), (c[cs] != d[cs])
    N, S, C = int(err.values.sum()), int(chg.values.sum()), int((chg & (c[cs] == g[cs])).values.sum())
    return dict(N=N, S=S, C=C, precision=round(C / S, 4) if S else 0.0, recall=round(C / N, 4) if N else 0.0,
                F1=round(2 * C / (S + N), 4) if S + N else 0.0)


include_run = len(cleaned_paths) > 1 or a.all
rows = []
for path in cleaned_paths:
    c = read(path)
    assert len(d) == len(g) == len(c), f'{path}: the three files must have the same number of rows'
    missing = [x for x in cols if x not in c.columns]
    assert not missing, f'{path}: missing columns {missing}'
    prefix = {'run': path.stem} if include_run else {}
    rows.append(dict(**prefix, column='ALL', **metrics(c, cols)))
    if a.per_column:
        rows += [dict(**prefix, column=x, **metrics(c, [x])) for x in cols]

table = pd.DataFrame(rows)
print(table.to_string(index=False))
if a.out:
    table.to_csv(a.out, index=False)
    print(f'-> {a.out}')
