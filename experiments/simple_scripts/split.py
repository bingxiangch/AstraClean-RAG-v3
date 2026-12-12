#!/usr/bin/env python3
"""Randomly split a dirty/clean CSV pair into a knowledge part (30%) and a test part (70%).

    python split.py dirty.csv clean.csv [out_dir]

Writes knowledge_dirty.csv, knowledge_clean.csv, test_dirty.csv, test_clean.csv and split.json.
`out_dir` is optional and defaults to out/<dirty_file_stem>.
Row i of the dirty file stays paired with row i of the clean file.
Optional: --group-by col1,col2  keeps rows with the same clean values in these columns on one side.
          --pad-postcode col    restores leading zeros of 3-4 digit values in that column.
          --key col             aligns dirty/clean by this column when row counts differ (defaults to id).
"""
import argparse, json, random, re
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser()
ap.add_argument('dirty'); ap.add_argument('clean'); ap.add_argument('out', nargs='?', default=None)
ap.add_argument('--out', dest='out_opt', default=None, help='alternative to the optional positional out')
ap.add_argument('--knowledge', type=float, default=0.30)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--group-by', default='')
ap.add_argument('--pad-postcode', default='')
ap.add_argument('--key', default='', help='join key used when dirty/clean have different row counts')
a = ap.parse_args()


def resolve_input(value):
    path = Path(value).expanduser()
    if path.exists():
        return path
    candidate = REPO_ROOT / path
    return candidate if candidate.exists() else path


def load(p):
    df = pd.read_csv(resolve_input(p), dtype=str, keep_default_na=False)
    df = df[[c for c in df.columns if not c.startswith('Unnamed')]]
    # AddressTable/tax files may end with comma-only or blank rows; drop them
    # before checking that dirty and clean are position-paired.
    non_empty = df.apply(lambda row: any(str(v).strip() for v in row), axis=1)
    return df[non_empty].reset_index(drop=True)


def normalise_column_name(value):
    return re.sub(r'[^a-z0-9]+', '', str(value).casefold())


def align_columns(dirty, clean):
    """Pair columns by normalised name and use dirty column names for both.

    Beers and Hospital use different header spellings in the dirty and clean
    files (``beer_name``/``beer-name``, ``ProviderNumber``/``provider_number``).
    Normalise the names, keep the paired columns in dirty order, and rename the
    clean columns to the dirty names so make_cl.py can compare them directly.
    """
    dirty_by_key = {}
    for column in dirty.columns:
        dirty_by_key.setdefault(normalise_column_name(column), column)
    clean_by_key = {}
    for column in clean.columns:
        clean_by_key.setdefault(normalise_column_name(column), column)
    common = [key for key in dirty_by_key if key in clean_by_key]
    if not common:
        raise SystemExit('dirty and clean have no column names in common')
    dirty_columns = [dirty_by_key[key] for key in common]
    clean_columns = [clean_by_key[key] for key in common]
    dirty = dirty[dirty_columns].copy()
    clean = clean[clean_columns].copy()
    clean.columns = dirty_columns
    return dirty, clean


def apply_pad_postcode(dirty, clean):
    if not a.pad_postcode:
        return dirty, clean
    column = a.pad_postcode
    if column not in dirty.columns:
        raise SystemExit(f'--pad-postcode column {column!r} is missing after column alignment')
    pad = lambda v: v.zfill(5) if re.fullmatch(r'\d{3,4}', v) else v
    dirty[column] = dirty[column].map(pad)
    clean[column] = clean[column].map(pad)
    return dirty, clean


def align(dirty, clean):
    """Position-pair equal-length files; otherwise join on --key/id."""
    if len(dirty) == len(clean):
        return dirty, clean
    key = a.key.strip() or ('id' if 'id' in dirty.columns and 'id' in clean.columns else '')
    if not key:
        raise SystemExit(
            f'dirty has {len(dirty)} rows and clean has {len(clean)}; '
            'pass --key <column> to align them'
        )
    if key not in dirty.columns or key not in clean.columns:
        raise SystemExit(f'key column {key!r} is missing from dirty or clean')
    if clean[key].duplicated().any():
        raise SystemExit(f'key column {key!r} is not unique in clean')
    missing = [value for value in dirty[key] if value not in set(clean[key])]
    if missing:
        raise SystemExit(f'{len(missing)} dirty key(s) are missing from clean, e.g. {missing[:3]}')
    dirty = dirty[dirty[key].isin(set(clean[key]))].reset_index(drop=True)
    clean = clean.set_index(key).loc[dirty[key]].reset_index()
    return dirty, clean


dirty, clean = align_columns(load(a.dirty), load(a.clean))
dirty, clean = apply_pad_postcode(dirty, clean)
dirty, clean = align(dirty, clean)
assert len(dirty) == len(clean), 'dirty and clean have different row counts'

cols = []
for name in a.group_by.split(','):
    name = name.strip()
    if not name:
        continue
    key = normalise_column_name(name)
    matches = [c for c in clean.columns if normalise_column_name(c) == key]
    if not matches:
        raise SystemExit(f'--group-by column {name!r} not found after column alignment')
    cols.append(matches[0])
keys = clean[cols].agg('|'.join, axis=1) if cols else pd.Series(range(len(clean))).astype(str)
groups = list(dict.fromkeys(keys))
random.Random(a.seed).shuffle(groups)
target, chosen, n = a.knowledge * len(clean), set(), 0
for g in groups:
    if n >= target: break
    chosen.add(g); n += int((keys == g).sum())
is_k = keys.isin(chosen)

out_arg = a.out_opt or a.out
out = Path(out_arg) if out_arg else Path('out') / Path(a.dirty).stem
out.mkdir(parents=True, exist_ok=True)
for name, mask in (('knowledge', is_k), ('test', ~is_k)):
    dirty[mask].to_csv(out / f'{name}_dirty.csv', index=False)
    clean[mask].to_csv(out / f'{name}_clean.csv', index=False)

info = dict(seed=a.seed, knowledge_fraction=a.knowledge, group_by=cols, pad_postcode=a.pad_postcode,
            rows=len(clean), knowledge_rows=int(is_k.sum()), test_rows=int((~is_k).sum()),
            knowledge_row_numbers=[int(i) for i in clean.index[is_k]],
            test_row_numbers=[int(i) for i in clean.index[~is_k]])
json.dump(info, open(out / 'split.json', 'w'), indent=1)
print({k: v for k, v in info.items() if not k.endswith('numbers')})
