"""Step 1-3: load AddressTable slice, fix Excel damage, list error cells,
split 30/70 by record, sample the DKB rows, the CL and a pilot set.
Usage: python scripts/prep.py data/clean.csv data/dirty.csv out/"""
import sys, os, json, random, re
import pandas as pd

SEED = 42
ATTRS = ['road', 'house_number', 'postcode', 'locality', 'region', 'country', 'country_code']
EXCLUDED = ['id', 'name', 'provenance_graph_iri']   # identifiers / venue name / source URL
DKB_ROWS, CL_PER_ATTR, PILOT_CELLS = 100, 10, 200

def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df[[c for c in df.columns if not c.startswith('Unnamed')]]
    # Excel dropped leading zeros of US postcodes in both files: restore them.
    df['postcode'] = df['postcode'].map(lambda v: v.zfill(5) if re.fullmatch(r'\d{3,4}', v) else v)
    return df

def main(clean_p, dirty_p, out):
    os.makedirs(out, exist_ok=True)
    c, d = load(clean_p), load(dirty_p)
    assert (c['id'] == d['id']).all(), 'rows are not aligned'
    n = len(c)
    rng = random.Random(SEED)
    rows = list(range(n)); rng.shuffle(rows)
    know = sorted(rows[:int(0.3 * n)]); test = sorted(rows[int(0.3 * n):])
    part = {i: 'knowledge' for i in know}; part.update({i: 'test' for i in test})

    cells = []
    for i in range(n):
        ctx = {a: d.at[i, a] for a in ATTRS}
        for a in ATTRS:
            if d.at[i, a] != c.at[i, a]:
                cells.append(dict(cell_id=f'{i}:{a}', row=i, attr=a, dirty=d.at[i, a],
                                  clean=c.at[i, a], partition=part[i],
                                  context={k: v for k, v in ctx.items() if k != a}))
    with open(f'{out}/cells.jsonl', 'w') as f:
        for x in cells: f.write(json.dumps(x) + '\n')

    # DKB sample: clean rows of the knowledge partition
    dkb_rows = sorted(rng.sample(know, DKB_ROWS))
    c.loc[dkb_rows, ['id'] + ATTRS].to_csv(f'{out}/dkb_sample_rows.csv', index=False)

    # CL: up to 10 validated corrections per attribute from the knowledge partition,
    # drawn uniformly at random irrespective of error type (missing values included)
    kc = [x for x in cells if x['partition'] == 'knowledge']
    picked = []
    for a in ATTRS:
        pool = [x for x in kc if x['attr'] == a]
        picked += rng.sample(pool, min(CL_PER_ATTR, len(pool)))
    cl = [dict(id=f'C{j+1}', attr=x['attr'], dirty=x['dirty'], clean=x['clean'], context=x['context'])
          for j, x in enumerate(picked)]
    json.dump(cl, open(f'{out}/cl.json', 'w'), indent=1, ensure_ascii=False)
    # provenance kept outside the CL: which record each entry came from (for leakage checks)
    json.dump({e['id']: x['cell_id'] for e, x in zip(cl, picked)}, open(f'{out}/cl_sources.json', 'w'), indent=1)
    cl_cells = {x['cell_id'] for x in picked}

    # pilot: knowledge-partition error cells not used in the CL (never test cells)
    rest = [x for x in kc if x['cell_id'] not in cl_cells]
    pilot = rng.sample(rest, min(PILOT_CELLS, len(rest)))
    json.dump([x['cell_id'] for x in pilot], open(f'{out}/pilot_ids.json', 'w'))

    # correct values of the knowledge partition for the RQ2 preservation check
    ok = {a: sorted({c.at[i, a] for i in know if c.at[i, a] == d.at[i, a] and c.at[i, a]})
          for a in ATTRS}
    json.dump({a: rng.sample(v, min(20, len(v))) for a, v in ok.items()},
              open(f'{out}/preservation_values.json', 'w'), indent=1)

    # summary for Table 1
    df = pd.DataFrame(cells)
    summ = df.groupby(['attr', 'partition']).size().unstack(fill_value=0)
    summ['missing_dirty'] = df[df.dirty == ''].groupby('attr').size()
    summ = summ.fillna(0).astype(int)
    print(summ.to_string())
    print(f'\nrows={n} knowledge={len(know)} test={len(test)} dirty attrs={df.attr.nunique()} '
          f'error cells={len(df)} test errors={(df.partition=="test").sum()} CL entries={len(cl)}')
    summ.to_csv(f'{out}/table1_attr_counts.csv')

if __name__ == '__main__':
    main(*sys.argv[1:4])
