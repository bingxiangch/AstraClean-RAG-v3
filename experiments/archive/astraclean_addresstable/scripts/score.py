"""Step 5-7 scoring: P/R/F1 per model and configuration, mediation modes, parse failures,
and the three RQ1 situations (needs both models on the test subset).
  python scripts/score.py --subset test"""
import argparse, json, glob, collections
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--out', default='out')
ap.add_argument('--subset', default='test'); a = ap.parse_args()

rows = []
for p in glob.glob(f'{a.out}/results_*_{a.subset}.jsonl'):
    rows += [json.loads(l) for l in open(p)]
df = pd.DataFrame(rows)
if df.empty: raise SystemExit('no results yet')
# abstention: null, unchanged, malformed, or conflicting (a conflict summary is left to the reviewer)
df['suggested'] = df.parsed & df.repair.notna() & (df.repair != df.dirty) & (df['mode'] != 'conflicting')
df['correct'] = df.suggested & (df.repair == df.clean)

def prf(g):
    N, S, C = len(g), g.suggested.sum(), g.correct.sum()
    return pd.Series(dict(N=N, P=C / S if S else 0, R=C / N, F1=2 * C / (S + N),
                          parse_fail=(~g.parsed).mean(),
                          conflicting=(g['mode'] == 'conflicting').mean(),
                          insufficient=(g['mode'] == 'insufficient').mean()))
order = ['llm', 'dkb', 'cl', 'full', 'dkb_acq']
t = df.groupby(['model', 'config']).apply(prf).reset_index()
t['config'] = pd.Categorical(t.config, order); t = t.sort_values(['model', 'config'])
print(t.round(3).to_string(index=False)); t.to_csv(f'{a.out}/scores_{a.subset}.csv', index=False)
print('\nF1 per attribute:'); print(df.groupby(['model', 'config', 'attr']).apply(prf).F1.unstack().round(2).to_string())

# RQ1 situations on identical cells
w = df.pivot_table(index='cell_id', columns=['model', 'config'], values='correct', aggfunc='first')
need = [('local', 'llm'), ('local', 'full'), ('strong', 'llm'), ('strong', 'dkb'), ('strong', 'cl'), ('strong', 'full')]
if all(k in w.columns for k in need):
    w = w[need].dropna().astype(bool)
    cap = ~w[('local', 'llm')] & w[('strong', 'llm')] & w[('local', 'full')]
    conv = ~w[('strong', 'llm')] & (w[('strong', 'dkb')] | w[('strong', 'full')])
    case = ~w[('strong', 'llm')] & ~w[('strong', 'dkb')] & (w[('strong', 'cl')] | w[('strong', 'full')])
    print(f'\ncapability (small fails, strong succeeds, small+both succeeds): {cap.mean():.1%}')
    print(f'knowledge via DKB (strong fails alone, succeeds with DKB or both): {conv.mean():.1%}')
    print(f'case-only (strong fails alone and with DKB, succeeds with CL or both): {case.mean():.1%}')
    ex = df.set_index('cell_id')
    for name, m in (('capability', cap), ('dkb', conv), ('case', case)):
        ids = list(m[m].index[:5])
        pd.DataFrame([dict(cell=i, attr=ex.loc[i].attr.iloc[0], dirty=ex.loc[i].dirty.iloc[0],
                           clean=ex.loc[i].clean.iloc[0]) for i in ids]).to_csv(f'{a.out}/examples_{name}.csv', index=False)
    print('example cells -> examples_*.csv')
