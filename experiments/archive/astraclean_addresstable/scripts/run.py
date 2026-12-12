"""Steps 4, 5, 7: run configurations on pilot or test cells, with a resumable cache.
  python scripts/run.py --model local  --subset pilot --configs llm dkb cl full
  python scripts/run.py --model strong --subset test  --configs llm dkb cl full
  python scripts/run.py --model local  --subset test  --configs dkb_acq      (RQ2)"""
import argparse, json, os
from backend.astraclean_addresstable.scripts.common import make_client, build_prompt, parse, Retriever, SYSTEM

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='out'); ap.add_argument('--model', required=True)
ap.add_argument('--subset', choices=['pilot', 'test'], required=True)
ap.add_argument('--configs', nargs='+', default=['llm', 'dkb', 'cl', 'full'])
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--stub-embed', action='store_true')
a = ap.parse_args()

cells = [json.loads(l) for l in open(f'{a.out}/cells.jsonl')]
if a.subset == 'pilot':
    ids = set(json.load(open(f'{a.out}/pilot_ids.json'))); cells = [c for c in cells if c['cell_id'] in ids]
else:
    cells = [c for c in cells if c['partition'] == 'test']
if a.limit: cells = cells[:a.limit]

cl = json.load(open(f'{a.out}/cl.json'))
def load_rules(name):
    p = f'{a.out}/{name}'
    if not os.path.exists(p): raise SystemExit(f'{p} missing: draft and review the rules first')
    return json.load(open(p))

client = make_client(a.model)
res_path = f'{a.out}/results_{a.model}_{a.subset}.jsonl'
done = set()
if os.path.exists(res_path):
    for l in open(res_path):
        r = json.loads(l); done.add((r['config'], r['cell_id']))

rets = {}
def retriever(kind):
    """kind 'sample': prepared DKB + CL; kind 'acq': acquired DKB + CL."""
    if kind not in rets:
        name = 'dkb_acquired.json' if kind == 'acq' else 'dkb_sample.json'
        needs_rules = any(c in a.configs for c in (['dkb_acq'] if kind == 'acq' else ['dkb', 'full']))
        rules = load_rules(name) if needs_rules else []
        rets[kind] = Retriever(rules, cl, stub=a.stub_embed)
    return rets[kind]

with open(res_path, 'a') as f:
    for cfg in a.configs:
        n = 0
        for c in cells:
            if (cfg, c['cell_id']) in done: continue
            if cfg == 'llm':
                rules, cases = None, None
            else:
                r, k = retriever('acq' if cfg == 'dkb_acq' else 'sample').query(c)
                rules = r if cfg in ('dkb', 'full', 'dkb_acq') else None
                cases = k if cfg in ('cl', 'full') else None
            prompt = build_prompt(c, rules, cases)
            raw = client(SYSTEM, prompt)
            rep, mode, ok = parse(raw)
            f.write(json.dumps(dict(model=a.model, config=cfg, cell_id=c['cell_id'], attr=c['attr'],
                                    dirty=c['dirty'], clean=c['clean'], prompt=prompt, raw=raw,
                                    repair=rep, mode=mode, parsed=ok,
                                    rule_ids=[x['id'] for x in rules or []],
                                    case_ids=[x['id'] for x in cases or []])) + '\n')
            f.flush(); n += 1
        print(f'{cfg}: {n} new calls')
print('results ->', res_path)
