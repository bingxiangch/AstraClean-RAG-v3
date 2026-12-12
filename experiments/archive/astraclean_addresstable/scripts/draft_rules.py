"""Step 2 / Step 7: draft DKB rules with the strong model, then review by hand.
  python scripts/draft_rules.py sample      out/   -> out/dkb_sample_draft.json
  python scripts/draft_rules.py corrections out/   -> out/dkb_acquired_draft.json + out/rq2_review.md
Edit the draft (delete/revise/add rules) and save it as dkb_sample.json / dkb_acquired.json.
Format of both files: [{"id": "R1", "attr": "road", "text": "..."}, ...]"""
import sys, json, csv
from common import make_client, parse
ATTRS = ['road', 'house_number', 'postcode', 'locality', 'region', 'country', 'country_code']
SYS = "You are a data quality analyst. Respond with JSON only."

def prompt_sample(attr, values):
    vals = "\n".join(f"  {v!r}" for v in values)
    return (f"Column: {attr}\nReviewed clean values of this column:\n{vals}\n"
            "Propose zero to five rules that these values support, describing formats, units, ranges, "
            "allowed values and canonical forms. Do not invent conventions the values do not show. "
            'Return {"rules": [<rule text>, ...]} (an empty list if no reliable convention can be inferred).')

def prompt_corr(attr, corr):
    pairs = "\n".join(f"  {e['dirty']!r} -> {e['clean']!r}" for e in corr)
    return (f"Column: {attr}\nValidated corrections of this column (dirty -> correct):\n{pairs}\n"
            "Propose zero to five rules that describe the conventions these corrections share. "
            "Leave out corrections that reflect a single fact rather than a convention. "
            'Return {"rules": [<rule text>, ...]} (an empty list if no reliable convention can be inferred).')

def ask(client, p):
    raw = client(SYS, p, max_tokens=600)
    try:
        s = raw[raw.find('{'): raw.rfind('}') + 1]
        return [r for r in json.loads(s).get('rules', []) if isinstance(r, str)][:5]
    except Exception:
        print('could not parse:', raw[:200]); return []

def main(mode, out, model='strong'):
    client = make_client(model)
    rules = []
    if mode == 'sample':
        rows = list(csv.DictReader(open(f'{out}/dkb_sample_rows.csv')))
        for a in ATTRS:
            for j, t in enumerate(ask(client, prompt_sample(a, [r[a] for r in rows]))):
                rules.append(dict(id=f'R{len(rules)+1}', attr=a, text=t))
        json.dump(rules, open(f'{out}/dkb_sample_draft.json', 'w'), indent=1, ensure_ascii=False)
    else:
        cl = json.load(open(f'{out}/cl.json'))
        keep = json.load(open(f'{out}/preservation_values.json'))
        md = ["# RQ2 review sheet\nFor each rule: (1) consistency - does any correction contradict it? "
              "(2) preservation - would it change any of the correct values? Then accept / revise / reject.\n"]
        for a in ATTRS:
            corr = [e for e in cl if e['attr'] == a]
            if not corr: continue
            rs = ask(client, prompt_corr(a, corr))
            md.append(f"\n## {a}\nCorrections:\n" + "".join(f"- `{e['dirty']}` -> `{e['clean']}`\n" for e in corr))
            md.append("Correct values (preservation):\n" + ", ".join(f"`{v}`" for v in keep.get(a, [])) + "\n")
            for j, t in enumerate(rs):
                rid = f'A{len(rules)+1}'
                rules.append(dict(id=rid, attr=a, text=t))
                md.append(f"- **{rid}** {t}\n  - consistency: ☐ ok ☐ contradicted by ...\n"
                          f"  - preservation: ☐ ok ☐ would change ...\n  - decision: ☐ accept ☐ revise ☐ reject\n")
        json.dump(rules, open(f'{out}/dkb_acquired_draft.json', 'w'), indent=1, ensure_ascii=False)
        open(f'{out}/rq2_review.md', 'w').write("".join(md))
    print(f'{len(rules)} draft rules written')

if __name__ == '__main__':
    main(*sys.argv[1:])
