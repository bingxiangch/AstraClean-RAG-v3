#!/usr/bin/env python3
"""Draft at most one DKB rule per column with an LLM; you review the draft by hand.

    python make_kb.py out/addresstable --source sample      --columns road,...   # prepared DKB (RQ1)
    python make_kb.py out/addresstable --source corrections --columns road,...   # acquired DKB (RQ2)

sample:      draws --rows clean rows from knowledge_clean.csv and shows each column's values to the model.
corrections: shows each column's cl.json entries ("dirty" -> "clean") to the model; never shows it the clean sample.
             The review sheet lists the corrections (consistency check) and up to 20 confirmed correct values
             per column from knowledge rows outside the clean sample (preservation check). You decide.
Writes dkb_<source>_draft.json and review_<source>.md. Review the draft (keep / edit / delete rules),
then save it as dkb_<source>.json. Format: [{"id": "R1", "attr": "road", "text": "..."}]

Model settings come from the environment or a .env file (including backend/.env):
STRONG_MODEL / STRONG_LLM_BASE_URL / STRONG_LLM_API_KEY, or the DEEPSEEK_* equivalents.
Use --mock to test without an API key.
"""
import argparse, json, os, random
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('folder'); ap.add_argument('--source', choices=['sample', 'corrections'], required=True)
ap.add_argument('--columns', default='', help='default: the columns saved by make_cl.py in columns.json'); ap.add_argument('--rows', type=int, default=100)
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--mock', action='store_true')
a = ap.parse_args()
f = Path(a.folder)
cols = a.columns.split(',') if a.columns else json.load(open(f / 'columns.json'))

_env_candidates = [Path.cwd(), *Path.cwd().parents]
# Also look at the app's backend/.env when running from experiments/simple_scripts.
_env_candidates.append(Path(__file__).resolve().parents[2] / 'backend')
_seen_env = set()
for p in _env_candidates:
    if p in _seen_env:
        continue
    _seen_env.add(p)
    if (p / '.env').is_file():
        try:
            from dotenv import load_dotenv; load_dotenv(p / '.env')
        except ImportError: pass
        break


def strong_model_config():
    """Resolve the hosted strong model from backend-style or DeepSeek env names."""
    api_key = (os.getenv('STRONG_LLM_API_KEY') or os.getenv('STRONG_API_KEY')
               or os.getenv('DEEPSEEK_API_KEY'))
    base_url = (os.getenv('STRONG_LLM_BASE_URL') or os.getenv('STRONG_BASE_URL')
                or os.getenv('DEEPSEEK_BASE_URL') or 'https://api.deepseek.com')
    model = (os.getenv('STRONG_MODEL') or os.getenv('DEEPSEEK_MODEL')
             or 'deepseek-v4-flash')
    if not api_key:
        raise SystemExit(
            'strong model is not configured: set STRONG_LLM_API_KEY or DEEPSEEK_API_KEY'
        )
    return model, base_url, api_key

SYSTEM = "You are a data quality analyst. Respond with JSON only."
ASK = ("Propose at most one rule: a single concise statement that {what}. {extra}"
       'Return {{"rules": [<rule text>]}}, or {{"rules": []}} if no reliable convention can be inferred.')

def prompt_sample(col, values):
    vals = "\n".join(f"  {v!r}" for v in values)
    return (f"Column: {col}\nReviewed clean values of this column:\n{vals}\n" +
            ASK.format(what="summarizes the conventions these values support (formats, units, ranges, allowed values, canonical forms)",
                       extra="Do not invent conventions the values do not show. "))

def prompt_corr(col, entries):
    pairs = "\n".join(f"  {e['dirty']!r} -> {e['clean']!r}" for e in entries)
    return (f"Column: {col}\nValidated corrections of this column (dirty -> correct):\n{pairs}\n" +
            ASK.format(what="summarizes the conventions these corrections share",
                       extra="Leave out corrections that reflect a single fact rather than a convention. "))

def ask(prompt):
    if a.mock:
        return [], 'mock'
    from openai import OpenAI
    model, base_url, api_key = strong_model_config()
    cli = OpenAI(base_url=base_url, api_key=api_key)
    r = cli.chat.completions.create(model=model, temperature=0, max_tokens=800,
                                    response_format={"type": "json_object"},
                                    extra_body={"thinking": {"type": "disabled"}},
                                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    text = r.choices[0].message.content
    rules = json.loads(text[text.find('{'): text.rfind('}') + 1]).get('rules', [])
    return [x for x in rules if isinstance(x, str)][:1], r.model

if a.source == 'sample':
    clean = pd.read_csv(f / 'knowledge_clean.csv', dtype=str, keep_default_na=False)
    pick = sorted(random.Random(a.seed).sample(range(len(clean)), min(a.rows, len(clean))))
    sample = clean.iloc[pick]
    sample.to_csv(f / 'dkb_sample_rows.csv', index=False)          # keep the exact rows for the artifact
    material = {col: sample[col].tolist() for col in cols}
else:
    cl = json.load(open(f / 'cl.json'))
    material = {col: [e for e in cl if e['attr'] == col] for col in cols}
    # preservation check material: values confirmed correct (dirty == clean) in the knowledge part,
    # excluding the rows of the clean sample, up to 20 distinct values per column
    kd = pd.read_csv(f / 'knowledge_dirty.csv', dtype=str, keep_default_na=False)
    kc = pd.read_csv(f / 'knowledge_clean.csv', dtype=str, keep_default_na=False)
    skip = set()
    if (f / 'dkb_sample_rows.csv').exists():
        skip = set(pd.read_csv(f / 'dkb_sample_rows.csv', dtype=str, keep_default_na=False).astype(str).agg('|'.join, axis=1))
    rowkey = kc.astype(str).agg('|'.join, axis=1)
    keep = {}
    for col in cols:
        ok = [v for v, same, k in zip(kc[col], kd[col] == kc[col], rowkey) if same and v and k not in skip]
        ok = list(dict.fromkeys(ok)); random.Random(a.seed).shuffle(ok); keep[col] = ok[:20]

draft, md, served = [], [f"# Review: rules drafted from {a.source}\nKeep, edit or delete each rule. "
                         "Keep a rule only if the material below supports it.\n"], None
for col in cols:
    if not material[col]:
        continue
    prompt = prompt_sample(col, material[col]) if a.source == 'sample' else prompt_corr(col, material[col])
    rules, served = ask(prompt)
    md.append(f"\n## {col}\n")
    if a.source == 'corrections':
        md.append("Corrections (consistency: does any of these contradict a rule?):\n" +
                  "".join(f"- `{e['dirty']}` -> `{e['clean']}`\n" for e in material[col]))
        md.append("Confirmed correct values (preservation: would a rule change any of these?):\n" +
                  ", ".join(f"`{v}`" for v in keep[col]) + "\n\nCandidate rules:\n")
    for t in rules:
        draft.append(dict(id=f"R{len(draft)+1}", attr=col, text=t))
        md.append(f"- [ ] **R{len(draft)}** {t}\n")
    print(f'{col}: {len(rules)} rules')

out = f / f'dkb_{a.source}_draft.json'
json.dump(draft, open(out, 'w'), indent=1, ensure_ascii=False)
(f / f'review_{a.source}.md').write_text("".join(md), encoding='utf-8')
print(f'{len(draft)} draft rules -> {out}; served model: {served}')
print(f'review them, then save the kept rules as {f / f"dkb_{a.source}.json"}')