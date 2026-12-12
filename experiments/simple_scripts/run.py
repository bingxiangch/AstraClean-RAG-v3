#!/usr/bin/env python3
"""Clean the test part with one model and one configuration; writes a cleaned CSV.

    python run.py out/addresstable --columns road,... --model local  --config llm
    python run.py out/addresstable --columns road,... --model strong --config full
configs:  llm | dkb (dkb_sample_draft.json) | cl (cl.json) | full (both) | dkb_acq (dkb_corrections.json)
          cl_large (cl_large.json) | full_acq (dkb_acquisition_20.json + cl.json)
models:   local (Ollama, LOCAL_MODEL) | strong (DeepSeek, DEEPSEEK_MODEL) | mock (offline test)

Which cells to repair: cells where test_dirty != test_clean (errors are given, as in the paper);
the clean value itself is never shown to the model.
Output: cleaned_<model>_<config>.csv  (test_dirty with the repairs filled in; abstentions keep the dirty value)
        log_<model>_<config>.jsonl    (one line per cell: prompt, raw answer, mode, evidence ids, served model)
The log doubles as a cache: rerunning the same command only calls the model for cells not yet logged.
Settings: environment or .env (DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL, OLLAMA_URL, LOCAL_MODEL).
"""
import argparse, json, os, re, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('folder'); ap.add_argument('--columns', default='', help='default: the columns saved by make_cl.py in columns.json')
ap.add_argument('--model', choices=['local', 'strong', 'mock'], required=True)
ap.add_argument('--config', choices=['llm', 'dkb', 'cl', 'full', 'dkb_acq', 'cl_large', 'full_acq'], required=True)
ap.add_argument('--k', type=int, default=3, help='entries retrieved per source')
ap.add_argument('--limit', type=int, default=0, help='only the first N cells (quick test)')
ap.add_argument('--quiet-io', action='store_true', help='do not print prompts and raw responses')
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

# ------------------------------------------------------------------ prompts (Appendix A of the paper)
# Common prompt shared by every configuration.
SYSTEM = ("You are a tabular data cleaning assistant.\n"
          "Respond with JSON only.")
INSTR = ("The given cell contains an incorrect, inconsistent, or missing value. "
         "Use your knowledge and the available record context to infer the most likely correct value.\n"
         "Consider semantic correctness, unit conversion, value normalization, formatting consistency, "
         "and missing-value representation where applicable.\n"
         "Return the corrected value in the \"repair\" field as a string. "
         "If the correct value cannot be reasonably determined, return null.\n")
MEDIATE = ("Use the rules and corrections above as evidence. State whether they support\n"
           "one repair (aligned), suggest different repairs (conflicting), or are not\n"
           "relevant to this cell (insufficient).\n"
           'Return {"mode": "aligned"|"conflicting"|"insufficient", "repair": <string or null>, '
           '"evidence": [<ids>], "justification": <string>}.\n')

def build_prompt(attr, dirty, ctx, rules, cases):
    p = (f"Column: {attr}\nFlagged value: \"{dirty}\"   (an empty value means the value is missing)\n"
         "Other values in the same record:\n" + "".join(f"  {k}: {v}\n" for k, v in ctx.items()))
    if rules is not None:
        p += "Domain rules for this column:\n" + ("".join(f"  [{r['id']}] {r['text']}\n" for r in rules) or "  (none)\n")
    if cases is not None:
        p += "Previously validated corrections in this column:\n" + (
            "".join(f"  [{e['id']}] \"{e['dirty']}\" -> \"{e['clean']}\"\n" for e in cases) or "  (none)\n")
    p += INSTR
    return p + (MEDIATE if (rules is not None or cases is not None) else 'Return {"repair": <string or null>}.\n')

# ------------------------------------------------------------------ knowledge + retrieval
def load(name):
    p = f / name
    if not p.exists(): raise SystemExit(f'{p} not found')
    return json.load(open(p))
use_rules = {'dkb': 'dkb_sample_draft.json', 'full': 'dkb_sample_draft.json', 'dkb_acq': 'dkb_corrections.json', 'full_acq': 'dkb_acquisition_20.json'}.get(a.config)
rules = load(use_rules) if use_rules else None
use_cases = {'cl': 'cl.json', 'full': 'cl.json', 'cl_large': 'cl_large.json', 'full_acq': 'cl.json'}.get(a.config)
cases = load(use_cases) if use_cases else None

def problem(attr, dirty, ctx):   # same text for the query and for indexing CL entries
    return f"column: {attr} | dirty: {dirty} | context: " + ", ".join(f"{k}={v}" for k, v in ctx.items())

embed = None
if rules or cases:
    if a.model == 'mock':
        def embed(texts):   # offline stand-in: hashed bag of words
            out = np.zeros((len(texts), 256))
            for i, t in enumerate(texts):
                for w in t.lower().split(): out[i, hash(w) % 256] += 1
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1)
    else:
        from sentence_transformers import SentenceTransformer
        _m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        embed = lambda texts: _m.encode(texts, normalize_embeddings=True)
rule_vec = embed([f"column: {r['attr']} | rule: {r['text']}" for r in rules]) if rules else None
case_vec = embed([problem(e['attr'], e['dirty'], e['context']) for e in cases]) if cases else None

def top(items, vecs, q, attr, key):
    idx = sorted((i for i, x in enumerate(items) if x['attr'] == attr), key=lambda i: -float(vecs[i] @ q))
    out, seen = [], set()
    for i in idx:                                   # identical evidence is shown once
        if key(items[i]) in seen: continue
        seen.add(key(items[i])); out.append(items[i])
        if len(out) == a.k: break
    return out

# ------------------------------------------------------------------ model
def make_model():
    if a.model == 'mock':
        return lambda prompt: (json.dumps({"mode": "aligned", "repair": None, "evidence": []}), 'mock', None, 0.0)
    from openai import OpenAI
    if a.model == 'local':
        cli = OpenAI(base_url=os.getenv('OLLAMA_URL', 'http://localhost:11434/v1'), api_key='ollama')
        name, extra = os.getenv('LOCAL_MODEL', 'qwen2.5:7b-instruct'), {}
    else:
        api_key = (os.getenv('STRONG_LLM_API_KEY') or os.getenv('STRONG_API_KEY')
                   or os.getenv('DEEPSEEK_API_KEY'))
        base_url = (os.getenv('STRONG_LLM_BASE_URL') or os.getenv('STRONG_BASE_URL')
                    or os.getenv('DEEPSEEK_BASE_URL') or 'https://api.deepseek.com')
        name = (os.getenv('STRONG_MODEL') or os.getenv('DEEPSEEK_MODEL')
                or 'deepseek-v4-flash')
        if not api_key:
            raise SystemExit(
                'strong model is not configured: set STRONG_LLM_API_KEY or DEEPSEEK_API_KEY'
            )
        cli = OpenAI(base_url=base_url, api_key=api_key)
        extra = {"thinking": {"type": "disabled"}}

    def call(prompt):
        for attempt in range(5):
            started = time.perf_counter()
            try:
                r = cli.chat.completions.create(model=name, temperature=0, max_tokens=300, extra_body=extra or None,
                                                response_format={"type": "json_object"},
                                                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
                latency_ms = (time.perf_counter() - started) * 1000.0
                return (r.choices[0].message.content or ""), r.model, getattr(r, 'usage', None), latency_ms
            except Exception as e:
                latency_ms = (time.perf_counter() - started) * 1000.0
                print(f'[LLM ERROR] model={name} attempt={attempt + 1}/5 latency_ms={latency_ms:.1f} error={type(e).__name__}: {e}', flush=True)
                if attempt == 4:
                    return json.dumps({"error": str(e)}), None, None, latency_ms
                time.sleep(2 ** attempt)

    return call


model = make_model()


def log_llm_io(cell_id, config, model_label, served, prompt, raw, usage, latency_ms):
    if a.quiet_io:
        return
    input_tokens = getattr(usage, 'prompt_tokens', None) if usage is not None else None
    output_tokens = getattr(usage, 'completion_tokens', None) if usage is not None else None
    print('=' * 78, flush=True)
    print(f'[LLM INPUT] model={model_label} served={served} config={config} cell={cell_id}', flush=True)
    print('----- system -----', flush=True)
    print(SYSTEM, flush=True)
    print('----- input prompt -----', flush=True)
    print(prompt, flush=True)
    print('----- end input prompt -----', flush=True)
    print(f'[LLM OUTPUT] served={served} latency_ms={latency_ms:.1f} '
          f'input_tokens={input_tokens} output_tokens={output_tokens}', flush=True)
    print('----- output response -----', flush=True)
    print(raw, flush=True)
    print('----- end output response -----', flush=True)
    print('=' * 78, flush=True)


def parse(raw):
    """-> (repair or None, mode, parsed). Null, unparseable and conflicting answers are abstentions."""
    try:
        o = json.loads(raw[raw.find('{'): raw.rfind('}') + 1])
    except Exception:
        return None, None, False
    rep, mode = o.get('repair'), o.get('mode')
    if rep is not None and not isinstance(rep, str):
        rep = str(rep)
    if mode == 'conflicting':
        rep = None
    return rep, mode, True


# ------------------------------------------------------------------ clean the test part
dirty = pd.read_csv(f / 'test_dirty.csv', dtype=str, keep_default_na=False)
clean = pd.read_csv(f / 'test_clean.csv', dtype=str, keep_default_na=False)
rows = json.load(open(f / 'split.json'))['test_row_numbers']
cells = [(i, c) for i in range(len(dirty)) for c in cols if dirty.at[i, c] != clean.at[i, c]]
if a.limit:
    cells = cells[:a.limit]

log_path = f / f'log_{a.model}_{a.config}.jsonl'
done = {}
if log_path.exists():
    for line in open(log_path):
        r = json.loads(line)
        done[r['cell']] = r

cleaned = dirty.copy()
with open(log_path, 'a') as log:
    for n, (i, c) in enumerate(cells, 1):
        cell_id = f'{rows[i]}:{c}'
        if cell_id not in done:
            ctx = {k: dirty.at[i, k] for k in cols if k != c}
            q = embed([problem(c, dirty.at[i, c], ctx)])[0] if embed else None
            R = top(rules, rule_vec, q, c, lambda r: r['text']) if rules is not None else None
            K = top(cases, case_vec, q, c, lambda e: (e['dirty'], e['clean'])) if cases is not None else None
            prompt = build_prompt(c, dirty.at[i, c], ctx, R, K)
            raw, served, usage, latency_ms = model(prompt)
            log_llm_io(cell_id, a.config, a.model, served, prompt, raw, usage, latency_ms)
            rep, mode, ok = parse(raw)
            if not a.quiet_io:
                print(f'[PARSED] cell={cell_id} mode={mode!r} repair={rep!r} parsed={ok}', flush=True)
            input_tokens = getattr(usage, 'prompt_tokens', None) if usage is not None else None
            output_tokens = getattr(usage, 'completion_tokens', None) if usage is not None else None
            done[cell_id] = dict(cell=cell_id, row=rows[i], attr=c, dirty=dirty.at[i, c], repair=rep, mode=mode,
                                 parsed=ok, rule_ids=[r['id'] for r in R or []], case_ids=[e['id'] for e in K or []],
                                 model=a.model, served_model=served, config=a.config, prompt=prompt, raw=raw,
                                 latency_ms=round(latency_ms, 3), input_tokens=input_tokens, output_tokens=output_tokens)
            log.write(json.dumps(done[cell_id], ensure_ascii=False) + '\n')
            log.flush()
        if done[cell_id]['repair'] is not None:
            cleaned.at[i, c] = done[cell_id]['repair']
        if n % 200 == 0:
            print(f'{n}/{len(cells)}')

out = f / f'cleaned_{a.model}_{a.config}.csv'
cleaned.to_csv(out, index=False)
print(f'{len(cells)} cells -> {out}')