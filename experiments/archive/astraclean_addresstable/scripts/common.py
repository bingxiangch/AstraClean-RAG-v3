"""Prompts, LLM clients and retrieval shared by all steps (prompts follow Appendix A)."""
import json, os, re, time, hashlib

SYSTEM = "You are a data cleaning assistant. You repair one cell of a table at a time.\nRespond with JSON only."

def task_text(cell):
    ctx = "\n".join(f"  {k}: {v}" for k, v in cell['context'].items())
    return (f"Column: {cell['attr']}\n"
            f"Flagged value: \"{cell['dirty']}\"   (an empty value means the value is missing)\n"
            f"Other values in the same record:\n{ctx}\n")

INSTR = ("The flagged value has been identified as erroneous or missing.\n"
         "Provide the correct value for this cell.\n"
         "If the correct value cannot be determined, return null.\n")

MEDIATE = ("Use the rules and corrections above as evidence. State whether they support\n"
           "one repair (aligned), suggest different repairs (conflicting), or are not\n"
           "relevant to this cell (insufficient).\n"
           'Return {"mode": "aligned"|"conflicting"|"insufficient", "repair": <string or null>, '
           '"evidence": [<ids>], "justification": <string>}.\n')

def build_prompt(cell, rules, cases):
    """rules/cases: lists of dicts already retrieved (empty list = source disabled or nothing found)."""
    p = task_text(cell)
    ev = ""
    if rules is not None:
        ev += "Domain rules for this column:\n" + ("".join(f"  [{r['id']}] {r['text']}\n" for r in rules) or "  (none)\n")
    if cases is not None:
        ev += "Previously validated corrections in this column:\n" + (
            "".join(f"  [{e['id']}] \"{e['dirty']}\" -> \"{e['clean']}\"\n" for e in cases) or "  (none)\n")
    p += ev + INSTR
    p += MEDIATE if (rules is not None or cases is not None) else 'Return {"repair": <string or null>}.\n'
    return p

# ---------------------------------------------------------------- LLM clients
MODELS = {
    # local small model via Ollama's OpenAI-compatible endpoint
    'local':  dict(base_url=os.getenv('OLLAMA_URL', 'http://localhost:11434/v1'), api_key='ollama',
                   model=os.getenv('LOCAL_MODEL', 'qwen2.5:3b-instruct')),
    # strong hosted model; set DEEPSEEK_MODEL to the exact pinned version you report in the paper
    'strong': dict(base_url='https://api.deepseek.com', api_key=os.getenv('DEEPSEEK_API_KEY', ''),
                   model=os.getenv('DEEPSEEK_MODEL', 'deepseek-v4-flash')),
}

def make_client(name):
    if name == 'mock':
        return MockClient()
    from openai import OpenAI
    cfg = MODELS[name]
    return OpenAIClient(OpenAI(base_url=cfg['base_url'], api_key=cfg['api_key']), cfg['model'], name)

class OpenAIClient:
    def __init__(self, client, model, name):
        self.c, self.model, self.name = client, model, name
    def __call__(self, system, user, max_tokens=300):
        kw = dict(model=self.model, temperature=0, max_tokens=max_tokens,
                  messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                  response_format={"type": "json_object"})
        if self.name == 'strong':
            # non-thinking mode; check the provider docs for the exact switch of your pinned version
            kw['extra_body'] = {"thinking": {"type": "disabled"}}
        for attempt in range(5):
            try:
                r = self.c.chat.completions.create(**kw)
                return r.choices[0].message.content
            except Exception as e:
                if attempt == 4: return json.dumps({"error": str(e)})
                time.sleep(2 ** attempt)

class MockClient:
    """Offline stand-in used only to test the pipeline; never report its output."""
    def __call__(self, system, user, max_tokens=300):
        m = re.search(r'Flagged value: "(.*)"', user)
        v = m.group(1) if m else ''
        return json.dumps({"mode": "aligned", "repair": v.replace(' Ave', ' Avenue') or None,
                           "evidence": [], "justification": "mock"})

def parse(raw):
    """Returns (repair or None, mode, ok). Malformed output counts as abstention."""
    try:
        s = raw.strip()
        s = s[s.find('{'): s.rfind('}') + 1]
        o = json.loads(s)
    except Exception:
        return None, None, False
    rep = o.get('repair')
    if rep is not None and not isinstance(rep, str):
        rep = str(rep)
    return rep, o.get('mode'), True

# ---------------------------------------------------------------- retrieval
class Retriever:
    """Metadata filter on attribute, then cosine similarity with all-MiniLM-L6-v2 (top-k per source).
    In-memory equivalent of the Qdrant setup of the prototype."""
    def __init__(self, rules, cases, k=3, stub=False):
        self.k, self.stub = k, stub
        self.rules, self.cases = rules, cases
        if not stub:
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.rv = self._emb([f"column: {r['attr']} | rule: {r['text']}" for r in rules])
        # cases are indexed by their problem description, with the same template as the query (CBR convention)
        self.cv = self._emb([self.problem(e['attr'], e['dirty'], e['context']) for e in cases])

    def _emb(self, texts):
        if not texts: return []
        if self.stub:
            return [self._hashvec(t) for t in texts]
        return list(self.m.encode(texts, normalize_embeddings=True))

    @staticmethod
    def _hashvec(t, dim=64):
        import numpy as np
        v = np.zeros(dim)
        for tok in t.lower().split(): v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1
        return v / (np.linalg.norm(v) or 1)

    @staticmethod
    def problem(attr, dirty, context):
        ctx = ", ".join(f"{k}={v}" for k, v in context.items())
        return f"column: {attr} | dirty: {dirty} | context: {ctx}"

    def query(self, cell):
        import numpy as np
        q = self._emb([self.problem(cell['attr'], cell['dirty'], cell['context'])])[0]
        def top(items, vecs):
            idx = [i for i, x in enumerate(items) if x['attr'] == cell['attr']]
            idx.sort(key=lambda i: -float(np.dot(q, vecs[i])))
            out, seen = [], set()
            for i in idx:                     # suppress exact duplicate evidence
                key = (items[i].get('dirty'), items[i].get('clean'), items[i].get('text'))  # identical evidence shown once
                if key in seen: continue
                seen.add(key); out.append(items[i])
                if len(out) == self.k: break
            return out
        return top(self.rules, self.rv), top(self.cases, self.cv)
