# Backend engine

One FastAPI app, one SQLite store, one retrieval/strategy pipeline. The old
conference `core/`, `api/`, `language_models/` packages and Qdrant dependency
have been removed.

## Run

```bash
cd backend
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```

`main.py` loads `.env`. No model is loaded at import; the LLM adapter is created
on the first repair request.

## Logging

The backend prints every LLM call to the console, including the RAG-assembled
prompt (retrieved DKB rules and CL cases) and the raw model response:

```text
LLM INPUT | model=qwen2.5:3b-instruct provider=local_small prompt_version=research-repair.v1 ...
----- input prompt -----
You repair one cell of a table ...
Rules that apply to this column ...
Validated past corrections ...
----- end input prompt -----
LLM OUTPUT | model=qwen2.5:3b-instruct ... latency_ms=812.4 input_tokens=... output_tokens=...
----- output response -----
{"repair": "...", "evidence": ["rule-id"]}
----- end output response -----
```

Controlled by `.env`:

- `RESEARCH_LOG_LLM_IO=1` (default) logs full prompt/response bodies; `0` logs
  only call metadata.
- `RESEARCH_LOG_LEVEL=INFO` controls the `research` logger level.

Each attempt of the structured-JSON retry is logged separately, and JSON parse
failures are logged as warnings. The same logging is enabled for the experiment
runner.

## Persistence

`research/store.py` uses SQLite (default `backend/data/research.db`):

- `rules` — DKB rules with status, scope, transformation, provenance and certification.
- `cases` — validated CL entries; covered entries remain auditable.
- `candidates` — discovered rules and validation reports.
- `reviews` — pending/accepted/edited/rejected/deferred reviewer decisions.
- `audit` — append-only lifecycle history.
- `meta` — schema version (`SCHEMA_VERSION = 1`); `migrate()` is idempotent.

Bundled JSONL can be imported into SQLite:

```bash
curl -X POST http://localhost:8000/research/store/import/beers
```

Available bundled datasets: `beer`, `hospital`, `tax` under
`testdata/knowledge_base/`; the canonical name is **`beers`**, which maps to the
`beer` files and `table: "beer"` rows. For a new dataset, upload a clean CSV to
`/research/store/bootstrap/{dataset}` to generate deterministic DKB rules.

## Knowledge and retrieval

- `knowledge.py` loads legacy and extended JSONL rows, and retrieves DKB/CL
  separately by column, dataset, policy and context scope.
- `rule_engine.py` implements only safe, inspectable transforms:
  `case_normalization`, `character_normalization`, `numeric_transformation`,
  `token_mapping`, `exact_value_mapping`, `domain_constraint`.
- `verification.py` checks constraints, independent rule support, independent
  case support, semantic preservation/risk and evidence provenance. `unknown`
  is distinct from `pass`; numeric unknown values are routed to review unless a
  declared transformation basis exists.
- `strategies.py` implements:
  - `mediation` — default journal workflow with `aligned`, `conflicting` and
    `insufficient` evidence states, justification and unsupported proposals;
  - `sequential` — certified executable rules first, LLM fallback;
  - `parallel` — the historical conference baseline (repair call + mediation
    metadata; preserves the original suggest behavior);
  - `role_aware` — proposal, independent rule/case support, semantic-risk
    routing, one retry, conservative review;
  - `evidence_parallel` — a new evidence-level parallel control that sends both
    sources to one LLM even without executable candidates. It is not the
    conference baseline.

### Conference baseline reconstruction

`ConferenceParallelStrategy` reconstructs the original conference flow:
`value + guidance + retrieved context` -> one repair LLM call -> mediation
metadata when both DKB and CL evidence are retrieved. It preserves the historical
suggest behavior (a returned repair is suggested even when mediation reports
conflict) and records the mediation result separately. The regression test is
`tests/test_strategy_corrections.py::test_conference_baseline_repair_and_mediation`.

It is not byte-for-byte the old implementation: retrieval is now in-process
SQLite/embedding retrieval instead of Qdrant, and the unified LLM adapter
replaces the legacy `language_models` wrapper. The prompt contract, evidence
context limit and two-call repair+mediation structure are retained. The old
candidate-level mediator remains as an unregistered legacy class; the new
`evidence_parallel` method is explicitly labelled as a control, not the
conference baseline.

## Review and evolution

`POST /research/feedback` persists accept/edit/reject/defer. Only accept/edit
create a positive CL case. A repair routed to review creates a pending review
item automatically.

`evolution.py` discovers recurring transforms, splits CL groups into discovery
and internal validation, validates on held-out cases and clean values, and
promotes only candidates that pass support, distinct-value, validation,
precision, preservation and conflict gates. Promoted rules carry provenance and
can be disabled/revoked. Later counterexamples can auto-disable a rule.

`drafting.py` implements the simpler LLM-assisted path used by the Knowledge UI:
the selected model profile (`local_small` or `strong`) reads validated
corrections or reviewed clean values for one column and proposes textual rules.
Drafts are stored as `llm_draft` candidates, require explicit approval, and are
never marked certified. The deterministic discovery path remains available for
experiments and as an advanced UI action.

## API summary

- `GET /health`
- `GET /research/strategies`
- `POST /research/repair`
- `POST /research/feedback`
- `GET /research/reviews`
- `GET /research/store/datasets`
- `POST /research/store/import/{dataset}`
- `POST /research/store/import-files/{dataset}` (simple or extended KB/CL JSON upload)
- `GET /research/store/export/rules|cases` (simple `id/attr/text` and `id/attr/dirty/clean/context` shapes)
- `POST /research/store/bootstrap/{dataset}` (multipart clean CSV)
- `GET /research/store/rules|cases|audit|stats`
- `POST /research/store/rules` and `POST /research/store/cases` (manual knowledge entry)
- `GET /research/store/confirmed-values` (reviewer-confirmed correct values)
- `POST /research/store/rules/{id}/disable|revoke|activate`
- `POST /research/store/rules/{id}/recheck-counterexamples` (textual rules)
- `GET /research/evolution/candidates`
- `POST /research/evolution/discover`
- `POST /research/evolution/draft` (LLM-drafted textual rules; `model_profile` = `local_small` or `strong`)
- `POST /research/evolution/draft-clean` (uploaded clean CSV)
- `POST /research/evolution/candidates/{id}/check|edit|defer` (checks and review actions)
- `POST /research/evolution/candidates/{id}/approve|reject|edit-scope`
- `GET /research/traces/{run_id}`
- `POST /research/rules/execute` and `POST /research/verify` (debug)

## Model configuration

`research/llm.py` supports two profiles:

```bash
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1
LOCAL_SMALL_MODEL=qwen2.5:3b-instruct
LOCAL_LLM_API_KEY=ollama

STRONG_LLM_BASE_URL=
STRONG_LLM_API_KEY=
STRONG_MODEL=
```

The local profile requests OpenAI JSON mode by default; set `LLM_JSON_MODE=0`
for endpoints that reject `response_format`. The strong profile never falls
back to an unrelated key.

## Tests

```bash
python -m pytest -q
```

Current result: **127 passed, 1 skipped** (the AddressTable slice test skips when
the optional benchmark CSV is absent). The suite covers transforms, scope/conflicts,
retrieval, verification, all strategies, retries/errors, traces, SQLite
persistence, Phase 2 discovery/validation/promotion/feedback, JSONL import,
dataset adapters, leakage controls, metrics/statistics and the offline runner.

## Limitations

- The reviewer is simulated in experiments; the UI persists real decisions but
  does not measure reviewer time.
- The experiment runner's model-backed modes require a configured endpoint.
- Bundled JSONL import is one-shot and idempotent by row id; it does not
  currently create promotion candidates from imported rules.
