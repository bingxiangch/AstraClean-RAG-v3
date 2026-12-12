# AstraClean-RAG

A single, reproducible prototype for **LLM-assisted tabular data cleaning with rules and cases**.

The system keeps two knowledge sources in one SQLite store:

- **DKB** — scoped domain rules (textual or executable).
- **CL** — validated dirty-to-clean correction cases.

For every cell it retrieves both, runs the journal three-state LLM mediation (`aligned`, `conflicting`, `insufficient`), verifies the proposal, and either suggests the repair or routes it to human review. Accepted/edited decisions become validated cases; reviewers can also confirm that an original value is correct. Recurring corrections support LLM-drafted candidate rules with consistency/preservation checks and explicit approval.

The previous conference-era Qdrant index, cloud-only model path and separate KB/Log Index UI have been removed. The historical conference *parallel mediation* and the earlier deterministic strategies remain available as baselines.

## What is included

- Safe executable rule engine: case/character/numeric/token/exact/domain transforms.
- Separate DKB/CL retrieval with column, dataset, policy and context filtering, defaulting to three entries per source.
- Journal mediation: `mediation` (default), plus `sequential`, `parallel` (historical conference baseline), `evidence_parallel` and `role_aware` baselines.
- Invalid-conflict fallback: a conflict claim that is not backed by a correction for the same dirty value triggers one focused repair retry; genuine conflicts still route to review.
- Independent verification: constraints, case support, semantic preservation, evidence provenance.
- Deterministic unchanged detection: a value that already satisfies executable rules or declared output constraints is marked **Unchanged** without an LLM call.
- Human review queue: accept / edit / reject / confirm-original; only accept/edit enter the CL.
- Validated rule promotion: LLM drafts textual rules from corrections or a clean sample, consistency/preservation checks, edit/recheck/defer/approve, provenance and versioning.
- Guided CL-to-DKB acquisition in the Knowledge page: pick an attribute, inspect its corrections, draft one rule, review the checks and supporting cases, then approve it into the DKB.
- Inspectable knowledge tables: click a DKB rule or CL case row to see description, applicability, provenance, record context and reviewer metadata.
- Clean evidence panel: the selected cell's DKB rules and CL cases are shown side by side, and the first row is selected automatically after a run for a screenshot-ready view.
- Correction-driven executable rule discovery, grouped hold-out validation, promotion gates and rule lifecycle (advanced path).
- Per-cell JSONL decision traces with mediation state and justification.
- Experiment runner for E1–E4 with leakage-controlled splits, knowledge configurations, metrics, statistics and frozen knowledge snapshots.
- One React UI with three pages: **Clean**, **Review**, **Knowledge**.

## Quick start

### 1. Local model

Any OpenAI-compatible endpoint works. Ollama is the simplest:

```bash
ollama serve
ollama pull qwen2.5:3b-instruct
```

### 2. Backend

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Default `.env.example` already points to local Ollama:

```bash
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1
LOCAL_SMALL_MODEL=qwen2.5:3b-instruct
LOCAL_LLM_API_KEY=ollama
```

Start:

```bash
uvicorn main:app --reload
```

API docs: http://localhost:8000/docs

### 3. Frontend

```bash
cd frontend
npm install
npm start
```

Open http://localhost:3000

### 4. Load knowledge

Import a bundled JSONL dataset once:

```bash
curl -X POST http://localhost:8000/research/store/import/beers
```

or use **Knowledge → Import rules and cases**. For a new dataset without bundled JSONL, add correction cases in **Knowledge → Correction History (CL)**, then run **Knowledge → Learn Rules → Generate rules** with either the local or the configured strong model. Review the textual drafts and approve the ones that should enter DKB. The validation-based discovery path remains available as an advanced option and in the experiment runner.

Simple JSON files are supported directly from **Knowledge → Import JSON files**:

```json
[
  {"id": "R1", "attr": "road", "text": "Street types are written in full."}
]
```

```json
[
  {"id": "C1", "attr": "road", "dirty": "Groveland Ave", "clean": "Groveland Avenue",
   "context": {"locality": "Chicago", "region": "Illinois"}}
]
```

The simple format is an import/export boundary; SQLite retains extended fields such as status, transformation, provenance and certification. Simple files can also be named `kb_<dataset>.json` and `cl_<dataset>.json` and imported with `POST /research/store/import/{dataset}`. Export the same shapes with `GET /research/store/export/rules` and `GET /research/store/export/cases`.

Bundled datasets are under `testdata/knowledge_base/` (`beer`, `hospital`, `tax`, `addresstable`); **`beers` is the canonical name for the `beer` files**, and **`addresstable`** maps to the AddressTable knowledge files.

For the AddressTable demo, upload [testdata/AddressTable/slice_us_dirty.csv](testdata/AddressTable/slice_us_dirty.csv) directly and set dataset `addresstable`. The file contains ten real records plus large runs of empty comma rows; the UI filters those automatically. Try target columns:

- `road` — `Hennepin Ave South → Hennepin Avenue South`, `Dorchester Ave → Dorchester Avenue`
- `postcode` — `4011 → 04011`, `78412-3910 → 78412`, and an empty postcode that should route to review
- `region` — `TX → Texas`, `WI → Wisconsin`, `MA → Massachusetts`

The bundled AddressTable knowledge includes a textual road convention, an executable postcode zero-pad rule, and an executable US-state abbreviation mapping. The slice and knowledge derivation are documented in [testdata/AddressTable/README.md](testdata/AddressTable/README.md); the data are CC BY 4.0 and are an excerpt, not the full benchmark.

Then use **Clean**:

1. Upload a CSV.
2. Set the dataset (`addresstable` by default; `beers` is also available).
3. Choose the target column and optional context columns.
4. Optionally enter a one-off instruction / target policy for this run. A lasting convention should instead be saved as a DKB rule in **Knowledge → Domain Rules (DKB)**.
5. Run cleaning. The demo uses the journal three-state mediation; local/strong model and independent DKB/CL top-k values are available in the model/top-k controls.
6. Inspect the retrieved DKB rules, CL cases, mediation state and justification, then accept, edit, reject, or confirm that the original value is correct. A value that already satisfies the machine-checkable rules is shown as **Unchanged** and offers only *Confirm original* / *Edit*, so accepting it cannot create a no-op correction case.
7. Download the corrected CSV.

The Knowledge **Learn Rules** tab supports both LLM drafting from validated corrections and LLM drafting from an uploaded clean CSV. Candidates show consistency/preservation checks and require explicit approval before entering DKB. The earlier validation-based discovery path remains under **Advanced: validated discovery** and in the experiment runner.

## Architecture

```
frontend (React/MUI)
  Clean ── Review ── Knowledge
        │
        ▼
FastAPI /research
  repair ─ feedback/confirm ─ reviews ─ rules/cases ─ candidates/draft ─ import ─ traces
        │
        ▼
SQLite research.db
  rules ─ cases ─ confirmed_values ─ candidates ─ reviews ─ audit
        │
        ▼
rule engine + retrieval + three-state mediation + verification
        │
        ▼
OpenAI-compatible LLM (Ollama / vLLM / hosted)
```

- No Qdrant.
- No separate legacy model registry.
- No duplicate "Data Cleaning" and "Journal Repair" workflows.

## Main API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | health |
| GET | `/research/strategies` | list strategies |
| POST | `/research/repair` | run cleaning for one or more cells |
| POST | `/research/feedback` | persist accept/edit/reject/defer/confirm-original |
| GET | `/research/reviews` | review queue with issue filters |
| GET | `/research/store/datasets` | stored and bundled datasets |
| POST | `/research/store/import/{dataset}` | import bundled JSONL into SQLite |
| POST | `/research/store/bootstrap/{dataset}` | generate deterministic DKB rules from a clean CSV |
| GET | `/research/store/rules` | browse DKB |
| POST | `/research/store/rules` | add a manual rule |
| GET | `/research/store/cases` | browse CL |
| POST | `/research/store/cases` | add a manual correction case |
| GET | `/research/store/confirmed-values` | browse confirmed-correct values |
| GET | `/research/store/stats` | store statistics |
| POST | `/research/store/clear` | delete stored DKB/CL (optionally one dataset and derived tables) |
| GET | `/research/store/audit` | audit history |
| POST | `/research/store/rules/{id}/disable\|revoke\|activate` | rule lifecycle |
| POST | `/research/store/rules/{id}/recheck-counterexamples` | recheck a textual rule against current CL |
| GET | `/research/evolution/candidates` | rule candidates |
| POST | `/research/evolution/discover` | discover/validate candidates (deterministic) |
| POST | `/research/evolution/draft` | draft textual rules from corrections |
| POST | `/research/evolution/draft-clean` | draft textual rules from an uploaded clean CSV |
| POST | `/research/evolution/candidates/{id}/check` | rerun consistency/preservation checks |
| POST | `/research/evolution/candidates/{id}/edit` | edit candidate and rerun checks |
| POST | `/research/evolution/candidates/{id}/defer` | defer candidate review |
| POST | `/research/evolution/candidates/{id}/approve\|reject` | candidate decisions |
| GET | `/research/traces/{run_id}` | per-run JSONL traces |

## Experiments

The experiment runner is included but **real data runs are intentionally left for you to execute**:

```bash
cd backend
python -m research.experiments.runner --mode prepare
python -m research.experiments.runner --mode offline-promotion
python -m research.experiments.runner --mode offline-robustness
python -m research.experiments.runner --mode mock-smoke
```

Model-backed E1/E2:

```bash
python -m research.experiments.runner --mode e1-e2 --profile local_small
```

Paid commercial profiles require explicit `--allow-paid-apis`. Mock metrics are labelled and are not empirical results. See [experiments/README.md](experiments/README.md) and [experiments/RESULTS.md](experiments/RESULTS.md).

The four-step protocol in [experiments/scripts/README.md](experiments/scripts/README.md) provides standalone `prep.py`, `draft_kb.py`, `run.py` and `score.py` scripts for the row-split 30/70 experiment with prepared/acquired DKB and CL evidence configurations.

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest -q          # 137 passed, 1 skipped
```

Frontend:

```bash
cd frontend
npm run build
```

The Playwright UI smoke test is in [frontend/e2e/](frontend/e2e/). It uses a local mock OpenAI-compatible endpoint and is not an empirical experiment.

## Layout

```
backend/
  main.py                 FastAPI app (one router)
  research/
    models.py             schemas
    rule_engine.py        safe transforms, scope, conflicts, inference
    knowledge.py          JSONL loaders, retrieval
    verification.py       constraint/support/semantic/provenance checks
    strategies.py         sequential / parallel / role-aware
    llm.py                OpenAI-compatible + mock adapters
    store.py              SQLite persistence and audit
    evolution.py          discovery, validation, promotion, feedback
    service.py            repair orchestration and traces
    api.py                /research routes
    experiments/          datasets, splits, knowledge builder, metrics, runner
  tests/                  101 backend tests
frontend/
  src/pages/              Clean, Review, Knowledge
  src/api/research.js     one API client
  e2e/                    Playwright smoke test
testdata/                 benchmark CSVs and bundled DKB/CL JSONL
experiments/              runner documentation and result summaries
```

## Limitations

- The UI and API are a research prototype, not a production deployment.
- The experiment runner can execute deterministic/offline modes; model-backed results depend on your configured endpoints.
- The strong-model profile is never called unless explicitly selected and configured.
- The old Qdrant-based workflow and its `system_image` screenshots are not part of the runtime.
