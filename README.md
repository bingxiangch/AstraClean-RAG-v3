# AstraClean-RAG

**A research demo for LLM-assisted tabular data cleaning.** It shows how a language
model can clean one cell at a time using two knowledge sources: a reviewed
**Domain Knowledge Base (DKB)** of conventions and a **Correction Log (CL)** of
validated past repairs. The demo keeps the human in control and also shows how
repeated corrections can be turned into a reusable DKB rule.

> This is a research prototype, not a production data-cleaning system.

![Architecture](docs/images/architecture.png)

## What this demo is for

The demo is meant to show the workflow, not just a final cleaned table:

- **Grounded repair** — the model receives retrieved DKB rules and CL cases, not only
  its own parametric knowledge.
- **Transparent evidence** — the retrieved rule and correction evidence are shown
  side by side for the selected cell.
- **Human authority** — the reviewer accepts, edits, rejects or confirms the original.
- **Cumulative knowledge** — accepted corrections enter the CL; recurring corrections
  can be drafted into a rule and approved into the DKB.

The bundled demo scenario is **AddressTable**, a register of US venue addresses.
Typical repairs are:

| Column | Dirty | Expected |
|---|---|---|
| `road` | `Dorchester Ave` | `Dorchester Avenue` |
| `road` | `Hennepin Ave South` | `Hennepin Avenue South` |
| `postcode` | `2127` | `02127` |
| `region` | `MA` | `Massachusetts` |
| `country` | `US` / `USA` | `United States` |
| `country_code` | *(empty)* | `us` |

## Quick start

Backend:

```bash
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # Ollama by default
uvicorn main:app --reload
```

Frontend:

```bash
cd frontend
npm install
npm start                     # http://localhost:3000
```

The default local model is `qwen2.5:7b-instruct` served by Ollama. A hosted
strong model can be configured through `STRONG_*` or `DEEPSEEK_*` in
`backend/.env`.

## Demo walkthrough

### 1. Import the demo knowledge

Open **Knowledge**. With dataset `addresstable`, click **Import bundled rules and
cases**. This loads the demo DKB and CL into the SQLite store.

### 2. Clean a CSV

Open **Clean**:

1. Upload `testdata/AddressTable/slice_us_dirty.csv` (ten demo records; the UI
   ignores the empty comma-only rows).
2. Set dataset `addresstable`.
3. Select the target column, e.g. `road`.
4. Optionally select context columns and a one-off instruction.
5. Click **Run cleaning**.

The result table shows the original value, the suggested repair and the status.
The first row is selected automatically. The evidence panel below shows the
**DKB rules on the left and the CL cases on the right**, together with the
mediation state and justification.

| Cleaning page | Knowledge page |
|---|---|
| ![Clean](docs/images/cleaning.png) | ![Knowledge](docs/images/knowledge.png) |

### 3. Review the repair

For each row, choose:

- **Accept** — the suggested value becomes part of the corrected CSV and a CL case.
- **Edit** — enter a different value and record the edited decision.
- **Reject** — the original value is kept.
- **Confirm original** — the original was already correct; this goes to
  `confirmed_values`, not the CL.

Unchanged rows (where the suggested value equals the original) only offer
**Confirm original** / **Edit**. The corrected table can be downloaded as CSV.

### 4. Use the review queue

Cells routed to review appear under **Review**. You can accept, edit or confirm
them there as well.

### 5. Learn a rule from corrections

Open **Knowledge → Correction History (CL)** and click **Learn rule from
corrections**:

1. Choose a column (for the demo, `region`).
2. Draft one rule from that column's corrections.
3. Inspect the rule, its supporting cases, and the consistency/preservation checks.
4. Approve the rule; it appears immediately under **Domain Rules (DKB)**.

This is the CL-to-DKB acquisition path shown in the knowledge page screenshot.

### 6. Clear and import your own knowledge

**Knowledge → Clear stored knowledge** removes stored DKB rules and CL cases
for the selected dataset (optionally all datasets). Bundled JSONL files and the
audit history are not deleted. You can then import your own KB/CL JSON files:

```json
[{"id": "R1", "attr": "road", "text": "Street types are written in full."}]
```

```json
[{"id": "C1", "attr": "road", "dirty": "Ave", "clean": "Avenue"}]
```

## Repository layout

```text
backend/                 FastAPI, research engine, SQLite store
frontend/                React UI: Clean / Review / Knowledge
testdata/                demo CSVs and bundled DKB/CL JSONL
experiments/             experiment scripts and generated-run instructions
docs/images/             architecture and UI screenshots
docs/README_full.md      detailed original README
```

Generated experiment outputs live under `experiments/simple_scripts/out/` and are
not committed. They are described in [experiments/simple_scripts/README.md](experiments/simple_scripts/README.md)
and [docs/README_full.md](docs/README_full.md).

## Notes

- The app store is `backend/data/research.db`; traces are written to
  `backend/data/traces/`.
- The demo is a research prototype: the model suggestions are evidence-backed
  proposals, not automatic corrections. Review remains the final step.
- The empirical experiment protocol and result tables are kept separate from this
  demo README; see the `experiments/` directory.
