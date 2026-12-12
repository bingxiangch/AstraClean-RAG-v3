# AstraClean-RAG experiments on AddressTable (US slice, 2,000 rows)

Requirements: Python 3.10+, `pip install pandas numpy openai sentence-transformers`,
Ollama with `ollama pull qwen2.5:3b-instruct`, and a DeepSeek API key.

```
export DEEPSEEK_API_KEY=...            # strong model
export DEEPSEEK_MODEL=<pinned version> # report this exact name in the paper
cd scripts
```

| Step | Command | Output |
|---|---|---|
| 1 Prepare (already done, in `out/`) | `python prep.py ../data/clean.csv ../data/dirty.csv ../out` | cells.jsonl, split, CL, DKB rows, pilot ids, Table 1 counts |
| 2 Draft DKB from clean sample | `python draft_rules.py sample ../out` | dkb_sample_draft.json → review → **save as dkb_sample.json** |
| 3 Pilot (both models) | `python run.py --out ../out --model local --subset pilot` and `--model strong` | results_*_pilot.jsonl |
| 3b Check pilot | `python score.py --out ../out --subset pilot` | look at parse_fail, then freeze prompts |
| 4 RQ1 | `python run.py --out ../out --model local --subset test` and `--model strong` | results_*_test.jsonl (resumable) |
| 5 Score RQ1 | `python score.py --out ../out --subset test` | Table 2 column, conflict rates, situation shares, examples_*.csv |
| 6 RQ2 draft from corrections | `python draft_rules.py corrections ../out` | dkb_acquired_draft.json + rq2_review.md → fill the sheet → **save accepted rules as dkb_acquired.json** |
| 7 RQ2 run | `python run.py --out ../out --model local --subset test --configs dkb_acq` | added to results_local_test.jsonl |
| 8 Score again | `python score.py --out ../out --subset test` | Table 3 row |

Notes
- Postcodes lost their leading zeros in both CSV files (Excel); `prep.py` pads 3-4 digit postcodes to 5 in both.
- All calls are cached in the results files; re-running a command only makes the missing calls.
- `--limit 20` runs a small subset; `--model mock --stub-embed` tests the pipeline offline (never report mock output).
- The DeepSeek non-thinking switch in `common.py` (`extra_body`) must be checked against the docs of your pinned version.

## File formats
`out/cl.json` (generated, 70 entries):
```json
{"id": "C2", "attr": "road", "dirty": "Studebaker Rd", "clean": "Studebaker Road",
 "context": {"house_number": "18303", "postcode": "90703", "locality": "Cerritos", "region": "CA", "country": "US", "country_code": "us"}}
```
`out/dkb_sample.json` and `out/dkb_acquired.json` (written by you after review):
```json
{"id": "R1", "attr": "road", "text": "Street types and directions are written in full."}
```
`out/cl_sources.json` maps each CL id to its source cell (for leakage checks only; not used by the system).
Retrieval indexes CL entries by `column | dirty | context`, the same template as the query; the prompt shows `"dirty" -> "clean"`.
Edit these JSON files in a text editor, never in Excel.
