# AstraClean-RAG experiment scripts (simple version)

pip install pandas numpy openai sentence-transformers python-dotenv
Settings in .env: DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL, OLLAMA_URL, LOCAL_MODEL

```bash
# 1 split 30/70 (out/ is optional; from the repo root you can also use ./split.py)
python split.py ./testdata/AddressTable/slice_us_dirty_100.csv ./testdata/AddressTable/slice_us_clean_100.csv
# output defaults to out/<dirty_file_stem>; pass an explicit out dir if you prefer:
python split.py slice_us_dirty_2000.csv slice_us_clean_2000.csv out/addresstable
# 2 Correction Log; the columns given here are saved in columns.json and used by every later script
python make_cl.py out/addresstable --columns road,house_number,postcode,locality,region,country,country_code
# 3 DKB draft -> review by hand -> save as out/addresstable/dkb_sample.json
python make_kb.py out/addresstable --source sample
# 4 run (2 models x 4 configs); try --limit 50 first
python run.py out/addresstable --model local --config full
# run.py prints the full LLM INPUT prompt and LLM OUTPUT response.
# Use --quiet-io to suppress it; the JSONL log always stores prompt/raw/tokens/latency.
# 5 score
python score.py out/addresstable/test_dirty.csv out/addresstable/test_clean.csv out/addresstable/cleaned_local_full.csv --per-column

# RQ2
python make_kb.py out/addresstable --source corrections      # review -> dkb_corrections.json
python run.py out/addresstable --model local --config dkb_acq
```
Optional for split.py: --seed, --knowledge 0.3, --group-by <columns> (keep duplicates on one side), --pad-postcode <column>, --key <column> (auto-uses `id` when dirty/clean row counts differ).
Test without API keys: `make_kb.py ... --mock`, `run.py ... --model mock --limit 50`.
