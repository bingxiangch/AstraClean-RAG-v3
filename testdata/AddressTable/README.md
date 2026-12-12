# AddressTable slice (demo input)

This directory contains the AddressTable US slice that is uploaded directly in
the demo.

- Source: AddressTable, Zenodo release `v1.0-2026-06-26`, CC BY 4.0
  (`doi:10.5281/zenodo.20841898`), described in the accompanying paper.
- `slice_us_dirty.csv` — the ten-record demo input for **Clean**, padded with
  empty comma-only rows. The UI filters those blank rows automatically; no
  preprocessing is needed.
- `slice_us_dirty_100.csv` — the 100-row dirty slice used by the experiment
  runner, paired with `slice_us_clean.csv` by `id`.
- `slice_us_clean.csv` — the 100-row aligned reference records.
- `slice_us_dirty_2000.csv` / `slice_us_clean_2000.csv` — the larger slice.

Matching knowledge:

- `../knowledge_base/domain_kb_addresstable.jsonl` — four rules: a textual road
  convention with a machine-checkable output regex (expanded street types and
  directionals, title case, no trailing period), an executable postcode
  zero-pad rule, an executable US-state abbreviation mapping, and a textual
  state rule.
- `../knowledge_base/history_log_addresstable.jsonl` — 16 validated corrections
  derived from the ten records (road: 7, postcode: 4, region: 5), labelled
  `oracle_simulation`.

With only ten records, the default promotion gates are expected to reject most
candidates; this slice is intended for the cleaning/evidence/review demo, not
for demonstrating statistically meaningful rule promotion. Use the full
AddressTable release if you want a larger promotion study.
