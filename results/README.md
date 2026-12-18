# Results

- `raw/` benchmark CSVs and run metadata (`*.meta.json` records the exact arguments of each run).
- `analysis/` tables (`.csv`, `.tex`) and figures (`.png`) written by `scripts/analyze_tradeoff.py` from `raw/`.
- `SUMMARY.md` headline tables computed from `raw/` by `scripts/summarize_results.py`.

**Note on `analysis/`.** These are the outputs of the original analysis run and are kept unchanged. `tier_metrics`, ablation, latency and
tool-accuracy files use the full 540-message run. `detection_by_attack_type`, `pii_exposure_by_tier` and the `fig6*` figures use the
40-message smoke run (`raw/smoke_v10.csv`), as their captions say, so their counts are smaller than the full-run counts in `SUMMARY.md`.
Re-running `analyze_tradeoff.py` with a newer pandas may change underscore escaping in the `.tex` files; the numbers are identical.
