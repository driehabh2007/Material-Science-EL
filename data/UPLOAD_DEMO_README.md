# Presentation CSV samples

Use these files to demonstrate the dashboard's **Measured data** upload section:

- `demo_upload_mixed_density.csv` — 9 source rows spanning measured relative density from 91.2% to 99.9%.
- `demo_upload_high_density.csv` — 12 higher-density source rows spanning 98.0% to 99.9%.

Both files use the exact upload schema: `P_W`, `v_mm_s`, `t_mm`, `h_mm`, `powder_um`, and `RD_pct`. Every row is taken from `lpbf_316L_clean.csv`; no synthetic values were added. The examples are included so the upload, prediction, metric, table, and download workflow can be demonstrated without preparing files on the day.

**Evaluation caveat:** these rows are part of the 112-row dataset used to train the saved model. The resulting comparison is therefore an interface demonstration, not an independent accuracy estimate. Use held-out data with verified source-study IDs for model evaluation. See `DATA_DICTIONARY.md` for source and field details.
