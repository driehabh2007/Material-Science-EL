# LPBF porosity screening — Material Science EL, Batch 7

Predicts **relative density (RD)** for laser powder-bed-fusion settings for **316L stainless steel**, and reports a screening score for RD ≥ 98 %. Porosity is derived as `100 − RD`; it is not a separate measured target. The model is trained on 112 literature samples (Barrionuevo et al., 2021; see `data/DATA_DICTIONARY.md`).

## 1. Quick start
```bash
python -m venv venv && venv\Scripts\activate     # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt                    # (requirements-tested.txt = exact versions used for the report)
streamlit run app/app.py                           # dashboard  (Windows: double-click run_app.bat)
run_all.bat                                        # regenerate core results/model/figures (Mac/Linux: ./run_all.sh), ~3-5 min
```
If the saved model file was written by a different xgboost/scikit-learn version, the dashboard retrains automatically at start-up (a few seconds).
On Windows, `run_app.bat` can also create the `venv` environment and install `requirements.txt` on first launch; keep its window open while using the dashboard. Extract the ZIP before running any project files.
## 2. Layout
`data/` raw file, cleaned CSV, data dictionary · `src/` preprocessing, models, evaluation, screening, sensitivity, artifact generation, optional grouped tuner · `models/` trained models · `results/` CSV tables + `figures/` · `app/app.py` dashboard.

The current model uses the 112-row 316L dataset in `data/raw_DAT.txt`; `data/lpbf_316L_clean.csv` is its generated preprocessing output. No larger 2025 dataset is integrated. Saved model artifacts include a SHA-256 fingerprint of the raw file and are retrained if the fingerprint, target, row count, or feature list no longer matches.

## 3. Integrity checks
Run `python -m unittest discover -s tests -v` from the project root to check raw/clean dataset consistency, derived-feature formulas, model provenance, and finite model outputs. Run `run_all.bat` (or `./run_all.sh`) to regenerate preprocessing, validation outputs, models, and figures before launching the app.

## 4. Headline results (all reproducible from `results/*.csv`)
| | E-only | best multi-parameter |
|---|---|---|
| R², random 5-fold CV | 0.04 | 0.38 (XGBoost +physics) |
| R², held-out proxy block | −0.43 | ≈ 0 (all models ≤ 0) |
| AUC (RD ≥ 98 %), held-out proxy block | 0.43 | 0.77 (XGBoost +physics) |

## 5. Honest limits
112 samples, one alloy, and no verified source-paper IDs. The current `study_block` is a proxy made from contiguous runs of equal powder size; it can merge or split papers incorrectly. Held-out-block results are more informative than random folds, but should not be described as confirmed leave-one-study-out validation. Density only (strength link is an assumed, illustrative exponential knock-down); bulk porosity, not pore size/position; screening aid, not a qualification tool.

## 6. Validation design
Random 5-fold ×5, and leave-one-block-out (blocks = runs of equal powder size in file order). `src/evaluate.py` writes row-level out-of-fold predictions and residuals plus MAE/RMSE/bias summaries by held-out block. The canonical prediction file is `results/oof_predictions_unseen_block.csv`; an older filename is also written for compatibility. Recover paper IDs and use them as groups when possible. Do not report only the random-fold score.

The dashboard shows an empirical residual envelope based on held-out-block errors. It is an exploratory diagnostic, not a calibrated prediction interval. The classifier score is not calibrated as a probability. The validation tab displays cross-validation metrics and residual summaries; the measurement-comparison tab accepts a CSV with `P_W`, `v_mm_s`, `t_mm`, `h_mm`, `powder_um`, and measured `RD_pct` columns.

For a presentation or interface demo, the Measured data tab provides two downloadable CSVs in `data/`: `demo_upload_mixed_density.csv` and `demo_upload_high_density.csv`. They are real rows from the existing training dataset; use them to demonstrate upload behavior only, not to report independent accuracy. See `data/UPLOAD_DEMO_README.md`.

The dashboard appearance selector offers **System default**, **Light**, and **Dark** themes. System default follows the operating system/browser color preference. The selection changes presentation colors only; it does not alter input values, predictions, data files, or model artifacts.

Optional nested tuning (takes longer than the default pipeline): run `python src/tune_grouped.py` from the project root. It compares the current XGBoost settings with a randomized search performed only inside each outer held-out block. It writes `results/tuned_model_comparison.csv`, `results/tuned_oof_predictions_unseen_block.csv`, and `results/tuned_best_params_by_block.json`. Use verified paper IDs as groups when available.

## 7. Upgrade path: larger dataset
The 2025 Barrionuevo, La Fé-Perdomo & Ramos-Grez dataset contains 1,579 samples across multiple commercial alloys and includes additional process and measurement metadata (Sci. Data 12, 375; DOI: 10.1038/s41597-025-04576-x; Harvard Dataverse DOI: 10.7910/DVN/VPBQK8). Before combining it with this project, inspect its schema, filter and report the 316L subset, preserve source-study identifiers, harmonize units and measurement methods, and validate by source study. The total 1,579 rows are not all 316L. Do not treat synthetic or jittered copies of the existing 112 rows as new experimental evidence.

## 8. Practical next steps
1. Recover a paper/source ID for every row and replace the powder-size proxy for group validation.
2. Keep the current RF, XGBoost, and simple-baseline comparisons. If tuning, perform it inside group-aware validation; do not tune against random folds and report that score as unseen-study performance.
3. Prioritize compatible 316L data with source, machine, spot size, scan strategy, atmosphere, and density-measurement method recorded.
4. Build partial-dependence plots from a wrapper that recomputes derived energy features from raw process parameters, and restrict plots to supported data regions.

## 9. Licence and credit
Data file and original scripts: GPL-3.0, repository `GermanOmar/Regressor`. Cite Barrionuevo et al. (2021) when using the data.
