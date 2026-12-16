#!/usr/bin/env bash
# Reproduce every number, model and figure from the raw data. Takes ~3-5 minutes on a laptop.
set -e
cd "$(dirname "$0")/src"
python prep.py                # -> data/lpbf_316L_clean.csv
python evaluate.py            # -> results/model_comparison.csv  (random CV + leave-one-study-block-out)
python screening.py           # -> results/screening_classification.csv, gp_calibration.json
python sensitivity.py         # -> results/sensitivity_outlier_rows.csv
python build_artifacts.py     # -> models/, results/figures/*.png, shap_importance.csv
echo "Done. Launch the dashboard with:  streamlit run app/app.py"
