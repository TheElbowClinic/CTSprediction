# CTSprediction

Code for the development and internal validation of prediction models for **surgical deferral** and **global rating of change (GROC)** at six months in people waitlisted for carpal tunnel syndrome (CTS) surgery. This is a secondary analysis of a multicentre randomised trial comparing conservative care (education, splinting and home exercises) with waitlist control.

## Contents

| File | Purpose |
|---|---|
| `cts_prediction_pipeline.py` | Full analysis: model fitting, repeated cross-validation, bootstrap optimism correction, permutation test, sensitivity analyses, decision curve, sample-size calculation, figures and output tables |
| `supplementary_figures.py` | Supplementary Figures S1 (correlations between candidate predictors) and S2 (BCTQ symptom severity by electrodiagnostic grade) |
| `requirements.txt` | Python package versions used for the published analysis |

## Models

- **Pre-specified ridge model (primary):** electrodiagnostic grade (Canterbury scale), BCTQ symptom severity, trial arm (conservative care vs waitlist control) and willingness to undergo surgery; logistic regression for deferral, linear regression for GROC.
- **LASSO:** all 13 candidate predictor terms.
- **Boruta:** predictor selection within each training fold, followed by unpenalised regression.
- **Naive models:** training-fold event rate or mean, for comparison.

Imputation, scaling, penalty tuning and predictor selection are all fitted within each training fold, so held-out participants never inform any fitted step.

## Data

The participant data are **not** included in this repository. The scripts expect an Excel file with the variables named in `load_data()` in `cts_prediction_pipeline.py`. Place it in this folder under the name given in `DATA_FILE`, or point to it with an environment variable:

```bash
export CTS_DATA="/path/to/data.xlsx"      # macOS / Linux
set CTS_DATA=C:\path\to\data.xlsx          # Windows (cmd)
```

## Running

```bash
pip install -r requirements.txt

python cts_prediction_pipeline.py --outcome deferral
python cts_prediction_pipeline.py --outcome groc
python supplementary_figures.py
```

Default settings match the published analysis: 50 repeats of 5-fold cross-validation (10 for Boruta), 200 bootstrap resamples and 200 permutations. Use `--jobs N` to run on N processor cores, and `--skip-boruta` for a faster run without the Boruta model.

Results are written to `revision_outputs/deferral/` and `revision_outputs/groc/`: a `summary.md` report, CSV tables (cross-validated performance, optimism correction, permutation test, final model coefficients, selection frequencies, sensitivity analyses, performance by trial arm, decision curve, sample size) and the figures. The outputs contain participant-level predictions and are excluded from the repository by `.gitignore`.

## Citation

[Citation to be added on publication.]
