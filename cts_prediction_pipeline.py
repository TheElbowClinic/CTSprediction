"""
Prediction of surgical deferral and global rating of change (GROC) at six months
in people waitlisted for carpal tunnel surgery: model development and internal validation.

Secondary analysis of a multicentre randomised trial (conservative care vs waitlist control).

Models (one global model per training fold)
-------------------------------------------
  - naive          : training-fold event rate (deferral) or mean (GROC)
  - prespec_ridge  : four pre-specified predictors, ridge (L2) regression,
                     penalty tuned by inner 5-fold cross-validation (primary model)
  - lasso_all      : all 13 candidate predictor terms, LASSO (L1) regression,
                     penalty tuned by inner 5-fold cross-validation
  - boruta_lr      : Boruta selection within each training fold, then unpenalised regression

Every data-dependent step (imputation, scaling, penalty tuning, Boruta selection) is fitted
inside each training fold only, using scikit-learn Pipelines.

Validation and performance
--------------------------
  - 50 repeats of (stratified) 5-fold cross-validation (10 repeats for Boruta)
  - Deferral: AUC, Brier and scaled Brier, calibration-in-the-large and slope, sensitivity,
    specificity, PPV, NPV, likelihood ratios, accuracy, Youden index (threshold = prevalence),
    per-repeat distribution of threshold metrics, McNemar test vs naive, decision-curve analysis
  - GROC: MAE, RMSE, out-of-sample R^2 (relative to the naive model), calibration slope
    (pooled and within test folds), paired comparisons vs naive
  - Harrell bootstrap optimism correction (penalty re-tuned, and with the penalty fixed)
  - Label-permutation test (whole pipeline re-run on shuffled outcomes)
  - Predictor selection frequency across folds and bootstrap samples
  - Final models fitted to all data, coefficients on the original scale with bootstrap intervals
  - Performance by trial arm; ridge models without trial arm and/or willingness to undergo surgery
  - Minimum sample size (Riley et al., BMJ 2020;368:m441)

Usage
-----
    python cts_prediction_pipeline.py --outcome deferral
    python cts_prediction_pipeline.py --outcome groc
Options: --repeats 50 --repeats-boruta 10 --n-boot 200 --n-perm 200 --skip-boruta --jobs N

The data file is not included. By default it is read from the file named in DATA_FILE in this
folder; set the environment variable CTS_DATA to use another path.
Outputs are written to ./revision_outputs/<outcome>/.
"""

import argparse
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy import stats

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import (LogisticRegression, LogisticRegressionCV,
                                  LinearRegression, LassoCV, RidgeCV)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from boruta import BorutaPy
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar

warnings.filterwarnings("ignore")

SEED = 42

# Short names used in figure legends
MODEL_LABELS = {"prespec_ridge": "Ridge", "lasso_all": "LASSO", "boruta_lr": "Boruta"}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.environ.get("CTS_DATA", os.path.join(HERE, "! 03 COMBINEDsomeVARIABLESnumerical.xlsx"))

# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
NICE = {
    "arm_conservative": "Conservative care (vs waitlist control)",
    "female": "Female sex",
    "age": "Age (years)",
    "right_handed": "Right handed",
    "bilateral": "Bilateral symptoms",
    "symptom_years": "Symptom duration (years)",
    "emp_office": "Employment: light/sedentary (vs none)",
    "emp_sales": "Employment: sales/service (vs none)",
    "emp_manual": "Employment: manual (vs none)",
    "bctq_sss": "BCTQ symptom severity (1-5)",
    "ncs_grade": "Electrodiagnostic grade (Canterbury)",
    "wants_surgery": "Willing to undergo surgery",
    "spread": "Proximal symptom spread (0-3)",
}
BASELINE_ALL = ["arm_conservative", "female", "age", "right_handed", "bilateral",
                "symptom_years", "emp_office", "emp_sales", "emp_manual",
                "bctq_sss", "ncs_grade", "wants_surgery", "spread"]
# Literature-based predictors named a priori in the manuscript (Methods, Predictors)
PRESPEC_BASELINE = ["ncs_grade", "bctq_sss", "arm_conservative", "wants_surgery"]
TIMEPOINTS = ["enrolment"]  # reassessment (baseline + GROC at 6 weeks) removed


def _ind(s, value):
    """Indicator (s == value) that keeps missing values as missing."""
    return (s == value).astype(float).where(s.notna())


def load_data():
    raw = pd.read_excel(DATA_FILE)
    d = pd.DataFrame(index=raw.index)
    d["participant_row"] = raw.index  # 'sbj' restarts at 1 in each arm, so not unique
    d["arm_conservative"] = _ind(raw["CON1EXP2"], 2)
    d["female"] = raw["SEXF1M0"].astype(float)
    d["age"] = raw["AGE"].astype(float)
    d["right_handed"] = raw["HANDEDR1L0"]
    d["bilateral"] = _ind(raw["HAND_AFFECTEDR1L2B3"], 3)
    d["symptom_years"] = raw["TIME_SINCE_SYMPTOM_ONSETyrs"]
    emp = raw["unemp_ret0Office1Sales_service2Manual3"]
    d["emp_office"] = _ind(emp, 1)
    d["emp_sales"] = _ind(emp, 2)
    d["emp_manual"] = _ind(emp, 3)
    d["bctq_sss"] = raw["BCTQSSS0"]
    d["ncs_grade"] = raw["NCS_G"].astype(float)
    d["wants_surgery"] = raw["PSURGY1N0"]
    d["spread"] = raw["spread0none_0forearm_1upper_2neck_3"].astype(float)
    # 'Adjusted' GROC = raw GROC + 8 (1 = a very great deal worse .. 15 = a very great
    # deal better). Values outside 1..15 are invalid and set to missing (none in GROC24;
    # one GROC6 = 0 existed, sbj 25). Convert back to the -7..+7 scale.
    for src, dst in [("GROC24Adjusted", "groc24")]:
        g = raw[src].where(raw[src].between(1, 15))
        d[dst] = g - 8
    d["deferral"] = 1 - raw["ConvSur24weeksY1N0"]  # event = surgery deferred
    return raw, d


# --------------------------------------------------------------------------
# Model definitions (everything inside a Pipeline -> fitted within each fold)
# --------------------------------------------------------------------------
class BorutaSelector(BaseEstimator, TransformerMixin):
    """Boruta feature selection as a pipeline step (fitted on training fold only)."""

    def __init__(self, task="classification", random_state=SEED):
        self.task = task
        self.random_state = random_state

    def fit(self, X, y):
        if self.task == "classification":
            rf = RandomForestClassifier(n_estimators=200, max_depth=5, n_jobs=1,
                                        random_state=self.random_state)
        else:
            rf = RandomForestRegressor(n_estimators=200, max_depth=5, n_jobs=1,
                                       random_state=self.random_state)
        b = BorutaPy(rf, n_estimators=200, random_state=self.random_state, verbose=0)
        b.fit(np.asarray(X), np.asarray(y))
        support = b.support_.copy()
        if support.sum() == 0:  # fall back to tentative, then to best-ranked feature
            support = b.support_weak_.copy()
        if support.sum() == 0:
            support = b.ranking_ == b.ranking_.min()
        self.support_ = support
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]


def imputer():
    # Predictor-only imputation (outcome never used), fitted on the training fold.
    return IterativeImputer(max_iter=20, random_state=SEED)


def inner_cv(task):
    return (StratifiedKFold(5, shuffle=True, random_state=SEED) if task == "classification"
            else KFold(5, shuffle=True, random_state=SEED))


def make_model(name, task):
    Cs = np.logspace(-3, 2, 30)
    if task == "classification":
        if name == "prespec_ridge":
            est = LogisticRegressionCV(Cs=Cs, cv=inner_cv(task), penalty="l2",
                                       scoring="neg_log_loss", max_iter=5000)
        elif name == "lasso_all":
            est = LogisticRegressionCV(Cs=Cs, cv=inner_cv(task), penalty="l1",
                                       solver="liblinear", intercept_scaling=100,
                                       scoring="neg_log_loss", max_iter=5000,
                                       random_state=SEED)
        elif name == "boruta_lr":
            return Pipeline([("impute", imputer()), ("scale", StandardScaler()),
                             ("select", BorutaSelector("classification")),
                             ("model", LogisticRegression(penalty=None, max_iter=5000))])
        else:
            raise ValueError(name)
    else:
        if name == "prespec_ridge":
            est = RidgeCV(alphas=np.logspace(-3, 3, 30), cv=inner_cv(task))
        elif name == "lasso_all":
            est = LassoCV(cv=inner_cv(task), random_state=SEED, max_iter=50000)
        elif name == "boruta_lr":
            return Pipeline([("impute", imputer()), ("scale", StandardScaler()),
                             ("select", BorutaSelector("regression")),
                             ("model", LinearRegression())])
        else:
            raise ValueError(name)
    return Pipeline([("impute", imputer()), ("scale", StandardScaler()), ("model", est)])


def predictor_set(model_name, timepoint="enrolment"):
    return list(PRESPEC_BASELINE if model_name == "prespec_ridge" else BASELINE_ALL)


# --------------------------------------------------------------------------
# Fitting helpers
# --------------------------------------------------------------------------
def predict(model, X, task):
    if task == "classification":
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def selected_mask(model, n_features):
    """Which predictors carry a non-zero coefficient in the fitted pipeline."""
    if "select" in model.named_steps:
        return model.named_steps["select"].support_.astype(int)
    coef = np.ravel(model.named_steps["model"].coef_)
    return (np.abs(coef) > 1e-8).astype(int)


def cv_splits(task, y, n_repeats, seed=SEED):
    """Repeated (stratified) 5-fold CV. Stratification keeps the event rate equal
    across folds; pooled leave-one-out AUC is biased for shrunken models because
    removing one participant shifts the training event rate against that participant."""
    out = []
    for r in range(n_repeats):
        cv = (StratifiedKFold(5, shuffle=True, random_state=seed + r) if task == "classification"
              else KFold(5, shuffle=True, random_state=seed + r))
        for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y)):
            out.append((r, k, tr, te))
    return out


def cv_fold(r, k, tr, te, name, task, X, y):
    assert len(np.intersect1d(tr, te)) == 0  # test participants never in training data
    if name == "naive":
        return r, te, np.full(len(te), y[tr].mean()), None
    m = make_model(name, task).fit(X[tr], y[tr])
    return r, te, predict(m, X[te], task), selected_mask(m, X.shape[1])


def run_cv(name, task, X, y, jobs, n_repeats, seed=SEED):
    """Returns (n_repeats x n) out-of-fold prediction matrix and selection matrix."""
    out = Parallel(n_jobs=jobs)(delayed(cv_fold)(r, k, tr, te, name, task, X, y)
                                for r, k, tr, te in cv_splits(task, y, n_repeats, seed))
    P = np.full((n_repeats, len(y)), np.nan)
    fold_slopes = []
    for r, te, p, _ in out:
        P[r, te] = p
        if name != "naive" and np.std(p) > 1e-9:
            if task == "regression":
                fold_slopes.append(sm.OLS(y[te], sm.add_constant(p)).fit().params[1])
            else:
                fold_slopes.append(calibration(y[te], p)[1])
    assert not np.isnan(P).any()
    sel = None if name == "naive" else np.vstack([o[3] for o in out])
    run_cv.fold_slopes = np.array(fold_slopes, float)
    return P, sel


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration(y, p):
    lp = logit(p)
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    except Exception:
        slope = np.nan
    try:
        citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    except Exception:
        citl = np.nan
    return citl, slope


def class_metrics(y, p, cls=None, naive=False):
    r = {}
    r["AUC"] = 0.5 if naive else roc_auc_score(y, p)
    r["Brier"] = brier_score_loss(y, p)
    r["CITL"], r["Cal_slope"] = (np.nan, np.nan) if naive else calibration(y, p)
    if cls is not None:
        tp = int(((cls == 1) & (y == 1)).sum()); fn = int(((cls == 0) & (y == 1)).sum())
        tn = int(((cls == 0) & (y == 0)).sum()); fp = int(((cls == 1) & (y == 0)).sum())
        r.update(TP=tp, FN=fn, TN=tn, FP=fp)
        r["Sensitivity"] = tp / (tp + fn) if tp + fn else np.nan
        r["Specificity"] = tn / (tn + fp) if tn + fp else np.nan
        r["Accuracy"] = (tp + tn) / len(y)
        r["Youden"] = r["Sensitivity"] + r["Specificity"] - 1
    return r


def reg_metrics(y, p, naive_sse=None, naive=False):
    r = {"MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2))}
    sse = np.sum((y - p) ** 2)
    r["R2_oos"] = 1 - sse / naive_sse if naive_sse else 1 - sse / np.sum((y - y.mean()) ** 2)
    if not naive and np.std(p) > 1e-9:
        fit = sm.OLS(y, sm.add_constant(p)).fit()
        r["Cal_intercept"], r["Cal_slope"] = fit.params
    else:
        r["Cal_intercept"], r["Cal_slope"] = np.nan, np.nan
    return r


def boot_ci(y, preds_a, metric, n=2000, preds_b=None, seed=SEED, stratify=True):
    """Percentile bootstrap CI of metric(a) or of metric(a) - metric(b) (paired)."""
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):
        if stratify:
            idx = np.concatenate([rng.choice(idx_pos, len(idx_pos)), rng.choice(idx_neg, len(idx_neg))])
        else:
            idx = rng.choice(len(y), len(y))
        try:
            v = metric(y[idx], preds_a[idx])
            if preds_b is not None:
                v -= metric(y[idx], preds_b[idx])
            vals.append(v)
        except ValueError:
            continue
    return np.nanpercentile(vals, [2.5, 97.5])


# --------------------------------------------------------------------------
# Bootstrap optimism correction (Harrell) and permutation test
# --------------------------------------------------------------------------
def _optimism_rep(b, name, task, X, y):
    rng = np.random.default_rng(SEED + b)
    if task == "classification":
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
    else:
        idx = rng.choice(len(y), len(y))
    m = make_model(name, task).fit(X[idx], y[idx])
    pb, po = predict(m, X[idx], task), predict(m, X, task)
    if task == "classification":
        mb, mo = class_metrics(y[idx], pb), class_metrics(y, po)
        keys = ["AUC", "Brier", "Cal_slope"]
    else:
        mb, mo = reg_metrics(y[idx], pb), reg_metrics(y, po)
        keys = ["MAE", "RMSE", "R2_oos", "Cal_slope"]
    tab, _ = describe_final(m, [f"x{j}" for j in range(X.shape[1])], task)
    return ({k: mb[k] - mo[k] for k in keys}, selected_mask(m, X.shape[1]),
            tab["Coef_original_scale"].to_numpy())


def optimism(name, task, X, y, n_boot, jobs):
    full = make_model(name, task).fit(X, y)
    app = (class_metrics(y, predict(full, X, task)) if task == "classification"
           else reg_metrics(y, predict(full, X, task)))
    reps = Parallel(n_jobs=jobs)(delayed(_optimism_rep)(b, name, task, X, y) for b in range(n_boot))
    opt = pd.DataFrame([r[0] for r in reps]).mean()
    sel_freq = np.vstack([r[1] for r in reps]).mean(axis=0)
    corrected = {k: app[k] - opt[k] for k in opt.index}
    optimism.boot_coefs = np.vstack([r[2] for r in reps])
    return full, app, opt.to_dict(), corrected, sel_freq


def _perm_rep(b, name, task, X, y):
    """One full 5-fold CV run (single repeat) on permuted outcomes."""
    rng = np.random.default_rng(10_000 + b)
    yp = rng.permutation(y)
    preds, naive = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for _, _, tr, te in cv_splits(task, yp, 1, seed=20_000 + b):
        preds[te] = predict(make_model(name, task).fit(X[tr], yp[tr]), X[te], task)
        naive[te] = yp[tr].mean()
    if task == "classification":
        return roc_auc_score(yp, preds)
    return 1 - np.sum((yp - preds) ** 2) / np.sum((yp - naive) ** 2)


# --------------------------------------------------------------------------
# Final model description (original-scale coefficients)
# --------------------------------------------------------------------------
def describe_final(model, feats, task):
    est = model.named_steps["model"]
    sc = model.named_steps["scale"]
    mean, sd = sc.mean_, sc.scale_
    if "select" in model.named_steps:
        keep = model.named_steps["select"].support_
        feats, mean, sd = list(np.array(feats)[keep]), mean[keep], sd[keep]
    b_std = np.ravel(est.coef_)
    b0_std = float(np.ravel(est.intercept_)[0])
    b_orig = b_std / sd
    b0_orig = b0_std - np.sum(b_std * mean / sd)
    tab = pd.DataFrame({"Predictor": [NICE.get(f, f) for f in feats], "variable": feats,
                        "Coef_standardised": b_std, "Coef_original_scale": b_orig})
    if task == "classification":
        tab["Odds_ratio_per_unit"] = np.exp(b_orig)
    tab = pd.concat([pd.DataFrame({"Predictor": ["Intercept"], "variable": ["(intercept)"],
                                   "Coef_standardised": [b0_std],
                                   "Coef_original_scale": [b0_orig]}), tab], ignore_index=True)
    penalty = None
    if hasattr(est, "C_"):
        penalty = f"C = {float(np.ravel(est.C_)[0]):.4g}"
    elif hasattr(est, "alpha_"):
        penalty = f"alpha = {float(est.alpha_):.4g}"
    return tab, penalty



# --------------------------------------------------------------------------
# Version 2 additions
# --------------------------------------------------------------------------
def _confusion(y, cls):
    tp = int(((cls == 1) & (y == 1)).sum()); fn = int(((cls == 0) & (y == 1)).sum())
    tn = int(((cls == 0) & (y == 0)).sum()); fp = int(((cls == 1) & (y == 0)).sum())
    return tp, fn, tn, fp


def _thr_metrics(y, cls):
    tp, fn, tn, fp = _confusion(y, cls)
    se = tp / (tp + fn) if tp + fn else np.nan
    sp = tn / (tn + fp) if tn + fp else np.nan
    return {"TP": tp, "FN": fn, "TN": tn, "FP": fp, "Sensitivity": se, "Specificity": sp,
            "PPV": tp / (tp + fp) if tp + fp else np.nan, "NPV": tn / (tn + fn) if tn + fn else np.nan,
            "LR_pos": se / (1 - sp) if sp < 1 else np.nan, "LR_neg": (1 - se) / sp if sp > 0 else np.nan,
            "Accuracy": (tp + tn) / len(y), "Youden": se + sp - 1}


def add_threshold_extras(r, y, Pm, thr):
    """PPV/NPV/LRs from mean predictions, plus per-repeat distribution of all threshold metrics."""
    m = _thr_metrics(y, (Pm.mean(axis=0) >= thr).astype(int))
    for k in ["PPV", "NPV", "LR_pos", "LR_neg"]:
        r[k] = m[k]
    per = pd.DataFrame([_thr_metrics(y, (p >= thr).astype(int)) for p in Pm])
    for k in per.columns:
        r[f"rep_{k}_mean"] = per[k].mean()
        r[f"rep_{k}_p2.5"] = per[k].quantile(0.025)
        r[f"rep_{k}_p97.5"] = per[k].quantile(0.975)


def net_benefit(y, p, t):
    f = p >= t
    n = len(y)
    return ((f & (y == 1)).sum() - (f & (y == 0)).sum() * t / (1 - t)) / n


def riley_binary(n_params, r2cs, prev, S=0.9, delta=0.05, margin=0.05):
    """Riley et al. BMJ 2020;368:m441 criteria (i)-(iii) for a binary outcome."""
    max_r2 = 1 - (prev ** prev * (1 - prev) ** (1 - prev)) ** 2
    c1 = n_params / ((S - 1) * np.log(1 - r2cs / S))
    s_vh = r2cs / (r2cs + delta * max_r2)
    c2 = n_params / ((s_vh - 1) * np.log(1 - r2cs / s_vh))
    c3 = (1.96 / margin) ** 2 * prev * (1 - prev)
    return max_r2, c1, c2, c3


def extra_analyses(task, d, y, thr, preds_store, rep_store, models, args, outdir, say):
    rows_sens, rows_arm = [], []
    arm = d["arm_conservative"].to_numpy()

    # (h) Sensitivity predictor sets for the ridge model
    say("\n## Sensitivity analyses: pre-specified ridge with predictors removed")
    sets = {"Ridge, all 4 pre-specified": PRESPEC_BASELINE,
            "Ridge without trial arm": [v for v in PRESPEC_BASELINE if v != "arm_conservative"],
            "Ridge without willingness": [v for v in PRESPEC_BASELINE if v != "wants_surgery"],
            "Ridge without arm or willingness": ["ncs_grade", "bctq_sss"]}
    naive_p = preds_store["enrolment:naive"]
    for lab, feats in sets.items():
        if lab.endswith("4 pre-specified"):
            Pm = rep_store["enrolment:prespec_ridge"]
        else:
            Pm, _ = run_cv("prespec_ridge", task, d[feats].to_numpy(float), y, args.jobs, args.repeats)
        p = Pm.mean(axis=0)
        row = {"model": lab, "predictors": ", ".join(NICE[f] for f in feats)}
        if task == "classification":
            row["AUC"] = np.mean([roc_auc_score(y, pr) for pr in Pm])
            row["AUC_lo"], row["AUC_hi"] = boot_ci(y, p, roc_auc_score)
            br = np.mean([brier_score_loss(y, pr) for pr in Pm])
            row["Brier"] = br
            row["Scaled_Brier"] = 1 - br / brier_score_loss(y, naive_p)
            row["Cal_slope"] = np.nanmean([calibration(y, pr)[1] for pr in Pm])
            row.update({k: v for k, v in _thr_metrics(y, (p >= thr).astype(int)).items()
                        if k in ("Sensitivity", "Specificity", "PPV", "NPV")})
            if not lab.endswith("4 pre-specified"):
                full_p = preds_store["enrolment:prespec_ridge"]
                lo, hi = boot_ci(y, p, roc_auc_score, preds_b=full_p)
                row["dAUC_vs_full"] = roc_auc_score(y, p) - roc_auc_score(y, full_p)
                row["dAUC_lo"], row["dAUC_hi"] = lo, hi
        else:
            nsse = np.sum((y - naive_p) ** 2)
            reps = pd.DataFrame([reg_metrics(y, pr, nsse) for pr in Pm]).mean()
            mae = lambda a, b: np.mean(np.abs(a - b))
            row["MAE"] = reps["MAE"]
            row["MAE_lo"], row["MAE_hi"] = boot_ci(y, p, mae, stratify=False)
            row["R2_oos"] = reps["R2_oos"]
            row["Cal_slope"] = reps["Cal_slope"]
            if not lab.endswith("4 pre-specified"):
                full_p = preds_store["enrolment:prespec_ridge"]
                row["dMAE_vs_full"] = mae(y, p) - mae(y, full_p)
                row["dMAE_lo"], row["dMAE_hi"] = boot_ci(y, p, mae, preds_b=full_p, stratify=False)
        rows_sens.append(row)
        say(f"- {lab}: " + "; ".join(f"{k} {v:.3f}" for k, v in row.items() if isinstance(v, float)))
    pd.DataFrame(rows_sens).to_csv(os.path.join(outdir, "sensitivity_predictor_sets.csv"), index=False)

    # (i) Performance by trial arm with bootstrap CIs
    say("\n## Performance by trial arm (mean out-of-fold predictions; bootstrap 95% CI)")
    for name in [m for m in models if m != "naive"]:
        p = preds_store[f"enrolment:{name}"]
        for a, lab in [(0, "Waitlist control"), (1, "Conservative care")]:
            mk = arm == a
            row = {"model": name, "arm": lab, "n": int(mk.sum())}
            if task == "classification":
                row["events"] = int(y[mk].sum())
                row["AUC"] = roc_auc_score(y[mk], p[mk])
                row["AUC_lo"], row["AUC_hi"] = boot_ci(y[mk], p[mk], roc_auc_score)
                row["Observed_rate"] = y[mk].mean(); row["Mean_predicted"] = p[mk].mean()
            else:
                mae = lambda u, v: np.mean(np.abs(u - v))
                row["MAE"] = mae(y[mk], p[mk])
                row["MAE_lo"], row["MAE_hi"] = boot_ci(y[mk], p[mk], mae, stratify=False)
                row["Observed_mean"] = y[mk].mean(); row["Mean_predicted"] = p[mk].mean()
            rows_arm.append(row)
            say(f"- {name}, {lab}: " + "; ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                 for k, v in row.items() if k not in ("model", "arm")))
    pd.DataFrame(rows_arm).to_csv(os.path.join(outdir, "performance_by_arm.csv"), index=False)

    # (e) Fixed-penalty bootstrap optimism for the ridge model
    say("\n## Ridge optimism with the penalty fixed at the full-data value (no re-tuning in bootstrap)")
    X = d[PRESPEC_BASELINE].to_numpy(float)
    full = make_model("prespec_ridge", task).fit(X, y)
    est = full.named_steps["model"]
    if task == "classification":
        fixed = LogisticRegression(C=float(np.ravel(est.C_)[0]), max_iter=5000)
        app = class_metrics(y, predict(full, X, task)); keys = ["AUC", "Brier", "Cal_slope"]
    else:
        from sklearn.linear_model import Ridge
        fixed = Ridge(alpha=float(est.alpha_))
        app = reg_metrics(y, predict(full, X, task)); keys = ["MAE", "R2_oos", "Cal_slope"]
    opts = []
    for b in range(args.n_boot):
        rng = np.random.default_rng(SEED + b)
        if task == "classification":
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        else:
            idx = rng.choice(len(y), len(y))
        m = Pipeline([("impute", imputer()), ("scale", StandardScaler()), ("model", clone(fixed))]).fit(X[idx], y[idx])
        f = class_metrics if task == "classification" else reg_metrics
        mb, mo = f(y[idx], predict(m, X[idx], task)), f(y, predict(m, X, task))
        opts.append({k: mb[k] - mo[k] for k in keys})
    o = pd.DataFrame(opts).mean()
    rows = [{"metric": k, "apparent": app[k], "optimism": o[k], "corrected": app[k] - o[k]} for k in keys]
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "optimism_fixed_penalty_ridge.csv"), index=False)
    for rw in rows:
        say(f"- {rw['metric']}: apparent {rw['apparent']:.3f}, optimism {rw['optimism']:.3f}, corrected {rw['corrected']:.3f}")

    if task != "classification":
        return

    # (g) Decision-curve analysis
    say("\n## Decision curve (net benefit of flagging a patient as likely to defer surgery)")
    ts = np.round(np.arange(0.05, 0.61, 0.01), 2)
    prev = y.mean()
    dca = pd.DataFrame({"threshold": ts, "Flag all": prev - (1 - prev) * ts / (1 - ts), "Flag none": 0.0})
    for name in [m for m in models if m != "naive"]:
        Pm = rep_store[f"enrolment:{name}"]
        dca[MODEL_LABELS[name]] = [np.mean([net_benefit(y, pr, t) for pr in Pm]) for t in ts]
    dca.to_csv(os.path.join(outdir, "decision_curve.csv"), index=False)
    for t in [0.10, 0.20, 0.31, 0.40, 0.50]:
        rr = dca.loc[np.isclose(dca.threshold, t)].iloc[0]
        say(f"- threshold {t:.2f}: " + "; ".join(f"{c} {rr[c]:+.3f}" for c in dca.columns if c != "threshold"))
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=200)
    for c in dca.columns[1:]:
        style = {"Flag all": dict(color="grey", lw=1), "Flag none": dict(color="k", lw=1)}.get(c, {})
        ax.plot(dca.threshold, dca[c], label=c, **style)
    ax.set_ylim(-0.05, max(0.35, prev + 0.02)); ax.set_xlim(0.05, 0.6)
    ax.set_xlabel("Threshold probability of deferral"); ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve, surgical deferral at six months"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "decision_curve.png")); plt.close(fig)

    # (j) Riley minimum sample size
    say("\n## Minimum sample size (Riley et al., BMJ 2020;368:m441)")
    Xi = sm.add_constant(imputer().fit_transform(X))
    fit = sm.Logit(y, Xi).fit(disp=0)
    lr = 2 * (fit.llf - fit.llnull)
    r2_app = 1 - np.exp(-lr / len(y))
    rows = []
    for lab, r2 in [("Apparent R2_CS of unpenalised 4-predictor model", r2_app),
                    ("15% of maximum R2_CS (Riley default)", None)]:
        mx = 1 - (prev ** prev * (1 - prev) ** (1 - prev)) ** 2
        r2 = 0.15 * mx if r2 is None else r2
        for P in (4, 13):
            mx, c1, c2, c3 = riley_binary(P, r2, prev)
            rows.append({"basis": lab, "R2_CS": r2, "max_R2_CS": mx, "parameters": P,
                         "crit1_shrinkage": int(np.ceil(c1)), "crit2_optimism": int(np.ceil(c2)),
                         "crit3_overall_risk": int(np.ceil(c3)),
                         "required_n": int(np.ceil(max(c1, c2, c3))),
                         "required_events": int(np.ceil(max(c1, c2, c3) * prev))})
    ss = pd.DataFrame(rows)
    ss.to_csv(os.path.join(outdir, "sample_size_riley.csv"), index=False)
    say(ss.to_markdown(index=False, floatfmt=".3f"))
    say(f"Available: n = {len(y)}, events = {int(y.sum())}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def fmt(x, d=2):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcome", choices=["deferral", "groc"], default="deferral")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=50, help="repeats of 5-fold CV")
    ap.add_argument("--repeats-boruta", type=int, default=10, help="CV repeats for the slow Boruta model")
    ap.add_argument("--skip-boruta", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    task = "classification" if args.outcome == "deferral" else "regression"
    ycol = "deferral" if args.outcome == "deferral" else "groc24"
    outdir = os.path.join(HERE, "revision_outputs", args.outcome)
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, "summary.md"), "w", encoding="utf-8")

    def say(s=""):
        print(s); log.write(s + "\n"); log.flush()

    raw, d = load_data()
    d = d[d[ycol].notna()].reset_index(drop=True)
    y = d[ycol].to_numpy(float)
    say(f"# Revision analysis - outcome: {args.outcome}  ({datetime.now():%Y-%m-%d %H:%M})")
    say(f"n = {len(y)}" + (f"; events (deferral) = {int(y.sum())} ({y.mean()*100:.1f}%)"
                          if task == "classification" else f"; mean GROC six months = {y.mean():.2f}"))
    say(f"Internal validation: {args.repeats} x repeated {'stratified ' if task=='classification' else ''}"
        f"5-fold CV (Boruta model: {args.repeats_boruta} repeats); bootstrap reps = {args.n_boot}; "
        f"permutations = {args.n_perm}; jobs = {args.jobs}")
    say("Point estimates = mean over CV repeats; 95% CIs = bootstrap of participant-level mean "
        "out-of-fold predictions" + ("; classification threshold = sample prevalence of deferral."
                                     if task == "classification" else "."))
    say("All imputation, scaling, tuning and selection are fitted inside each training fold.\n")

    models = ["naive", "prespec_ridge", "lasso_all"] + ([] if args.skip_boruta else ["boruta_lr"])
    results, preds_store, rep_store, sel_tables, final_tables = [], {}, {}, [], []
    t0 = time.time()

    thr = y.mean() if task == "classification" else None  # pre-specified threshold = prevalence
    for tp in TIMEPOINTS:
        for name in models:
            feats = predictor_set(name if name != "naive" else "lasso_all", tp)
            X = d[feats].to_numpy(float)
            t1 = time.time()
            n_rep = args.repeats_boruta if name == "boruta_lr" else args.repeats
            Pm, sel = run_cv(name, task, X, y, args.jobs, n_rep)
            fold_slopes = run_cv.fold_slopes
            key = f"{tp}:{name}"
            p = Pm.mean(axis=0)  # participant-level average out-of-fold prediction
            preds_store[key] = p
            rep_store[key] = Pm
            if task == "classification":
                # Naive model classifies everyone as the majority class (surgery)
                cls = np.zeros(len(y), int) if name == "naive" else (p >= thr).astype(int)
                r = class_metrics(y, p, cls, naive=(name == "naive"))
                if name != "naive":
                    # Primary estimates = mean across CV repeats (each repeat a full 5-fold CV)
                    r["AUC"] = np.mean([roc_auc_score(y, pr) for pr in Pm])
                    r["Brier"] = np.mean([brier_score_loss(y, pr) for pr in Pm])
                    cal = np.array([calibration(y, pr) for pr in Pm])
                    r["CITL"], r["Cal_slope"] = np.nanmean(cal, axis=0)
                    r["AUC_lo"], r["AUC_hi"] = boot_ci(y, p, roc_auc_score)
                    r["Brier_lo"], r["Brier_hi"] = boot_ci(y, p, brier_score_loss)
                    nb = brier_score_loss(y, preds_store[f"{tp}:naive"])
                    r["Scaled_Brier"] = 1 - r["Brier"] / nb
                    r["dBrier_vs_naive"] = r["Brier"] - nb
                    r["dBrier_vs_naive_lo"], r["dBrier_vs_naive_hi"] = boot_ci(
                        y, p, brier_score_loss, preds_b=preds_store[f"{tp}:naive"])
                    # McNemar (exact) vs naive majority-class prediction (everyone 'surgery')
                    ok_m, ok_n = (cls == y), (np.zeros_like(y) == y)
                    tab = [[np.sum(ok_m & ok_n), np.sum(ok_m & ~ok_n)],
                           [np.sum(~ok_m & ok_n), np.sum(~ok_m & ~ok_n)]]
                    r["McNemar_p_vs_naive"] = mcnemar(tab, exact=True).pvalue
                    add_threshold_extras(r, y, Pm, thr)
                    r["Cal_slope_within_fold_median"] = np.nanmedian(fold_slopes)
            else:
                naive_sse = np.sum((y - preds_store[f"{tp}:naive"]) ** 2) if name != "naive" else None
                r = reg_metrics(y, p, naive_sse, naive=(name == "naive"))
                if name == "naive":
                    r["R2_oos"] = 0.0  # R^2 is defined relative to the naive model itself
                if name != "naive":
                    reps = pd.DataFrame([reg_metrics(y, pr, naive_sse) for pr in Pm]).mean()
                    for k in ["MAE", "RMSE", "R2_oos", "Cal_intercept", "Cal_slope"]:
                        r[k] = reps[k]
                    mae = lambda a, b: np.mean(np.abs(a - b))
                    r["MAE_lo"], r["MAE_hi"] = boot_ci(y, p, mae, stratify=False)
                    r["dMAE_vs_naive_lo"], r["dMAE_vs_naive_hi"] = boot_ci(
                        y, p, mae, preds_b=preds_store[f"{tp}:naive"], stratify=False)
                    ae_m, ae_n = np.abs(y - p), np.abs(y - preds_store[f"{tp}:naive"])
                    r["paired_t_p_vs_naive"] = stats.ttest_rel(ae_m, ae_n).pvalue
                    r["wilcoxon_p_vs_naive"] = stats.wilcoxon(ae_m, ae_n).pvalue
                    r["dMAE_vs_naive"] = r["MAE"] - np.mean(np.abs(y - preds_store[f"{tp}:naive"]))
                    r["dMAE_vs_naive_meanpred"] = np.mean(ae_m) - np.mean(ae_n)
                    r["Cal_slope_within_fold_mean"] = np.nanmean(fold_slopes)
                    r["Cal_slope_within_fold_median"] = np.nanmedian(fold_slopes)
                    r["Cal_slope_meanpred"] = sm.OLS(y, sm.add_constant(p)).fit().params[1]
            r.update(timepoint=tp, model=name, cv_repeats=n_rep,
                     n_predictors=len(feats) if name != "naive" else 0)
            results.append(r)
            if sel is not None:
                sel_tables.append(pd.DataFrame({"timepoint": tp, "model": name, "variable": feats,
                                                "CV_selection_freq": sel.mean(axis=0)}))
            say(f"- CV {key} ({n_rep} x 5-fold): done in {time.time()-t1:.0f}s")

    res = pd.DataFrame(results).set_index(["timepoint", "model"])

    # Optimism correction + final models + bootstrap selection stability
    say("\n## Bootstrap optimism-corrected performance (Harrell) and final models")
    opt_rows = []
    for tp in TIMEPOINTS:
        for name in ["prespec_ridge", "lasso_all"]:
            feats = predictor_set(name, tp)
            X = d[feats].to_numpy(float)
            full, app, opt, corr, sel_freq = optimism(name, task, X, y, args.n_boot, args.jobs)
            row = {"timepoint": tp, "model": name}
            row.update({f"apparent_{k}": v for k, v in app.items() if k in opt})
            row.update({f"optimism_{k}": v for k, v in opt.items()})
            row.update({f"corrected_{k}": v for k, v in corr.items()})
            opt_rows.append(row)
            tab, pen = describe_final(full, feats, task)
            tab.insert(0, "model", name); tab.insert(0, "timepoint", tp)
            tab["Bootstrap_selection_freq"] = [np.nan] + list(sel_freq)
            bc = optimism.boot_coefs
            tab["Coef_boot_2.5"] = np.nanpercentile(bc, 2.5, axis=0)
            tab["Coef_boot_97.5"] = np.nanpercentile(bc, 97.5, axis=0)
            if task == "classification":
                tab["OR_boot_2.5"] = np.exp(tab["Coef_boot_2.5"])
                tab["OR_boot_97.5"] = np.exp(tab["Coef_boot_97.5"])
            final_tables.append(tab)
            say(f"\n### Final model {tp}:{name} (fitted on all n={len(y)}; {pen})")
            say(tab.drop(columns=["timepoint", "model"]).to_markdown(index=False, floatfmt=".3f"))
    opt_df = pd.DataFrame(opt_rows)

    # Permutation test (label shuffling) - leakage sanity check
    say("\n## Label-permutation test (full 5-fold CV pipeline re-run on shuffled outcomes)")
    perm_rows = []
    for tp in TIMEPOINTS:
        for name in ["prespec_ridge", "lasso_all"]:
            if args.n_perm <= 0:
                continue
            feats = predictor_set(name, tp)
            X = d[feats].to_numpy(float)
            null = np.array(Parallel(n_jobs=args.jobs)(
                delayed(_perm_rep)(b, name, task, X, y) for b in range(args.n_perm)))
            obs = res.loc[(tp, name), "AUC" if task == "classification" else "R2_oos"]
            pval = (1 + np.sum(null >= obs)) / (1 + len(null))
            perm_rows.append({"timepoint": tp, "model": name, "observed": obs,
                              "null_mean": null.mean(), "null_95th": np.percentile(null, 95),
                              "perm_p": pval})
            say(f"- {tp}:{name}: observed {'AUC' if task=='classification' else 'R2_oos'} = {obs:.3f}; "
                f"null mean = {null.mean():.3f} (95th pct {np.percentile(null,95):.3f}); p = {pval:.3f}")
    perm_df = pd.DataFrame(perm_rows)

    # Subgroup check by trial arm
    say("\n## Performance by trial arm (out-of-fold predictions)")
    arm = d["arm_conservative"].to_numpy()
    for tp in TIMEPOINTS:
        for name in [m for m in models if m != "naive"]:
            p = preds_store[f"{tp}:{name}"]
            parts = []
            for a, lab in [(0, "waitlist control"), (1, "conservative care")]:
                mk = arm == a
                if task == "classification":
                    v = roc_auc_score(y[mk], p[mk]) if len(np.unique(y[mk])) > 1 else np.nan
                    parts.append(f"{lab}: AUC {fmt(v)} (n={mk.sum()}, events={int(y[mk].sum())})")
                else:
                    parts.append(f"{lab}: MAE {fmt(np.mean(np.abs(y[mk]-p[mk])))} (n={mk.sum()})")
            say(f"- {tp}:{name}: " + "; ".join(parts))

    extra_analyses(task, d, y, thr, preds_store, rep_store, models, args, outdir, say)

    # Save tables
    res.to_csv(os.path.join(outdir, "performance_cv.csv"))
    opt_df.to_csv(os.path.join(outdir, "performance_optimism_corrected.csv"), index=False)
    perm_df.to_csv(os.path.join(outdir, "permutation_test.csv"), index=False)
    if sel_tables:
        pd.concat(sel_tables).to_csv(os.path.join(outdir, "selection_stability_cv.csv"), index=False)
    pd.concat(final_tables).to_csv(os.path.join(outdir, "final_models.csv"), index=False)
    pr = pd.DataFrame(preds_store); pr.insert(0, "observed", y)
    pr.insert(0, "participant_row", d["participant_row"])
    pr.to_csv(os.path.join(outdir, "oof_mean_predictions.csv"), index=False)

    say("\n## Cross-validated performance table")
    say(res.to_markdown(floatfmt=".3f"))
    say("\n## Optimism-corrected table")
    say(opt_df.to_markdown(index=False, floatfmt=".3f"))
    if sel_tables:
        say("\n## Predictor selection frequency across CV training folds")
        st = pd.concat(sel_tables).pivot_table(index="variable", columns=["timepoint", "model"],
                                               values="CV_selection_freq")
        say(st.to_markdown(floatfmt=".2f"))

    # Figures
    plot_models = [m for m in models if m != "naive"]
    fig, axes = plt.subplots(1, len(TIMEPOINTS), figsize=(5 * len(TIMEPOINTS), 4.5), dpi=200, squeeze=False)
    for ax, tp in zip(axes.ravel(), TIMEPOINTS):
        for name in plot_models:
            p = preds_store[f"{tp}:{name}"]
            if task == "classification":
                from sklearn.metrics import roc_curve
                fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, label=f"{MODEL_LABELS[name]} (AUC {np.mean([roc_auc_score(y, pr) for pr in rep_store[f'{tp}:{name}']]):.2f})")
        if task == "classification":
            ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
        else:
            lim = [y.min() - 1, y.max() + 1]
            ax.plot(lim, lim, "k--", lw=0.8); ax.set_xlabel("Predicted GROC"); ax.set_ylabel("Observed GROC")
        ax.set_title("Surgical deferral at six months" if task == "classification" else "GROC at six months")
        if task == "classification":
            ax.legend(fontsize=7, title="AUC = mean over CV repeats", title_fontsize=7)
    if task == "classification":
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "roc_curves.png"))
    plt.close(fig)
    if task == "regression":
        fig, axes = plt.subplots(1, len(plot_models), figsize=(4 * len(plot_models), 4), dpi=200,
                                 sharex=True, sharey=True, squeeze=False)
        rng = np.random.default_rng(SEED)
        for ax, name in zip(axes.ravel(), plot_models):
            p = preds_store[f"enrolment:{name}"]
            ax.scatter(p, y + rng.uniform(-0.2, 0.2, len(y)), s=10, alpha=0.6)
            ax.plot([-8, 8], [-8, 8], "k--", lw=0.8)
            fit = sm.OLS(y, sm.add_constant(p)).fit()
            xs = np.linspace(p.min(), p.max(), 20)
            ax.plot(xs, fit.params[0] + fit.params[1] * xs, lw=1.2)
            ax.set_xlim(-8, 8); ax.set_ylim(-8, 8)
            ax.set_title(MODEL_LABELS[name]); ax.set_xlabel("Predicted GROC")
        axes.ravel()[0].set_ylabel("Observed GROC at six months")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "pred_vs_obs.png")); plt.close(fig)

    if task == "classification":
        fig, axes = plt.subplots(1, len(TIMEPOINTS), figsize=(5 * len(TIMEPOINTS), 4.5), dpi=200, squeeze=False)
        for ax, tp in zip(axes.ravel(), TIMEPOINTS):
            for name in plot_models:
                p = preds_store[f"{tp}:{name}"]
                lw = sm.nonparametric.lowess(y, p, frac=0.75, return_sorted=True)
                lw = lw[(lw[:, 0] >= np.percentile(p, 2.5)) & (lw[:, 0] <= np.percentile(p, 97.5))]
                ax.plot(lw[:, 0], lw[:, 1], label=MODEL_LABELS[name])
                q = pd.qcut(p, 4, duplicates="drop")
                g = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q", observed=True).mean()
                ax.scatter(g["p"], g["y"], s=18)
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            p_r = preds_store[f"{tp}:prespec_ridge"]
            ax.vlines(p_r[y == 1], 0, 0.03, color="k", lw=0.6)
            ax.vlines(p_r[y == 0], -0.03, 0, color="grey", lw=0.6)
            ax.axhline(0, color="k", lw=0.4)
            ax.set_xlim(0, 1); ax.set_ylim(-0.04, 1)
            ax.set_xlabel("Predicted probability of deferral"); ax.set_ylabel("Observed proportion")
            ax.set_title("Calibration, surgical deferral at six months"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "calibration.png")); plt.close(fig)

    say(f"\nTotal run time: {(time.time()-t0)/60:.1f} min")
    log.close()


if __name__ == "__main__":
    main()
