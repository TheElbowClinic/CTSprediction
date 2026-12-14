"""Supplementary Figures S1 (predictor correlations) and S2 (BCTQ by electrodiagnostic grade).

Run from the same folder as cts_prediction_pipeline.py; uses the same data file."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import cts_prediction_pipeline as pl

OUT = os.path.join(pl.HERE, "revision_outputs")
os.makedirs(OUT, exist_ok=True)
raw, d = pl.load_data()

# Figure S1: Spearman correlations of the 13 model-coded candidates and both outcomes (n = 105, pairwise)
cols = {"arm_conservative": "Conservative care (vs waitlist)", "female": "Female sex", "age": "Age",
        "right_handed": "Right handed", "bilateral": "Bilateral symptoms", "symptom_years": "Symptom duration",
        "emp_office": "Employment: light/sedentary", "emp_sales": "Employment: sales/service",
        "emp_manual": "Employment: manual", "bctq_sss": "BCTQ symptom severity",
        "ncs_grade": "Electrodiagnostic grade", "wants_surgery": "Willing to undergo surgery",
        "spread": "Proximal symptom spread", "groc24": "GROC at six months", "deferral": "Surgical deferral at six months"}
C = d[list(cols)].rename(columns=cols).corr(method="spearman")
mask = np.triu(np.ones_like(C, dtype=bool))
v = np.ceil(np.nanmax(np.abs(C.where(~mask).values)) * 10) / 10
fig, ax = plt.subplots(figsize=(14, 9), dpi=200)
sns.heatmap(C, mask=mask, cmap="coolwarm", vmin=-v, vmax=v, center=0, annot=True, fmt=".2f",
            annot_kws={"size": 8}, linewidths=0.5, linecolor="white", ax=ax, cbar_kws={"shrink": 0.8})
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "FigS1_correlations.png")); plt.close(fig)

# Figure S2: BCTQ by electrodiagnostic grade, participants plus mean (95% CI) for grades with n >= 3
x, y = d["ncs_grade"], d["bctq_sss"]
rho, p = stats.spearmanr(x, y, nan_policy="omit")
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=200)
ax.scatter(x + rng.uniform(-0.12, 0.12, len(x)), y, s=14, alpha=0.6, color="tab:blue", label="Participants")
g = d.groupby("ncs_grade")["bctq_sss"].agg(["mean", "std", "count"])
half = stats.t.ppf(0.975, g["count"] - 1) * g["std"] / np.sqrt(g["count"])
ok = g["count"] >= 3
ax.errorbar(g.index[ok], g["mean"][ok], yerr=half[ok], fmt="s-", color="tab:red", capsize=3,
            label="Mean (95% CI), grades with n ≥ 3")
for gr, row in g.iterrows():
    ax.text(gr, 0.75, f"n={int(row['count'])}", ha="center", fontsize=7)
ax.set_xticks(range(0, 7)); ax.set_xlim(-0.5, 6.5); ax.set_ylim(0.6, 5.1)
ax.set_xlabel("Electrodiagnostic grade (Canterbury scale, 0–6)"); ax.set_ylabel("BCTQ symptom severity (1–5)")
ax.legend(fontsize=7, loc="upper right"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "FigS2_bctq_by_grade.png")); plt.close(fig)
print(f"Saved Figures S1 and S2; Spearman rho (BCTQ vs grade) = {rho:.2f}, p = {p:.2f}")
