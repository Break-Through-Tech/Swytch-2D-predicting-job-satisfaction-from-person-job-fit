"""Presentation figures: model comparison and feature associations with job satisfaction.

All four models are compared on the same 74,016 NSCG respondents, the same TabM outer
folds (grouped by occupation) and the same cumulative feature sets as
notebooks/Forests_TabM_aligned.ipynb. Random forest predictions are read from that
notebook's saved out-of-fold file; TabM AUCs are copied from its comparison table
(TabM's predictions are not in this repo). Logistic regression and KNN are refit here.

Run: python presentation_figures.py   (a few minutes; writes results/figures/*.png)
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "notebooks/possible data integration/nscg2023_onet30_2_integration63.csv"
FOLDS = ROOT / "notebooks/folds_tabm_outer.csv"
AL = ROOT / "results/forest_tabm_aligned"
OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

# ---- style (reference dataviz palette) ---------------------------------------
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR = {"Logistic regression": BLUE, "KNN": ORANGE, "Random forest": AQUA, "TabM": YELLOW}
MODEL_MARK = {"Logistic regression": "o", "KNN": "s", "Random forest": "^", "TabM": "D"}
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def recessive_grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ---- data, features, folds (identical to Forests_TabM_aligned.ipynb) ------------
df = pd.read_csv(DATA, low_memory=False)
y = df["JOBSATIS"].isin([1, 2]).astype(int).values          # 1 = satisfied
groups = df["N3OCPR"].astype(str).values

A = ["AGE", "SEX_2023", "DGRDG", "OCEDRLP", "SUPWK", "WAPRI"]
B = ["SALARY", "HRSWK", "EMSECSM", "EMSIZE"]
C = ["FACADV", "FACBEN", "FACCHAL", "FACIND", "FACLOC", "FACRESP", "FACSAL", "FACSEC", "FACSOC"]
D = ["ONET_WV_achievement", "ONET_WV_working_conditions", "ONET_WV_recognition",
     "ONET_WV_relationships", "ONET_WV_support", "ONET_WV_independence"]
NUM = {"AGE", "SALARY", "HRSWK", *D}
SETS = {6: A, 10: A + B, 19: A + B + C, 25: A + B + C + D}
SET_TICK = {6: "Background\n(6)", 10: "+ Work\nconditions (10)",
            19: "+ Personal\nvalues (19)", 25: "+ O*NET\nvalues (25)"}

X = df[SETS[25]].copy()
X["SALARY"] = np.log1p(X["SALARY"])                          # as TabM; no effect on trees
for c in set(SETS[25]) - NUM:
    X[c] = X[c].astype(str)

fold_id = df[["OBSNUM"]].merge(pd.read_csv(FOLDS), on="OBSNUM", validate="one_to_one")["fold"].values
folds = [(np.where(fold_id != k)[0], np.where(fold_id == k)[0]) for k in range(5)]
assert [len(te) for _, te in folds] == [12674, 19073, 9239, 13091, 19939]

ug = np.unique(groups)
gidx = {g: np.where(groups == g)[0] for g in ug}
BOOT = [np.concatenate([gidx[g] for g in np.random.default_rng(SEED + b).choice(ug, len(ug))])
        for b in range(500)]                                  # resample occupations


def auc_ci(p):
    a = [roc_auc_score(y[i], p[i]) for i in BOOT]
    return np.percentile(a, [2.5, 97.5])


def pre(cols):
    return ColumnTransformer([
        ("num", StandardScaler(), [c for c in cols if c in NUM]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in cols if c not in NUM])])


MODELS = {
    "Logistic regression": lambda cols: Pipeline([
        ("pre", pre(cols)),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))]),
    "KNN": lambda cols: Pipeline([
        ("pre", pre(cols)),
        ("clf", KNeighborsClassifier(n_neighbors=501, weights="distance", n_jobs=-1))]),
}


def oof(make, cols):
    p = np.zeros(len(df))
    for tr, te in folds:
        m = make(cols).fit(X.iloc[tr][cols], y[tr])
        p[te] = m.predict_proba(X.iloc[te][cols])[:, 1]
    return p


# ---- run LR + KNN, load RF, copy TabM -------------------------------------------
rf_oof = pd.read_csv(AL / "forest_tabm_aligned_oof_predictions.csv")
assert (rf_oof["OBSNUM"].values == df["OBSNUM"].values).all()
tabm_auc = {6: 0.6307, 10: 0.6608, 19: 0.6986, 25: 0.6995}    # forest_vs_tabm.csv

auc = {m: {} for m in ["Logistic regression", "KNN", "Random forest", "TabM"]}
preds25 = {}
CACHE = OUT / "oof_predictions_logreg_knn.csv"     # delete to refit (KNN takes ~10 min)
cache = pd.read_csv(CACHE) if CACHE.exists() else pd.DataFrame({"OBSNUM": df["OBSNUM"]})
for name, make in MODELS.items():
    for n, cols in SETS.items():
        key = f"{name}_{n}"
        if key not in cache:
            cache[key] = oof(make, cols)
        p = cache[key].values
        auc[name][n] = roc_auc_score(y, p)
        if n == 25:
            preds25[name] = p
        print(f"{name:<20} {n:>2} factors  AUC {auc[name][n]:.4f}")
cache.to_csv(CACHE, index=False)
for n in SETS:
    auc["Random forest"][n] = roc_auc_score(y, rf_oof[f"forest_{n}"])
    auc["TabM"][n] = tabm_auc[n]
preds25["Random forest"] = rf_oof["forest_25"].values

rows = []
for m in auc:
    lo, hi = auc_ci(preds25[m]) if m in preds25 else (np.nan, np.nan)
    rows.append({"model": m, **{f"auc_{n}": round(auc[m][n], 4) for n in SETS},
                 "auc25_ci_low": round(lo, 4), "auc25_ci_high": round(hi, 4)})
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "model_auc_by_feature_set.csv", index=False)
print(summary.to_string(index=False))

# ---- Fig 1: model comparison, same 25 features ------------------------------------
s = summary.sort_values("auc_25")
fig, ax = plt.subplots(figsize=(7.5, 3.6))
yy = np.arange(len(s))
ax.barh(yy, s.auc_25 - 0.5, left=0.5, height=0.55, color=BLUE)
for i, r in enumerate(s.itertuples()):
    if not np.isnan(r.auc25_ci_low):
        ax.plot([r.auc25_ci_low, r.auc25_ci_high], [i, i], color=INK, lw=1.4)
        for e in (r.auc25_ci_low, r.auc25_ci_high):
            ax.plot([e, e], [i - .1, i + .1], color=INK, lw=1.4)
    xt = (r.auc25_ci_high if not np.isnan(r.auc25_ci_high) else r.auc_25) + 0.004
    ax.text(xt, i, f"{r.auc_25:.3f}", va="center", color=INK, fontsize=11)
ax.set_yticks(yy, s.model, color=INK)
ax.set_xlim(0.5, 0.75)
ax.set_xlabel("ROC AUC (0.5 = coin flip)")
ax.set_title("All four models on the same 25 features and test folds")
ax.text(0.5, -0.32, "Black lines: 95% interval from resampling occupations. "
        "TabM: point estimate only (predictions not saved).",
        transform=ax.transAxes, ha="center", fontsize=9, color=INK2)
recessive_grid(ax)
fig.savefig(OUT / "fig1_model_comparison.png")
plt.close(fig)

# ---- Fig 2: AUC as feature groups are added (features > model) ----------------------
fig, ax = plt.subplots(figsize=(8, 4.6))
xs = np.arange(len(SETS))
for m, d in auc.items():
    v = [d[n] for n in SETS]
    ax.plot(xs, v, color=MODEL_COLOR[m], lw=2, marker=MODEL_MARK[m], ms=8,
            markeredgecolor="white", markeredgewidth=1.5, label=m)
    nudge = {"Random forest": 0.003, "Logistic regression": -0.003}.get(m, 0)
    ax.text(xs[-1] + 0.1, v[-1] + nudge, f"{m} {v[-1]:.3f}", va="center", fontsize=10, color=INK)
ax.set_xticks(xs, [SET_TICK[n] for n in SETS])
ax.set_xlim(-0.2, len(SETS) - 1 + 0.95)
ax.set_ylabel("ROC AUC")
ax.set_title("Adding features helps more than switching models")
ax.legend(loc="upper left", frameon=False, fontsize=10)
ax.text(0, -0.22, "KNN's low first point: with only one numeric input, many respondents tie exactly, "
        "which breaks distance weighting.", transform=ax.transAxes, fontsize=9, color=INK2)
recessive_grid(ax, "y")
fig.savefig(OUT / "fig2_auc_by_feature_set.png")
plt.close(fig)

# ---- Fig 3: ROC curves ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.6, 5.4))
for m in ["Logistic regression", "KNN", "Random forest"]:
    fpr, tpr, _ = roc_curve(y, preds25[m])
    ax.plot(fpr, tpr, color=MODEL_COLOR[m], lw=2, label=f"{m} (AUC {auc[m][25]:.3f})")
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Coin flip (0.500)")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves, 25 features")
ax.legend(loc="lower right", frameon=False, fontsize=9.5)
ax.set_aspect("equal")
recessive_grid(ax, "both")
fig.savefig(OUT / "fig3_roc_curves.png")
plt.close(fig)

# ---- readable, consistently oriented features (higher = more of the thing) --------
FAC_NAME = {"FACADV": "advancement", "FACBEN": "benefits", "FACCHAL": "intellectual challenge",
            "FACIND": "independence", "FACLOC": "location", "FACRESP": "responsibility",
            "FACSAL": "salary", "FACSEC": "job security", "FACSOC": "contributing to society"}
oriented = pd.DataFrame({
    "Salary": df["SALARY"], "Age": df["AGE"], "Hours worked per week": df["HRSWK"],
    "Job related to degree": 4 - df["OCEDRLP"],              # 1 closely -> 3 not related
    "Supervises others": (df["SUPWK"] == "Y").astype(int),
    "Degree level": df["DGRDG"], "Employer size": df["EMSIZE"],
    "Female": (df["SEX_2023"] == "F").astype(int),
    "Works in business/industry": (df["EMSECSM"] == 3).astype(int),
    **{f"Values {v}": 5 - df[c] for c, v in FAC_NAME.items()},  # 1 very important -> 4 not
    **{f"O*NET occupation: {c.split('ONET_WV_')[1].replace('_', ' ')}": df[c] for c in D},
})
GROUP_OF = {**{k: "Background" for k in ["Age", "Job related to degree", "Supervises others",
                                          "Degree level", "Female"]},
            **{k: "Work conditions" for k in ["Salary", "Hours worked per week", "Employer size",
                                               "Works in business/industry"]}}
GROUP_COLOR = {"Background": BLUE, "Work conditions": ORANGE, "Personal values": AQUA,
               "O*NET occupation values": YELLOW}


def group(feat):
    if feat.startswith("Values"):
        return "Personal values"
    if feat.startswith("O*NET"):
        return "O*NET occupation values"
    return GROUP_OF[feat]


# ---- Fig 4: correlation with satisfaction -------------------------------------------
corr = pd.DataFrame([{"feature": f, "group": group(f),
                      "spearman_r": spearmanr(oriented[f], y).statistic,
                      "satisfied_pct_gap": np.nan} for f in oriented])
corr = corr.reindex(corr.spearman_r.abs().sort_values(ascending=False).index)
corr.drop(columns="satisfied_pct_gap").round(4).to_csv(OUT / "feature_correlation_with_satisfaction.csv", index=False)
top = corr.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
yy = np.arange(len(top))
ax.barh(yy, top.spearman_r, height=0.6, color=[BLUE if r > 0 else RED for r in top.spearman_r])
for i, r in enumerate(top.spearman_r):
    ax.text(r + (0.003 if r > 0 else -0.003), i, f"{r:+.3f}", va="center",
            ha="left" if r > 0 else "right", fontsize=9.5, color=INK)
ax.set_yticks(yy, top.feature, color=INK)
ax.axvline(0, color=INK2, lw=1)
lim = top.spearman_r.abs().max() * 1.3
ax.set_xlim(-lim, lim)
ax.set_xlabel("Spearman correlation with being satisfied   (blue = more satisfied, red = less)")
ax.set_title("Which features move with job satisfaction? (top 15)")
recessive_grid(ax)
fig.savefig(OUT / "fig4_correlation_with_satisfaction.png")
plt.close(fig)

# ---- Fig 5: random forest permutation importance, colored by group -----------------
RAW_NAME = {"SALARY": "Salary", "OCEDRLP": "Job related to degree", "AGE": "Age",
            "HRSWK": "Hours worked per week", "EMSIZE": "Employer size", "SUPWK": "Supervises others",
            "DGRDG": "Degree level", "EMSECSM": "Employer sector", "WAPRI": "Primary work activity",
            "SEX_2023": "Sex", **{c: f"Values {v}" for c, v in FAC_NAME.items()},
            **{c: f"O*NET occupation: {c.split('ONET_WV_')[1].replace('_', ' ')}" for c in D}}
GNAME = {"A": "Background", "B": "Work conditions", "C": "Personal values", "D": "O*NET occupation values"}
pi = pd.read_csv(AL / "forest_tabm_aligned_permutation_importance.csv").head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
yy = np.arange(len(pi))
ax.barh(yy, pi.mean_auc_drop, xerr=pi.sd_across_folds, height=0.6,
        color=[GROUP_COLOR[GNAME[g]] for g in pi.group], error_kw={"ecolor": INK2, "lw": 1})
ax.set_yticks(yy, [RAW_NAME[f] for f in pi.feature], color=INK)
ax.set_xlabel("Drop in AUC when the feature is shuffled")
ax.set_title("Random forest: most important features (top 15)")
shown = [GNAME[g] for g in dict.fromkeys(pi.group[::-1])]
ax.legend(handles=[Patch(color=GROUP_COLOR[g], label=g) for g in shown],
          loc="lower right", frameon=False, fontsize=9.5)
recessive_grid(ax)
fig.savefig(OUT / "fig5_rf_feature_importance.png")
plt.close(fig)

# ---- Fig 6: logistic regression coefficients (oriented, standardized) ---------------
Z = (oriented - oriented.mean()) / oriented.std()
lr = LogisticRegression(class_weight="balanced", max_iter=3000).fit(Z, y)
coef = pd.Series(lr.coef_[0], index=Z.columns)
coef = coef.reindex(coef.abs().sort_values(ascending=False).index)
coef.round(4).rename("std_coef").to_csv(OUT / "logreg_standardized_coefficients.csv")
top = coef.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
yy = np.arange(len(top))
ax.barh(yy, top.values, height=0.6, color=[BLUE if v > 0 else RED for v in top.values])
for i, v in enumerate(top.values):
    ax.text(v + (0.005 if v > 0 else -0.005), i, f"{v:+.2f}", va="center",
            ha="left" if v > 0 else "right", fontsize=9.5, color=INK)
ax.set_yticks(yy, top.index, color=INK)
ax.axvline(0, color=INK2, lw=1)
lim = top.abs().max() * 1.3
ax.set_xlim(-lim, lim)
ax.set_xlabel("Effect of a 1-SD increase, holding the others fixed (log-odds of satisfied)")
ax.set_title("Logistic regression: what pushes toward satisfied (top 15)")
recessive_grid(ax)
fig.savefig(OUT / "fig6_logreg_coefficients.png")
plt.close(fig)

# ---- Fig 7: satisfaction rate by level, top features ---------------------------------
panels = [
    ("Job related to degree", df["OCEDRLP"].map({1: "Closely", 2: "Somewhat", 3: "Not"}),
     ["Not", "Somewhat", "Closely"]),
    ("Salary (quintile)", pd.qcut(df["SALARY"], 5, labels=["Lowest", "2", "3", "4", "Highest"]),
     ["Lowest", "2", "3", "4", "Highest"]),
    ("Age", pd.cut(df["AGE"], [0, 29, 39, 49, 59, 99], labels=["<30", "30s", "40s", "50s", "60+"]),
     ["<30", "30s", "40s", "50s", "60+"]),
    ("How important is responsibility?", df["FACRESP"].map({1: "Very", 2: "Somewhat", 3: "A little", 4: "Not"}),
     ["Not", "A little", "Somewhat", "Very"]),
]
fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
for ax, (title, level, order) in zip(axes, panels):
    rate = pd.Series(y).groupby(level.values).mean().reindex(order) * 100
    ax.bar(range(len(order)), rate.values, width=0.65, color=BLUE)
    for i, v in enumerate(rate.values):
        ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(order)), order, fontsize=9.5)
    ax.set_title(title, fontsize=11.5)
    ax.set_ylim(0, 105)
    recessive_grid(ax, "y")
axes[0].set_ylabel("% satisfied")
fig.suptitle("Share of workers satisfied, by level of the strongest features",
             x=0.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "fig7_satisfaction_rate_by_level.png")
plt.close(fig)

print("\nTop correlations:\n", corr.head(12)[["feature", "spearman_r"]].round(3).to_string(index=False))
print("\nWrote figures to", OUT)
