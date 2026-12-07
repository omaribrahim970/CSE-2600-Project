"""Logistic regression for 2nd/3rd attempt success (Group 9, CSE 2600).

The logistic-regression part of model.py, as a script that runs on its own.
Run build_dataset.py first, then:  python logistic_regression.py <work_dir>

Split: 20% of lifters -> test; of the rest, 10% -> validation (tuning), 90% -> training.
No lifter appears in more than one set.
Outputs in <work_dir>/lr/: lr_coefficients.csv, lr_jump_odds_ratios.csv, lr_results.json
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import SplineTransformer

W = Path(sys.argv[1])
OUT = W / "lr"
OUT.mkdir(exist_ok=True)
T0 = time.time()


def say(*m):
    print(f"[{time.time() - T0:7.1f}s]", *m, flush=True)



rng = np.random.default_rng(42)
a = pd.read_parquet(W / "attempts.parquet")
a["cell"] = a["lift"] + "_" + a["attempt"].astype(str)
CELLS = sorted(a["cell"].unique())
top_feds = a["Federation"].value_counts().index[:20]
a["fed"] = np.where(a["Federation"].isin(top_feds), a["Federation"], "Other")
a["first_meet"] = (a["n_prior_meets"] == 0).astype(int)
a["lifter"] = pd.factorize(a["Name"])[0]
a = a.drop(columns=["Name", "MeetName", "Federation", "Date", "entry_id"])
for c in ["cell", "lift", "Sex", "Equipment", "fed", "Tested"]:
    a[c] = a[c].astype("category")

# ------------------------------------------------------------------ lifter-grouped split
n_l = a["lifter"].max() + 1
perm = rng.permutation(n_l)
n_test = int(0.2 * n_l)
n_val = int(0.1 * (n_l - n_test))
role_of_lifter = np.full(n_l, "train", dtype=object)
role_of_lifter[perm[:n_test]] = "test"
role_of_lifter[perm[n_test:n_test + n_val]] = "val"
a["role"] = role_of_lifter[a["lifter"].to_numpy()]
split_info = {r: {"rows": int((a.role == r).sum()), "lifters": int(a.loc[a.role == r, "lifter"].nunique()),
                  "success_rate": float(a.loc[a.role == r, "made"].mean())} for r in ["train", "val", "test"]}
say("split", split_info)


def derive(d):
    """(Re)compute every feature that depends on the attempt weight. Used for counterfactuals."""
    d = d.copy()
    d["jump_kg"] = d["weight_kg"] - d["prev_weight_kg"]
    d["jump_pct"] = 100 * d["jump_kg"] / d["prev_weight_kg"]
    d["jump_from_opener_pct"] = 100 * (d["weight_kg"] - d["opener_kg"]) / d["opener_kg"]
    d["rel_bw"] = d["weight_kg"] / d["BodyweightKg"]
    d["pct_prior_best"] = 100 * d["weight_kg"] / d["prior_best_kg"]
    return d


a = derive(a)

# categories used for the dummy columns
CATS = {c: sorted(a[c].astype(str).unique()) for c in ["lift", "Sex", "Equipment", "fed"]}


# ------------------------------------------------------------------ LR design
SPL = ["pct_prior_best", "rel_bw", "Age", "BodyweightKg", "prior_make_rate", "log_prior_meets", "log_days_since"]
CLIP = {"pct_prior_best": (60, 130), "rel_bw": (0.3, 4.5), "Age": (12, 75), "BodyweightKg": (40, 180)}
MISS = ["pct_prior_best", "Age", "BodyweightKg", "prior_make_rate", "log_days_since"]
LIN = ["log_weight", "misses_earlier_lifts", "bombed_earlier_lift", "log_prior_attempts", "year",
       "prev_jump_pct0", "jump_from_opener_pct", "opener_made", "first_meet"]


class LRDesign:
    def __init__(self, spline_jump=False, simple=False):
        self.spline_jump, self.simple = spline_jump, simple

    def _base(self, d):
        b = pd.DataFrame(index=d.index)
        b["log_prior_meets"] = np.log1p(d["n_prior_meets"])
        b["log_days_since"] = np.log1p(d["days_since_last"])
        b["log_weight"] = np.log(d["weight_kg"])
        b["log_prior_attempts"] = np.log1p(d["prior_attempts"])
        b["prev_jump_pct0"] = d["prev_jump_pct"].fillna(0.0)
        for c in ["pct_prior_best", "rel_bw", "Age", "BodyweightKg", "prior_make_rate", "misses_earlier_lifts",
                  "bombed_earlier_lift", "year", "jump_from_opener_pct", "opener_made", "first_meet"]:
            b[c] = d[c]
        for c, (lo, hi) in CLIP.items():
            b[c] = b[c].clip(lo, hi)
        return b

    def fit(self, d):
        if self.simple:
            return self
        b = self._base(d)
        self.med = {c: float(b[c].median()) for c in SPL + LIN}
        bf = b.fillna(self.med)
        self.spl = {c: SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False)
                    .fit(bf[[c]].sample(min(len(bf), 300_000), random_state=0)) for c in SPL}
        if self.spline_jump:
            self.jspl = SplineTransformer(n_knots=6, degree=3, knots="quantile", include_bias=False).fit(
                d[["jump_pct"]].sample(min(len(d), 300_000), random_state=0))
        self.mu = bf[LIN].mean()
        self.sd = bf[LIN].std().replace(0, 1)
        return self

    def transform(self, d):
        cols, names = [], []
        cell, pm, j = d["cell"].to_numpy(), d["prev_made"].to_numpy(), d["jump_pct"].to_numpy()
        for c in CELLS:  # cell x previous-outcome intercepts (reference: Bench_2, prev missed)
            for p in (0, 1):
                if c == CELLS[0] and p == 0:
                    continue
                cols.append(((cell == c) & (pm == p)).astype(np.float32)); names.append(f"{c}|prev{p}")
        for c in CELLS:  # jump slope (per 1 percentage point) for every cell x previous outcome
            for p in (0, 1):
                cols.append(j * ((cell == c) & (pm == p))); names.append(f"jump|{c}|prev{p}")
        if not self.simple:
            b = self._base(d)
            for c in MISS:
                cols.append(b[c].isna().astype(float).to_numpy()); names.append(f"missing|{c}")
            bf = b.fillna(self.med)
            for c in SPL:
                S = self.spl[c].transform(bf[[c]])
                for k in range(S.shape[1]):
                    cols.append(S[:, k]); names.append(f"spline|{c}|{k}")
            Z = (bf[LIN] - self.mu) / self.sd
            for c in LIN:
                cols.append(Z[c].to_numpy()); names.append(c)
            for c, ref in [("Sex", "F"), ("Equipment", "Raw")]:
                for v in CATS[c]:
                    if v != ref:
                        cols.append((d[c] == v).to_numpy().astype(float)); names.append(f"{c}={v}")
            for v in CATS["fed"]:
                if v != "Other":
                    cols.append((d["fed"] == v).to_numpy().astype(float)); names.append(f"fed={v}")
            if self.spline_jump:
                S = self.jspl.transform(d[["jump_pct"]])
                for k in range(S.shape[1]):
                    cols.append(S[:, k]); names.append(f"spline|jump|{k}")
        self.names = names
        return np.column_stack([np.asarray(c, dtype=np.float32) for c in cols])


def metrics(y, p, w=None):
    return {"auc": float(roc_auc_score(y, p, sample_weight=w)), "logloss": float(log_loss(y, p, sample_weight=w)),
            "brier": float(brier_score_loss(y, p, sample_weight=w))}


tr, va, te = (a[a.role == r].reset_index(drop=True) for r in ["train", "val", "test"])
del a
gc.collect()
y_tr, y_va, y_te = tr["made"].to_numpy(), va["made"].to_numpy(), te["made"].to_numpy()

# subsample of training lifters used for tuning (speed)
tr_lifters = tr["lifter"].unique()
tune_l = set(rng.choice(tr_lifters, size=int(0.4 * len(tr_lifters)), replace=False))
tu = tr[tr["lifter"].isin(tune_l)]
tuning = []

# ------------------------------------------------------------------ LR tuning
for spline_jump in (False, True):
    des = LRDesign(spline_jump=spline_jump).fit(tu)
    Xtu, Xva = des.transform(tu), des.transform(va)
    for C in (0.01, 1.0):
        m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=100).fit(Xtu, tu["made"])
        r = metrics(y_va, m.predict_proba(Xva)[:, 1])
        tuning.append({"model": "LR", "spline_jump": spline_jump, "C": C, **r})
        say("LR tune", tuning[-1])
    del Xtu, Xva
best_lr = min((t for t in tuning if t["model"] == "LR"), key=lambda t: t["logloss"])

# ------------------------------------------------------------------ final models
base_rate = float(y_tr.mean())

simple = LRDesign(simple=True).fit(tr)
m_simple = LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=100).fit(simple.transform(tr), y_tr)
say("simple LR fit")

lr_des = LRDesign(spline_jump=best_lr["spline_jump"]).fit(tr)
X_tr = lr_des.transform(tr)
m_lr = LogisticRegression(C=best_lr["C"], solver="newton-cholesky", max_iter=100).fit(X_tr, y_tr)
say("full LR fit", X_tr.shape)

# Odds ratios come from a linear-jump LR (the "interpretation model") so that each
# jump slope is the whole jump effect for its cell; if the tuned predictive LR is also
# linear in jump, this is the same model.
del X_tr
gc.collect()
if best_lr["spline_jump"]:
    int_des = LRDesign(spline_jump=False).fit(tr)
    X_int = int_des.transform(tr)
    m_int = LogisticRegression(C=best_lr["C"], solver="newton-cholesky", max_iter=100).fit(X_int, y_tr)
    say("interpretation LR fit")
else:
    int_des, m_int = lr_des, m_lr
    X_int = int_des.transform(tr)
p_tr = m_int.predict_proba(X_int)[:, 1]


def with_const(blk):
    return np.column_stack([np.ones(len(blk)), blk.astype(np.float64)])


wts = p_tr * (1 - p_tr)
H = np.zeros((X_int.shape[1] + 1,) * 2)
for s in range(0, len(X_int), 200_000):
    blk = with_const(X_int[s:s + 200_000])
    H += blk.T @ (blk * wts[s:s + 200_000, None])
H[1:, 1:] += np.eye(H.shape[0] - 1) / best_lr["C"]  # L2 penalty term
order = np.argsort(tr["lifter"].to_numpy(), kind="stable")
codes = tr["lifter"].to_numpy()[order]
resid = (y_tr - p_tr)[order]
meat = np.zeros_like(H)
for s in range(0, len(order), 200_000):
    idx = order[s:s + 200_000]
    sc = with_const(X_int[idx]) * resid[s:s + 200_000, None]
    c = codes[s:s + 200_000]
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    G = np.add.reduceat(sc, starts, axis=0)
    meat += G.T @ G  # a lifter split across a chunk border adds a negligible cross-term
Hinv = np.linalg.inv(H)
n_g = tr["lifter"].nunique()
V = Hinv @ meat @ Hinv * n_g / (n_g - 1)
del X_int
gc.collect()
names = ["intercept"] + int_des.names
beta = np.r_[m_int.intercept_, m_int.coef_.ravel()]
se = np.sqrt(np.diag(V))
coef = pd.DataFrame({"term": names, "beta": beta, "se": se})
coef.to_csv(OUT / "lr_coefficients.csv", index=False)
jump_or = coef[coef.term.str.startswith("jump|")].copy()
jump_or["cell"] = jump_or.term.str.split("|").str[1]
jump_or["prev_made"] = jump_or.term.str.split("|").str[2].str[-1].astype(int)
jump_or["or_per_pp"] = np.exp(jump_or.beta)
jump_or["or_lo"] = np.exp(jump_or.beta - 1.96 * jump_or.se)
jump_or["or_hi"] = np.exp(jump_or.beta + 1.96 * jump_or.se)
jump_or.to_csv(OUT / "lr_jump_odds_ratios.csv", index=False)
say("sandwich done")


# ------------------------------------------------------------------ test evaluation (logistic regression)
p_test = {"Base rate": np.full(len(te), base_rate),
          "Simple LR": m_simple.predict_proba(simple.transform(te))[:, 1],
          "Logistic regression": m_lr.predict_proba(lr_des.transform(te))[:, 1]}
test_metrics = {k: metrics(y_te, p) for k, p in p_test.items()}
for k, r in test_metrics.items():
    say("test", k, r)
json.dump({"split": split_info, "base_rate_train": base_rate, "best_lr": best_lr,
           "lr_tuning": tuning, "n_lr_columns": len(lr_des.names), "test_metrics": test_metrics},
          open(OUT / "lr_results.json", "w"), indent=2)
say("done")
