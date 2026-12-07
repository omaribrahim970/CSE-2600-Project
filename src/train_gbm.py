"""
Gradient boosting model (LightGBM) for predicting whether a 2nd or 3rd
powerlifting attempt is made.

Run from the repo root:
    python src/train_gbm.py            # one fit with default settings
    python src/train_gbm.py --tune     # small search over tree size first

What it does
1. Loads data/openipf_attempts_cleaned.parquet.
2. Splits lifters into train / validation / test with the same code as
   logistic_regression.py (20% of lifters to test, 10% of the rest to
   validation, seed 42), so both models are scored on the same lifters.
   No lifter appears in more than one set.
3. Uses the validation lifters for early stopping (and for --tune).
   The test set is only touched once, at the end.
4. Fits a baseline (success rate per lift x attempt number) and LightGBM.
5. Writes metrics, plots, the model and test predictions to results/gbm/.
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "openipf_attempts_cleaned.parquet"
OUT = ROOT / "results" / "gbm"

SEED = 42
TARGET = "made"

# Everything here is known before the attempt is taken (see data/README.md).
# Left out on purpose: Name, entry_id, MeetName, Date (identifiers),
# Tested (99.96% "Yes", so it carries no information).
CATEGORICAL = ["lift", "Sex", "Equipment", "Federation"]
NUMERIC = [
    "attempt",
    "Age",
    "BodyweightKg",
    "weight_kg",
    "prev_weight_kg",
    "prev_made",
    "opener_kg",
    "opener_made",
    "jump_kg",
    "jump_pct",
    "prev_jump_pct",
    "misses_earlier_lifts",
    "bombed_earlier_lift",
    "n_prior_meets",
    "days_since_last",
    "prior_best_kg",
    "pct_prior_best",
    "prior_attempts",
    "prior_make_rate",
    "rel_bw",
    "year",
]
FEATURES = CATEGORICAL + NUMERIC

BASE_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "cat_smooth": 20,
    "seed": SEED,
    "verbose": -1,
    "num_threads": 0,
}


# ---------------------------------------------------------------- data + split
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA, columns=["Name", "entry_id", TARGET] + FEATURES)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def get_split(df: pd.DataFrame) -> np.ndarray:
    """
    Return 'train' / 'val' / 'test' for each row, using exactly the same split
    as logistic_regression.py, so both models are scored on the same lifters:
    20% of lifters -> test; of the rest, 10% -> validation, 90% -> training.

    The split depends on row order (lifters are numbered in order of first
    appearance), so df must be the unfiltered, unsorted cleaned parquet file.
    """
    rng = np.random.default_rng(SEED)
    lifter = pd.factorize(df["Name"])[0]
    n_l = lifter.max() + 1
    perm = rng.permutation(n_l)
    n_test = int(0.2 * n_l)
    n_val = int(0.1 * (n_l - n_test))
    role_of_lifter = np.full(n_l, "train", dtype=object)
    role_of_lifter[perm[:n_test]] = "test"
    role_of_lifter[perm[n_test:n_test + n_val]] = "val"
    return role_of_lifter[lifter]


# --------------------------------------------------------------------- models
def baseline_predict(train: pd.DataFrame, other: pd.DataFrame) -> np.ndarray:
    """Success rate for each lift x attempt number, learned on train."""
    rates = train.groupby(["lift", "attempt"], observed=True)[TARGET].mean()
    keys = pd.MultiIndex.from_frame(other[["lift", "attempt"]].astype({"lift": str}))
    rates.index = rates.index.set_levels(rates.index.levels[0].astype(str), level=0)
    return rates.reindex(keys).to_numpy()


def fit_gbm(fit: pd.DataFrame, val: pd.DataFrame, params: dict):
    dfit = lgb.Dataset(fit[FEATURES], fit[TARGET], categorical_feature=CATEGORICAL)
    dval = lgb.Dataset(val[FEATURES], val[TARGET], reference=dfit)
    model = lgb.train(
        params,
        dfit,
        num_boost_round=3000,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
    )
    return model


def tune(fit: pd.DataFrame, val: pd.DataFrame) -> dict:
    """Small grid over tree size, judged on validation log loss only."""
    results = []
    for num_leaves in [31, 63, 127]:
        for min_child in [50, 200, 1000]:
            params = {**BASE_PARAMS, "num_leaves": num_leaves, "min_child_samples": min_child}
            t = time.time()
            m = fit_gbm(fit, val, params)
            ll = log_loss(val[TARGET], m.predict(val[FEATURES], num_iteration=m.best_iteration))
            results.append({"num_leaves": num_leaves, "min_child_samples": min_child,
                            "val_logloss": ll, "trees": m.best_iteration,
                            "seconds": round(time.time() - t)})
            print(results[-1])
    res = pd.DataFrame(results).sort_values("val_logloss")
    res.to_csv(OUT / "tuning_results.csv", index=False)
    best = res.iloc[0]
    return {**BASE_PARAMS, "num_leaves": int(best.num_leaves),
            "min_child_samples": int(best.min_child_samples)}


# ---------------------------------------------------------------------- plots
def plot_roc(y, preds: dict):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curve, test lifters")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "roc.png", dpi=150)
    plt.close(fig)


def plot_calibration(y, preds: dict):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, p in preds.items():
        frac, mean_pred = calibration_curve(y, p, n_bins=15, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", ms=3, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="Predicted chance of success", ylabel="Actual success rate",
           title="Calibration, test lifters")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=150)
    plt.close(fig)


def plot_importance(model):
    imp = pd.Series(model.feature_importance("gain"), index=model.feature_name())
    imp = (imp / imp.sum()).sort_values()
    imp.to_csv(OUT / "feature_importance.csv", header=["share_of_gain"])
    fig, ax = plt.subplots(figsize=(6, 7))
    imp.plot.barh(ax=ax)
    ax.set(xlabel="Share of total gain", title="LightGBM feature importance (gain)")
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close(fig)
    return imp


def what_if_jump(model, test: pd.DataFrame, n_per_lift=20000):
    """
    Model's predicted success as the jump changes, holding everything else
    about the lifter fixed. For a sample of real test attempts, we set the
    jump to each value on a grid and recompute the columns that depend on it
    (weight, jump_kg, rel_bw, pct_prior_best), then average the predictions.

    This shows what the model learned, not a causal effect: in the real data
    lifters choose their jump based on how the earlier attempt felt.
    """
    grid = np.arange(0, 15.5, 0.5)
    rows = []
    rng = np.random.default_rng(SEED)
    for lift in ["Squat", "Bench", "Deadlift"]:
        for att in [2, 3]:
            sub = test[(test["lift"] == lift) & (test["attempt"] == att) & (test["prev_made"] == 1)]
            sub = sub.iloc[rng.choice(len(sub), min(n_per_lift, len(sub)), replace=False)]
            for j in grid:
                x = sub[FEATURES].copy()
                x["jump_pct"] = j
                x["weight_kg"] = x["prev_weight_kg"] * (1 + j / 100)
                x["jump_kg"] = x["weight_kg"] - x["prev_weight_kg"]
                x["rel_bw"] = x["weight_kg"] / x["BodyweightKg"]
                x["pct_prior_best"] = 100 * x["weight_kg"] / x["prior_best_kg"]
                p = model.predict(x, num_iteration=model.best_iteration).mean()
                rows.append({"lift": lift, "attempt": att, "jump_pct": j, "pred": p})
    curve = pd.DataFrame(rows)
    curve.to_csv(OUT / "jump_curve.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, att in zip(axes, [2, 3]):
        for lift, g in curve[curve["attempt"] == att].groupby("lift"):
            ax.plot(g["jump_pct"], g["pred"], label=lift)
        ax.set(title=f"Attempt {att} (previous attempt made)",
               xlabel="Jump over previous attempt (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Average predicted chance of success")
    axes[1].legend()
    fig.suptitle("LightGBM: predicted success vs. jump size, other features held fixed")
    fig.tight_layout()
    fig.savefig(OUT / "jump_curve.png", dpi=150)
    plt.close(fig)
    return curve


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="grid search tree size on validation set")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    df = load_data()
    role = get_split(df)
    train, val, test = df[role == "train"], df[role == "val"], df[role == "test"]
    fit = train  # the model is fit on training lifters; val is only for early stopping/tuning
    for name, d in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:5s} rows={len(d):,}  lifters={d['Name'].nunique():,}  success={d[TARGET].mean():.4f}")

    params = tune(fit, val) if args.tune else BASE_PARAMS
    model = fit_gbm(fit, val, params)
    print(f"best iteration: {model.best_iteration}")

    y = test[TARGET].to_numpy()
    p_gbm = model.predict(test[FEATURES], num_iteration=model.best_iteration)
    p_base = baseline_predict(train, test)
    p_const = np.full(len(y), train[TARGET].mean())

    metrics = {
        "test_rows": int(len(y)),
        "test_lifters": int(test["Name"].nunique()),
        "test_success_rate": float(y.mean()),
        "best_iteration": int(model.best_iteration),
        "params": {k: v for k, v in params.items() if k not in ("verbose", "num_threads")},
        "models": {},
    }
    preds = {"Overall rate": p_const, "Baseline (lift x attempt)": p_base, "LightGBM": p_gbm}
    for name, p in preds.items():
        m = {"roc_auc": float(roc_auc_score(y, p)) if name != "Overall rate" else 0.5,
             "log_loss": float(log_loss(y, p))}
        metrics["models"][name] = m
        print(f"{name:28s} AUC={m['roc_auc']:.4f}  log loss={m['log_loss']:.4f}")

    # Same metrics broken down by lift and attempt, for the results page.
    by_group = []
    for (lift, att), g in test.assign(p_gbm=p_gbm, p_base=p_base).groupby(["lift", "attempt"], observed=True):
        by_group.append({"lift": lift, "attempt": att, "n": len(g), "success_rate": g[TARGET].mean(),
                         "auc_baseline": 0.5,  # baseline is constant inside a lift x attempt group
                         "auc_gbm": roc_auc_score(g[TARGET], g["p_gbm"]),
                         "logloss_baseline": log_loss(g[TARGET], g["p_base"], labels=[0, 1]),
                         "logloss_gbm": log_loss(g[TARGET], g["p_gbm"], labels=[0, 1])})
    by_group = pd.DataFrame(by_group)
    by_group.to_csv(OUT / "metrics_by_lift_attempt.csv", index=False)
    print(by_group.round(3).to_string(index=False))

    with open(OUT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_roc(y, {k: v for k, v in preds.items() if k != "Overall rate"})
    plot_calibration(y, {k: v for k, v in preds.items() if k != "Overall rate"})
    imp = plot_importance(model)
    print("top features:\n", imp.sort_values(ascending=False).head(8).round(3).to_string())
    what_if_jump(model, test)

    model.save_model(str(OUT / "lightgbm_model.txt"), num_iteration=model.best_iteration)
    pd.DataFrame({"entry_id": test["entry_id"].to_numpy(), "lift": test["lift"].astype(str).to_numpy(),
                  "attempt": test["attempt"].to_numpy(), "made": y,
                  "p_baseline": p_base, "p_gbm": p_gbm}).to_parquet(OUT / "test_predictions.parquet", index=False)
    print(f"done in {time.time() - t0:.0f}s, outputs in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
