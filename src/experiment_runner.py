"""Automated experiments for the recall model (Capstone Step 7).

One entry point runs everything, start to finish, and writes every result
to `results/`:

    python -m src.experiment_runner --data notebooks/data/clean/reviews_clean.parquet

Stages
  1. split    learners into train and test (test learners are never seen)
  2. compare  every model in recall_models.get_models() with grouped 5-fold CV
  3. tune     the strongest models with randomized search (same grouped CV)
  4. final    refit the best models and ensembles on the full training set,
              score them once on the held-out learners, and time and size them

The notebook `notebooks/capstone_7_experiment_models.ipynb` calls the same
functions and adds the plots and the write-up.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_validate

from .recall_models import SEED, add_features, get_models, hgb, _linear, _tree

# Reference models refit on the full training set next to the tuned ones
BASELINES = ["Majority rate (dummy)", "Half-life regression (log loss)", "Logistic regression"]

SCORING = {"log_loss": "neg_log_loss", "auc": "roc_auc", "brier": "neg_brier_score"}
COLUMNS = ["source", "user_id", "item_id", "delta_days", "log_delta", "same_day", "n_reviews",
           "n_correct", "item_difficulty", "difficulty_missing", "p_recall", "recalled"]

# Rough cloud price used to turn CPU time into money.  A general-purpose
# 4 vCPU on-demand instance is in the order of $0.15-0.20 per hour.
USD_PER_INSTANCE_HOUR = 0.17


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------

def load_and_split(path, test_share=0.2, train_rows=2_000_000, test_rows=500_000,
                   dev_rows=300_000, max_rows_per_user=200, seed=SEED):
    """Split by learner, then sample.

    * Every learner is either in train or in test, never both (Step 5: power
      users must not sit on both sides).
    * At most `max_rows_per_user` rows per learner, so heavy users can't dominate.
    * `dev` is a smaller slice of the training learners for the many CV runs.
    """
    df = pd.read_parquet(path, columns=COLUMNS)
    rng = np.random.default_rng(seed)

    users = np.asarray(df["user_id"].unique(), dtype=object)
    rng.shuffle(users)
    test_users = set(users[: int(len(users) * test_share)])
    is_test = df["user_id"].isin(test_users)

    # cap rows per learner (random rows, not the first ones)
    df["_r"] = rng.random(len(df))
    df["_rank"] = df.groupby("user_id")["_r"].rank(method="first")
    df = df[df["_rank"] <= max_rows_per_user]
    is_test = is_test.loc[df.index]

    def sample(frame, n):
        return frame.sample(min(n, len(frame)), random_state=seed) if n else frame

    train = sample(df[~is_test], train_rows).drop(columns=["_r", "_rank"])
    test = sample(df[is_test], test_rows).drop(columns=["_r", "_rank"])
    dev = train.sample(min(dev_rows, len(train)), random_state=seed)
    del df

    train, test, dev = (add_features(x).reset_index(drop=True) for x in (train, test, dev))
    assert not set(train["user_id"]) & set(test["user_id"]), "a learner is in both train and test"
    return train, dev, test


def learner_codes(df):
    """Learner IDs as integers.  GroupKFold is very slow on string IDs."""
    return pd.factorize(df["user_id"])[0]


def cv_splitter(n_splits=5):
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


# ---------------------------------------------------------------------------
# 2. Compare every model
# ---------------------------------------------------------------------------

def compare_models(dev, models=None, n_splits=5, out_csv=None, verbose=True):
    """Grouped K-fold CV of every model.  Returns one row per model (mean and sd over folds)."""
    models = models or get_models()
    X, y, groups = dev, dev["recalled"].to_numpy(), learner_codes(dev)
    rows = []
    for name, spec in models.items():
        t0 = time.perf_counter()
        cv = cross_validate(clone(spec["estimator"]), X, y, groups=groups, cv=cv_splitter(n_splits),
                            scoring=SCORING, return_train_score=True, n_jobs=1, error_score="raise")
        row = dict(model=name, family=spec["family"], loss=spec["loss"], features=spec["features"])
        for k in SCORING:
            sign = -1 if k in ("log_loss", "brier") else 1
            row[f"cv_{k}"] = sign * cv[f"test_{k}"].mean()
            row[f"cv_{k}_sd"] = cv[f"test_{k}"].std()
            row[f"train_{k}"] = sign * cv[f"train_{k}"].mean()
        row["fit_seconds"] = cv["fit_time"].mean()
        row["score_seconds"] = cv["score_time"].mean()
        row["wall_seconds"] = time.perf_counter() - t0
        rows.append(row)
        if verbose:
            print(f"{name:40s} log loss {row['cv_log_loss']:.4f} ± {row['cv_log_loss_sd']:.4f}  "
                  f"AUC {row['cv_auc']:.4f}  fit {row['fit_seconds']:.1f}s")
    res = pd.DataFrame(rows)
    res["overfit_gap"] = res["cv_log_loss"] - res["train_log_loss"]
    res = res.sort_values("cv_log_loss").reset_index(drop=True)
    if out_csv:
        res.to_csv(out_csv, index=False)
    return res


# ---------------------------------------------------------------------------
# 3. Tune
# ---------------------------------------------------------------------------

def search_spaces():
    """Model -> (pipeline, parameter distributions)."""
    return {
        "Gradient boosting": (_tree(hgb()), {
            "model__learning_rate": loguniform(0.02, 0.3),
            "model__max_leaf_nodes": randint(8, 128),
            "model__min_samples_leaf": randint(20, 1000),
            "model__l2_regularization": loguniform(1e-3, 10),
            "model__max_features": uniform(0.5, 0.5),
        }),
        "Logistic regression": (_linear(LogisticRegression(max_iter=1000)), {
            "model__C": loguniform(1e-3, 1e2),
        }),
        "Random forest": (get_models()["Random forest"]["estimator"], {
            "model__max_depth": randint(6, 24),
            "model__min_samples_leaf": randint(5, 500),
            "model__max_features": uniform(0.2, 0.7),
        }),
    }


def tune_models(dev, n_iter=20, n_splits=3, out_dir=None, names=None, verbose=True):
    """Randomized search per model.  Returns {name: fitted RandomizedSearchCV}."""
    X, y, groups = dev, dev["recalled"].to_numpy(), learner_codes(dev)
    searches = {}
    for name, (pipe, space) in search_spaces().items():
        if names and name not in names:
            continue
        iters = n_iter if len(space) > 1 else min(n_iter, 10)
        t0 = time.perf_counter()
        search = RandomizedSearchCV(pipe, space, n_iter=iters, scoring=SCORING, refit="log_loss",
                                    cv=cv_splitter(n_splits), random_state=SEED, n_jobs=1,
                                    return_train_score=True)
        search.fit(X, y, groups=groups)
        searches[name] = search
        if verbose:
            print(f"{name:25s} best CV log loss {-search.best_score_:.4f}  "
                  f"({iters} settings x {n_splits} folds, {time.perf_counter() - t0:.0f}s)")
            print("   ", {k.replace("model__", ""): (round(v, 4) if isinstance(v, float) else v)
                          for k, v in search.best_params_.items()})
        if out_dir:
            pd.DataFrame(search.cv_results_).to_csv(Path(out_dir) / f"tuning_{name.replace(' ', '_').lower()}.csv",
                                                    index=False)
    return searches


# ---------------------------------------------------------------------------
# 4. Ensembles, final fit, held-out test
# ---------------------------------------------------------------------------

def build_ensembles(tuned, train):
    """Soft vote and stack of the tuned models.  Stacking's inner CV is grouped by learner."""
    members = [(n.split()[0].lower(), clone(s.best_estimator_)) for n, s in tuned.items()]
    vote = VotingClassifier(members, voting="soft")
    inner = list(cv_splitter(3).split(train, train["recalled"], groups=learner_codes(train)))
    stack = StackingClassifier(members, final_estimator=LogisticRegression(), cv=inner,
                               stack_method="predict_proba", n_jobs=1)
    return {"Ensemble: soft vote": vote, "Ensemble: stacking": stack}


def model_size_mb(model):
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    return buf.getbuffer().nbytes / 1e6


def evaluate(model, test):
    y = test["recalled"].to_numpy()
    t0 = time.perf_counter()
    p = model.predict_proba(test)[:, 1]
    predict_seconds = time.perf_counter() - t0
    out = dict(log_loss=log_loss(y, p, labels=[0, 1]), auc=roc_auc_score(y, p),
               brier=brier_score_loss(y, p), accuracy=accuracy_score(y, p >= 0.5),
               f1_forgot=f1_score(1 - y, p < 0.5),
               predict_ms_per_1k=1000 * predict_seconds / len(test) * 1000)
    duo = test["source"].to_numpy() == "duolingo"
    if duo.any():   # the Duolingo paper's metric: mean absolute error against the session's share correct
        out["duolingo_mae_p_recall"] = np.abs(test.loc[duo, "p_recall"].to_numpy() - p[duo]).mean()
    for s in np.unique(test["source"]):
        m = test["source"].to_numpy() == s
        out[f"log_loss_{s}"] = log_loss(y[m], p[m], labels=[0, 1])
        out[f"auc_{s}"] = roc_auc_score(y[m], p[m])
    return out, p


def final_fit_and_test(candidates, train, test, model_dir=None, verbose=True):
    """Fit each candidate on the full training set, score on held-out learners."""
    rows, preds, fitted = [], {}, {}
    for name, est in candidates.items():
        t0 = time.perf_counter()
        model = clone(est).fit(train, train["recalled"].to_numpy())
        fit_seconds = time.perf_counter() - t0
        scores, p = evaluate(model, test)
        row = dict(model=name, train_rows=len(train), fit_seconds=fit_seconds,
                   size_mb=model_size_mb(model),
                   train_cost_usd=fit_seconds / 3600 * USD_PER_INSTANCE_HOUR, **scores)
        rows.append(row)
        preds[name], fitted[name] = p, model
        if model_dir:
            joblib.dump(model, Path(model_dir) / f"{name.replace(' ', '_').replace(':', '').lower()}.joblib",
                        compress=3)
        if verbose:
            print(f"{name:32s} test log loss {row['log_loss']:.4f}  AUC {row['auc']:.4f}  "
                  f"fit {fit_seconds:.0f}s  size {row['size_mb']:.1f} MB")
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True), preds, fitted


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="notebooks/data/clean/reviews_clean.parquet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", default="notebooks/data/models")
    ap.add_argument("--train-rows", type=int, default=2_000_000)
    ap.add_argument("--test-rows", type=int, default=500_000)
    ap.add_argument("--dev-rows", type=int, default=300_000)
    ap.add_argument("--n-iter", type=int, default=20)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.models)             # git-ignored: models are large and rebuilt by this script
    model_dir.mkdir(parents=True, exist_ok=True)

    train, dev, test = load_and_split(args.data, train_rows=args.train_rows,
                                      test_rows=args.test_rows, dev_rows=args.dev_rows)
    print(f"train {len(train):,}  dev {len(dev):,}  test {len(test):,} rows")

    compare_models(dev, out_csv=out / "cv_model_comparison.csv")
    tuned = tune_models(dev, n_iter=args.n_iter, out_dir=out)
    baselines = get_models()
    candidates = {n: baselines[n]["estimator"] for n in BASELINES}
    candidates.update({f"{n} (tuned)": s.best_estimator_ for n, s in tuned.items()})
    candidates.update(build_ensembles(tuned, train))
    final, _, _ = final_fit_and_test(candidates, train, test, model_dir=model_dir)
    final.to_csv(out / "final_test_results.csv", index=False)
    (out / "best_params.json").write_text(json.dumps(
        {n: {k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in s.best_params_.items()}
         for n, s in tuned.items()}, indent=2))


if __name__ == "__main__":
    main()
