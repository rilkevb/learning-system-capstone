"""Features, preprocessing and the model registry for the recall experiments.

Every model is a scikit-learn estimator that takes the clean review table
(from Step 5) and returns P(recalled) with predict_proba.  That lets one
loop cross-validate, tune and time all of them the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier

SEED = 42
EPS = 1e-4

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

# What the learner has done before, and how long ago.  Known for any review.
HISTORY_FEATURES = [
    "log_delta",        # log(1 + days since last review)
    "same_day",         # gap under a day (Duolingo only)
    "log_n_reviews",    # log(1 + earlier reviews of this item)
    "log_n_correct",
    "log_n_wrong",
    "acc_smoothed",     # (correct + 1) / (reviews + 2): past accuracy, no NaN at 0 reviews
    "is_maimemo",       # which app.  Apps schedule differently
    "log_delta_mm",     # gap x app: lets a linear model give each app its own forgetting slope
]
# What is known about the item itself.
ITEM_FEATURES = ["item_difficulty", "difficulty_missing"]
NUMERIC_FEATURES = HISTORY_FEATURES + ITEM_FEATURES
ITEM_ID = "item_id"     # target-encoded: the item's recall rate, learned inside each training fold


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the clean Step 5 table into model features.  Same rows, more columns."""
    out = df.copy()
    n_wrong = out["n_reviews"] - out["n_correct"]
    out["log_n_reviews"] = np.log1p(out["n_reviews"])
    out["log_n_correct"] = np.log1p(out["n_correct"])
    out["log_n_wrong"] = np.log1p(n_wrong)
    out["acc_smoothed"] = (out["n_correct"] + 1) / (out["n_reviews"] + 2)
    out["is_maimemo"] = (out["source"] == "maimemo").astype("int8")
    out["log_delta_mm"] = out["log_delta"] * out["is_maimemo"]
    # Difficulty is a MaiMemo scale (1-10).  Duolingo has none: 0, and is_maimemo carries the offset.
    out["item_difficulty"] = out["item_difficulty"].fillna(0.0)
    out[ITEM_ID] = out[ITEM_ID].astype(str)
    return out


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def item_encoder() -> TargetEncoder:
    # fit_transform cross-fits (5 folds) so a row never sees its own label
    return TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))


def linear_preprocessor(with_item: bool = True) -> ColumnTransformer:
    parts = [("num", StandardScaler(), NUMERIC_FEATURES if with_item else HISTORY_FEATURES)]
    if with_item:
        parts.append(("item", make_pipeline(item_encoder(), StandardScaler()), [ITEM_ID]))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def tree_preprocessor(with_item: bool = True) -> ColumnTransformer:
    parts = [("num", "passthrough", NUMERIC_FEATURES if with_item else HISTORY_FEATURES)]
    if with_item:
        parts.append(("item", item_encoder(), [ITEM_ID]))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def feature_names(with_item: bool = True) -> list[str]:
    return (NUMERIC_FEATURES + ["item_recall_rate"]) if with_item else list(HISTORY_FEATURES)


# ---------------------------------------------------------------------------
# Custom estimators
# ---------------------------------------------------------------------------

class HalfLifeRegression(ClassifierMixin, BaseEstimator):
    """Half-life regression (Settles & Meeder 2016), the Duolingo paper's model.

    p(recall) = 2 ** (-gap / h),   h = 2 ** (theta . x)

    x = [1, sqrt(1 + correct), sqrt(1 + wrong), app, item difficulty, item recall rate].
    `loss` = "log_loss" (fit on the yes/no outcome) or "squared" (the paper's
    squared error on p).  Fit with L-BFGS and an L2 penalty.
    """

    def __init__(self, loss: str = "log_loss", l2: float = 1e-3, use_item: bool = True):
        self.loss = loss
        self.l2 = l2
        self.use_item = use_item

    def _design(self, X: pd.DataFrame, item_rate: np.ndarray | None) -> np.ndarray:
        n_wrong = X["n_reviews"].to_numpy() - X["n_correct"].to_numpy()
        cols = [
            np.ones(len(X)),
            np.sqrt(1 + X["n_correct"].to_numpy()),
            np.sqrt(1 + n_wrong),
            X["is_maimemo"].to_numpy(),
            X["item_difficulty"].to_numpy() / 10,
        ]
        if item_rate is not None:
            cols.append(item_rate)
        return np.column_stack(cols).astype(float)

    @staticmethod
    def _p(theta, Z, gap):
        h = np.exp2(np.clip(Z @ theta, -20, 20))
        return np.clip(np.exp2(-gap / h), EPS, 1 - EPS), h

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.classes_ = np.array([0, 1])
        item_rate = None
        if self.use_item:
            self.encoder_ = item_encoder()
            item_rate = self.encoder_.fit_transform(X[[ITEM_ID]], y.astype(int)).ravel()
        Z = self._design(X, item_rate)
        gap = X["delta_days"].to_numpy(dtype=float)
        ln2 = np.log(2)

        def objective(theta):
            p, h = self._p(theta, Z, gap)
            dp_dz = p * ln2 * ln2 * gap / h
            if self.loss == "log_loss":
                loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
                dl_dp = -y / p + (1 - y) / (1 - p)
            elif self.loss == "squared":
                loss = (p - y) ** 2
                dl_dp = 2 * (p - y)
            else:
                raise ValueError(self.loss)
            grad = Z.T @ (dl_dp * dp_dz) / len(y) + self.l2 * theta
            return loss.mean() + 0.5 * self.l2 * theta @ theta, grad

        theta0 = np.zeros(Z.shape[1])
        theta0[0] = 3.0                       # start at a half-life of ~8 days
        res = minimize(objective, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.coef_ = res.x
        self.n_iter_ = res.nit
        return self

    def predict_proba(self, X):
        item_rate = self.encoder_.transform(X[[ITEM_ID]]).ravel() if self.use_item else None
        p, _ = self._p(self.coef_, self._design(X, item_rate), X["delta_days"].to_numpy(dtype=float))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class RegressorAsClassifier(ClassifierMixin, BaseEstimator):
    """Fit a regressor on the 0/1 target and read its output as P(recalled).

    Used to compare loss functions: a squared-error regressor on 0/1 minimises
    the Brier score, while a classifier minimises log loss.
    """

    def __init__(self, regressor=None):
        self.regressor = regressor

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.regressor_ = clone(self.regressor).fit(X, np.asarray(y, dtype=float))
        return self

    def predict_proba(self, X):
        p = np.clip(self.regressor_.predict(X), EPS, 1 - EPS)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

def _linear(model, with_item=True):
    return Pipeline([("prep", linear_preprocessor(with_item)), ("model", model)])


def _tree(model, with_item=True):
    return Pipeline([("prep", tree_preprocessor(with_item)), ("model", model)])


def hgb(**params) -> HistGradientBoostingClassifier:
    base = dict(learning_rate=0.1, max_iter=300, max_leaf_nodes=31, min_samples_leaf=100,
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                random_state=SEED)
    base.update(params)
    return HistGradientBoostingClassifier(**base)


def get_models() -> dict[str, dict]:
    """Every model in the comparison.  name -> {estimator, family, loss, features}."""
    m = {}

    def add(name, est, family, loss, features="history + item"):
        m[name] = dict(estimator=est, family=family, loss=loss, features=features)

    # Baselines
    add("Majority rate (dummy)", DummyClassifier(strategy="prior"), "baseline", "-", "none")
    add("Half-life regression (log loss)", HalfLifeRegression("log_loss"), "memory model", "log loss")
    add("Half-life regression (squared)", HalfLifeRegression("squared"), "memory model", "squared error on p")

    # Linear models, different loss functions
    add("Logistic regression (history only)", _linear(LogisticRegression(max_iter=500), with_item=False),
        "linear", "log loss", "history only")
    add("Logistic regression", _linear(LogisticRegression(max_iter=500)), "linear", "log loss")
    add("SGD, log loss", _linear(SGDClassifier(loss="log_loss", alpha=1e-5, random_state=SEED)),
        "linear", "log loss (SGD)")
    add("SGD, modified Huber", _linear(SGDClassifier(loss="modified_huber", alpha=1e-5, random_state=SEED)),
        "linear", "modified Huber")
    add("SGD, hinge + calibration", _linear(CalibratedClassifierCV(
        SGDClassifier(loss="hinge", alpha=1e-5, random_state=SEED), method="sigmoid", cv=3)),
        "linear", "hinge (SVM), Platt-scaled")

    # Probabilistic
    add("Gaussian naive Bayes", _linear(GaussianNB()), "Bayesian", "likelihood")

    # Trees and ensembles of trees
    add("Decision tree (depth 8)", _tree(DecisionTreeClassifier(max_depth=8, min_samples_leaf=100,
                                                                random_state=SEED)), "tree", "Gini")
    add("Random forest", _tree(RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=50,
                                                      max_samples=0.3, n_jobs=-1, random_state=SEED)),
        "bagging", "Gini")
    add("Extra trees", _tree(ExtraTreesClassifier(n_estimators=100, max_depth=14, min_samples_leaf=50,
                                                  max_samples=0.3, bootstrap=True, n_jobs=-1,
                                                  random_state=SEED)), "bagging", "Gini")
    add("Gradient boosting (history only)", _tree(hgb(), with_item=False), "boosting", "log loss", "history only")
    add("Gradient boosting", _tree(hgb()), "boosting", "log loss")
    add("Gradient boosting, squared error", _tree(RegressorAsClassifier(HistGradientBoostingRegressor(
        max_iter=300, early_stopping=True, n_iter_no_change=20, random_state=SEED))),
        "boosting", "squared error (Brier)")

    # Neural network
    add("Neural network (MLP 32-16)", _linear(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-4,
                                                            batch_size=1024, max_iter=40, early_stopping=True,
                                                            random_state=SEED)), "neural net", "log loss")
    return m
