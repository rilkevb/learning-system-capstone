"""Training and scoring at scale (Capstone Step 8).

Three ways to train on more data than fits comfortably in memory:

* sample:   one gradient boosting model on a random sample.  The learning
            curve over sample sizes shows when more rows stop helping.
* shards:   split ALL training rows into shards that each fit in memory, fit
            one gradient boosting model per shard, average their predictions.
            Uses every row; each shard can be trained on a different machine.
* stream:   logistic regression with stochastic gradient descent, updated one
            batch at a time over every row (out-of-core, one pass).

Scoring is always streamed in batches, so it handles any number of rows.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .scale_pipeline import FEATURES, SEED, feature_glob, iter_batches


def rss_gb():
    return psutil.Process().memory_info().rss / 1e9


class PeakMemory:
    """Context manager: highest memory use of this process (Python + DuckDB + scikit-learn) while inside.

        with PeakMemory() as mem:
            ...
        mem.peak_gb
    """

    def __init__(self, every=0.2):
        self.every, self.peak_gb = every, 0.0

    def _watch(self):
        while not self._stop.is_set():
            self.peak_gb = max(self.peak_gb, rss_gb())
            self._stop.wait(self.every)

    def __enter__(self):
        import threading
        self.start_gb = rss_gb()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._watch, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak_gb = max(self.peak_gb, rss_gb())


def tuned_hgb(best_params_path=None, **override):
    """Gradient boosting with the Step 7 tuned settings (results/best_params.json)."""
    params = dict(learning_rate=0.0355, max_leaf_nodes=28, min_samples_leaf=180,
                  l2_regularization=2.1368, max_features=0.5909)
    if best_params_path and Path(best_params_path).exists():
        params.update(json.loads(Path(best_params_path).read_text())["Gradient boosting"])
    params.update(dict(max_iter=500, early_stopping=True, validation_fraction=0.05,
                       n_iter_no_change=20, random_state=SEED))
    params.update(override)
    return HistGradientBoostingClassifier(**params)


def to_xy(df):
    return df[FEATURES].to_numpy(dtype=np.float32), df["recalled"].to_numpy()


def scores(y, p, source=None):
    out = dict(log_loss=log_loss(y, p, labels=[0, 1]), auc=roc_auc_score(y, p), brier=brier_score_loss(y, p))
    if source is not None:
        for s in np.unique(source):
            m = source == s
            out[f"auc_{s}"] = roc_auc_score(y[m], p[m])
            out[f"log_loss_{s}"] = log_loss(y[m], p[m], labels=[0, 1])
    return out


# ---------------------------------------------------------------------------
# Sample learning curve
# ---------------------------------------------------------------------------

def sample_curve(con, out_dir, sizes, total_train, test_df, best_params_path=None, verbose=True,
                 make_model=tuned_hgb, label="tuned"):
    """Fit one boosting model per sample size, score on the same test sample."""
    from .scale_pipeline import load_sample
    Xt, yt = to_xy(test_df)
    rows = []
    for n in sizes:
        gc.collect()
        with PeakMemory() as mem:
            t = time.perf_counter()
            df = load_sample(con, out_dir, "train", n, total_train, columns=FEATURES + ["recalled"])
            load_s = time.perf_counter() - t
            X, y = to_xy(df)
            del df
            t = time.perf_counter()
            model = make_model(best_params_path)
            model.fit(X, y)
            fit_s = time.perf_counter() - t
        p = model.predict_proba(Xt)[:, 1]
        r = dict(model=label, train_rows=len(y), load_seconds=load_s, fit_seconds=fit_s, rounds=model.n_iter_,
                 peak_ram_gb=mem.peak_gb, data_gb=X.nbytes / 1e9, **scores(yt, p))
        rows.append(r)
        if verbose:
            print(f"{label:10s} {len(y):>12,} rows  log loss {r['log_loss']:.4f}  AUC {r['auc']:.4f}  "
                  f"fit {fit_s:.0f}s  rounds {model.n_iter_}  peak RAM {mem.peak_gb:.1f} GB")
        del X, y, model
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Shards: every training row, bounded memory
# ---------------------------------------------------------------------------

class ShardEnsemble:
    """Average of models trained on disjoint shards of the data."""

    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1 - p, p])


def train_shards(con, out_dir, shard_rows, total_train, best_params_path=None, verbose=True, **hgb_params):
    """Split training rows into shards by the stored random number `rnd`.
    Each shard is loaded, fit and freed before the next one."""
    k = int(np.ceil(total_train / shard_rows))
    models, log = [], []
    for i in range(k):
        lo, hi = i / k, (i + 1) / k
        gc.collect()
        t = time.perf_counter()
        df = con.execute(f"""
            SELECT {', '.join(FEATURES)}, recalled FROM read_parquet('{feature_glob(out_dir, 'train')}')
            WHERE rnd >= {lo} AND rnd < {hi}
        """).df()
        X, y = to_xy(df)
        del df
        model = tuned_hgb(best_params_path, **hgb_params).fit(X, y)
        models.append(model)
        log.append(dict(shard=i + 1, rows=len(y), seconds=time.perf_counter() - t, rounds=model.n_iter_,
                        process_ram_gb=rss_gb()))
        if verbose:
            print(f"shard {i + 1}/{k}: {len(y):,} rows, {log[-1]['seconds']:.0f}s, {model.n_iter_} rounds, "
                  f"process RAM {log[-1]['process_ram_gb']:.1f} GB")
        del X, y
    return ShardEnsemble(models), pd.DataFrame(log)


# ---------------------------------------------------------------------------
# Streaming SGD: every training row, one batch in memory at a time
# ---------------------------------------------------------------------------

class StreamingLogistic:
    """Out-of-core logistic regression: scaler and model both learn batch by batch."""

    def __init__(self, alpha=1e-6):
        self.scaler = StandardScaler()
        self.model = SGDClassifier(loss="log_loss", alpha=alpha, learning_rate="adaptive", eta0=0.01,
                                   random_state=SEED)

    def fit_stream(self, out_dir, batch_rows=1_000_000, verbose=True):
        t = time.perf_counter()
        for df in iter_batches(out_dir, "train", batch_rows, FEATURES + ["recalled"]):   # pass 1: means, sds
            self.scaler.partial_fit(df[FEATURES].to_numpy(dtype=np.float32))
        scale_s = time.perf_counter() - t
        n = 0
        with PeakMemory() as mem:
            for df in iter_batches(out_dir, "train", batch_rows, FEATURES + ["recalled"]):   # pass 2: learn
                X, y = to_xy(df)
                self.model.partial_fit(self.scaler.transform(X), y, classes=np.array([0, 1]))
                n += len(y)
        self.rows_, self.seconds_, self.peak_gb_ = n, time.perf_counter() - t, mem.peak_gb
        self.extra_gb_ = mem.peak_gb - mem.start_gb
        if verbose:
            print(f"streaming SGD: {n:,} rows in {self.seconds_:.0f}s (scaler pass {scale_s:.0f}s), "
                  f"process RAM peak {mem.peak_gb:.1f} GB")
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(X))


# ---------------------------------------------------------------------------
# Score every test row, streaming
# ---------------------------------------------------------------------------

def score_stream(model, out_dir, split="test", batch_rows=1_000_000):
    """Predict every row of a split in batches.  Keeps only labels and predictions."""
    t = time.perf_counter()
    ys, ps, srcs, pr = [], [], [], []
    for df in iter_batches(out_dir, split, batch_rows):
        X, y = to_xy(df)
        ps.append(model.predict_proba(X)[:, 1].astype(np.float32))
        ys.append(y.astype(np.int8))
        srcs.append(df["source"].to_numpy())
        pr.append(df["p_recall"].to_numpy(dtype=np.float32))
    seconds = time.perf_counter() - t
    y, p, s, pr = np.concatenate(ys), np.concatenate(ps), np.concatenate(srcs), np.concatenate(pr)
    out = dict(rows=len(y), seconds=seconds, rows_per_second=len(y) / seconds, **scores(y, p, s))
    duo = s == "duolingo"
    out["duolingo_mae_p_recall"] = float(np.abs(pr[duo] - p[duo]).mean())
    return out, y, p, s
