"""Models, baselines and evaluation. Every tuning step happens inside the training data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def elastic_net(seed=0):
    return make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.5, 0.95], alphas=25, cv=5, tol=1e-3,
                                                        max_iter=5000, n_jobs=-1, random_state=seed))


def random_forest(seed=0):
    return RandomForestRegressor(n_estimators=300, max_features=0.33, min_samples_leaf=3, n_jobs=-1, random_state=seed)


class LineageMean:
    """Baseline that knows only the tissue lineage: predicts the training mean of the line's lineage."""

    def fit(self, lineage_train, y):
        self.g_ = pd.Series(np.asarray(y), index=np.asarray(lineage_train)).groupby(level=0).mean()
        self.mu_ = float(np.mean(y))
        return self

    def predict(self, lineage_test):
        return np.array([self.g_.get(l, self.mu_) for l in lineage_test])


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {"pearson": float(stats.pearsonr(y, p)[0]), "spearman": float(stats.spearmanr(y, p)[0]),
            "r2": float(r2_score(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))), "n": int(len(y))}


def bootstrap_ci(y, p, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pe, r2 = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        pe.append(stats.pearsonr(y[i], p[i])[0]); r2.append(r2_score(y[i], p[i]))
    return {"pearson_ci": np.percentile(pe, [2.5, 97.5]).tolist(), "r2_ci": np.percentile(r2, [2.5, 97.5]).tolist()}
