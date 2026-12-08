"""Which genes and pathways drive the prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance


def enet_coefs(model, genes) -> pd.Series:
    """Coefficients on standardised expression (effect per SD of expression), non-zero only."""
    coef = model[-1].coef_
    s = pd.Series(coef, index=genes)
    return s[s != 0].sort_values(key=np.abs, ascending=False)


def stability(X, y, make_model, n_boot=50, seed=0) -> pd.Series:
    """Fraction of bootstrap refits in which each gene has a non-zero elastic-net coefficient."""
    rng = np.random.default_rng(seed)
    hits = np.zeros(X.shape[1])
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        m = make_model(seed + b).fit(X.iloc[i], y.iloc[i])
        hits += (m[-1].coef_ != 0)
    return pd.Series(hits / n_boot, index=X.columns).sort_values(ascending=False)


def rf_permutation(model, X_test, y_test, n_repeats=20, seed=0) -> pd.DataFrame:
    r = permutation_importance(model, X_test, y_test, n_repeats=n_repeats, random_state=seed, scoring="r2", n_jobs=-1)
    return pd.DataFrame({"mean": r.importances_mean, "sd": r.importances_std}, index=X_test.columns).sort_values("mean", ascending=False)


def read_gmt(path):
    sets = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        sets[f[0]] = set(f[2:])
    return sets


def enrich(top_genes, sets, background, min_size=3):
    """One-sided Fisher exact test of each pathway among ``top_genes`` against ``background`` (the 697-gene
    panel), Benjamini-Hochberg adjusted."""
    top, bg = set(top_genes) & set(background), set(background)
    rows = []
    for name, g in sets.items():
        g = g & bg
        if len(g) < min_size:
            continue
        a = len(top & g); b = len(top) - a; c = len(g) - a; d = len(bg) - len(top) - c
        rows.append((name, a, len(g), stats.fisher_exact([[a, b], [c, d]], alternative="greater")[1]))
    df = pd.DataFrame(rows, columns=["pathway", "overlap", "set_size", "p"])
    if len(df):
        df["fdr"] = stats.false_discovery_control(df["p"].to_numpy(), method="bh")
    return df.sort_values("p")
