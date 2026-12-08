#!/usr/bin/env python
"""Fit, evaluate and interpret drug-response models. Writes CSVs to results/ (figures: make_figures.py).

Evaluation designs (all tuning happens inside the training data):
  A. one fixed random 80/20 split of cell lines, plus 10 repeated random splits for stability;
  B. leave-one-lineage-out (train on all other tissue lineages, test on the unseen one).
Each stage of each drug is saved under results/parts/ and skipped when present, so an interrupted run resumes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sklearn.model_selection import train_test_split  # noqa: E402

from pdm import data, interpret, models  # noqa: E402

RES = ROOT / "results"
PARTS = RES / "parts"
PARTS.mkdir(parents=True, exist_ok=True)
SEED, N_REPEATS, N_BOOT = 0, 10, 30


def stage(drug, name, fn):
    f = PARTS / f"{drug}__{name}.csv"
    if f.exists():
        return pd.read_csv(f)
    df = fn()
    df.to_csv(f, index=False)
    print("saved", f.name, flush=True)
    return df


def r2_of(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def split_stage(drug, X, y, lin, gene_sets):
    Xtr, Xte, ytr, yte, ltr, lte = train_test_split(X, y, lin, test_size=0.2, random_state=SEED)
    en = models.elastic_net(SEED).fit(Xtr, ytr)
    rf = models.random_forest(SEED).fit(Xtr, ytr)
    lm = models.LineageMean().fit(ltr, ytr)
    P = {"elastic_net": en.predict(Xte), "random_forest": rf.predict(Xte), "lineage_mean": lm.predict(lte),
         "train_mean": np.full(len(Xte), ytr.mean())}
    rows, boots = [], []
    for name, p in P.items():
        m = models.metrics(yte, p) if np.std(p) > 0 else {"pearson": np.nan, "spearman": np.nan, "r2": r2_of(yte, p),
                                                          "rmse": float(np.sqrt(np.mean((yte - p) ** 2))), "n": len(yte)}
        rows.append({"drug": drug, "model": name, **m, "n_train": len(ytr)})
        if name in ("elastic_net", "random_forest"):
            ci = models.bootstrap_ci(yte, p)
            boots.append({"drug": drug, "model": name, "pearson_lo": ci["pearson_ci"][0], "pearson_hi": ci["pearson_ci"][1],
                          "r2_lo": ci["r2_ci"][0], "r2_hi": ci["r2_ci"][1]})
    pd.DataFrame(rows).to_csv(PARTS / f"{drug}__heldout_metrics.csv", index=False)
    pd.DataFrame(boots).to_csv(PARTS / f"{drug}__heldout_bootstrap_ci.csv", index=False)
    pd.DataFrame({"drug": drug, "cell_line": yte.index, "lineage": lte.values, "observed": yte.values,
                  "pred_elastic_net": P["elastic_net"], "pred_random_forest": P["random_forest"]}).to_csv(PARTS / f"{drug}__heldout_predictions.csv", index=False)
    coefs = interpret.enet_coefs(en, X.columns)
    pd.DataFrame({"drug": drug, "gene": coefs.index, "coef_per_sd": coefs.values}).to_csv(PARTS / f"{drug}__elastic_net_coefficients.csv", index=False)
    pi = interpret.rf_permutation(rf, Xte, yte)
    pd.DataFrame({"drug": drug, "gene": pi.index, "perm_importance": pi["mean"].values, "perm_sd": pi["sd"].values,
                  "impurity_importance": pd.Series(rf.feature_importances_, index=X.columns).reindex(pi.index).values}).to_csv(PARTS / f"{drug}__rf_importance.csv", index=False)
    return Xtr, ytr, pi


def main():
    gene_sets = interpret.read_gmt(data.PUB / "msigdb_hallmark_reactome.gmt")
    for drug in data.DRUGS:
        X, y, lin = data.load_drug(drug)
        print(drug, X.shape, flush=True)
        # A. fixed split (+ interpretation inputs)
        if not (PARTS / f"{drug}__rf_importance.csv").exists():
            split_stage(drug, X, y, lin, gene_sets)
            print("split done", drug, flush=True)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)

        def stab():
            st = interpret.stability(Xtr, ytr, models.elastic_net, n_boot=N_BOOT, seed=SEED)
            return pd.DataFrame({"drug": drug, "gene": st.index, "selection_freq": st.values})
        st = stage(drug, "elastic_net_stability", stab)

        def enr():
            pi = pd.read_csv(PARTS / f"{drug}__rf_importance.csv")
            out = []
            for label, genes in (("elastic_net_top30_stable", st.sort_values("selection_freq", ascending=False).gene[:30]),
                                 ("random_forest_top30_perm", pi.gene[:30])):
                e = interpret.enrich(genes, gene_sets, X.columns)
                e.insert(0, "gene_list", label); e.insert(0, "drug", drug)
                out.append(e)
            return pd.concat(out)
        stage(drug, "pathway_enrichment", enr)

        def repeats():
            rows = []
            for r in range(N_REPEATS):
                a = train_test_split(X, y, lin, test_size=0.2, random_state=100 + r)
                e2 = models.elastic_net(100 + r).fit(a[0], a[2]); f2 = models.random_forest(100 + r).fit(a[0], a[2])
                l2 = models.LineageMean().fit(a[4], a[2])
                for name, p in (("elastic_net", e2.predict(a[1])), ("random_forest", f2.predict(a[1])), ("lineage_mean", l2.predict(a[5]))):
                    rows.append({"drug": drug, "model": name, "split": r, **models.metrics(a[3], p)})
            return pd.DataFrame(rows)
        stage(drug, "repeated_splits", repeats)

        def lolo():
            rows, preds = [], []
            counts = lin.value_counts()
            for lineage in counts[counts >= 20].index:
                te = (lin == lineage).values
                for name, mdl in (("elastic_net", models.elastic_net(SEED)), ("random_forest", models.random_forest(SEED))):
                    p = mdl.fit(X[~te], y[~te]).predict(X[te])
                    rows.append({"drug": drug, "model": name, "lineage": lineage, **models.metrics(y[te], p),
                                 "train_mean_r2": r2_of(y[te], np.full(te.sum(), y[~te].mean()))})
                    preds.append(pd.DataFrame({"drug": drug, "model": name, "lineage": lineage, "observed": y[te].values, "pred": p}))
            pd.concat(preds).to_csv(PARTS / f"{drug}__leave_lineage_out_predictions.csv", index=False)
            return pd.DataFrame(rows)
        stage(drug, "leave_lineage_out", lolo)
    # assemble
    names = ["heldout_metrics", "heldout_bootstrap_ci", "heldout_predictions", "elastic_net_coefficients", "rf_importance",
             "elastic_net_stability", "pathway_enrichment", "repeated_splits", "leave_lineage_out", "leave_lineage_out_predictions"]
    for n in names:
        pd.concat([pd.read_csv(PARTS / f"{d}__{n}.csv") for d in data.DRUGS]).to_csv(RES / f"{n}.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
