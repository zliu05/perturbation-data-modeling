import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from pdm import data, interpret, models

PUB = data.PUB


def planted(n=300, p=60, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"G{i}" for i in range(p)])
    y = pd.Series(2 * X["G3"] - 1.5 * X["G7"] + rng.normal(scale=0.5, size=n), index=X.index)
    return X, y


def test_elastic_net_recovers_planted_genes_on_held_out_data():
    X, y = planted()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    m = models.elastic_net().fit(Xtr, ytr)
    assert models.metrics(yte, m.predict(Xte))["pearson"] > 0.9
    top = interpret.enet_coefs(m, X.columns).index[:2]
    assert set(top) == {"G3", "G7"}
    assert interpret.enet_coefs(m, X.columns)["G3"] > 0 > interpret.enet_coefs(m, X.columns)["G7"]


def test_random_forest_permutation_importance_finds_planted_genes():
    X, y = planted()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1)
    rf = models.random_forest().fit(Xtr, ytr)
    imp = interpret.rf_permutation(rf, Xte, yte, n_repeats=5)
    assert set(imp.index[:2]) == {"G3", "G7"}


def test_null_labels_give_no_predictive_signal():
    X, _ = planted()
    y = pd.Series(np.random.default_rng(5).normal(size=len(X)), index=X.index)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    assert models.metrics(yte, models.elastic_net().fit(Xtr, ytr).predict(Xte))["r2"] < 0.05


def test_lineage_mean_baseline_and_unseen_lineage_falls_back_to_mean():
    lm = models.LineageMean().fit(["a", "a", "b"], [1.0, 3.0, 10.0])
    assert list(lm.predict(["a", "b", "zzz"])) == [2.0, 10.0, pytest.approx(14 / 3)]


def test_enrichment_matches_hand_computed_fisher():
    sets = {"S": {"A", "B", "C", "D"}, "T": {"E", "F", "G"}}
    bg = list("ABCDEFGHIJ")
    e = interpret.enrich(["A", "B", "C"], sets, bg).set_index("pathway")
    # table [[3,0],[1,6]] -> p = C(4,3)*C(6,0)/C(10,3) = 4/120
    assert e.loc["S", "p"] == pytest.approx(4 / 120)
    assert e.loc["S", "overlap"] == 3 and e.loc["T", "overlap"] == 0


def test_metrics_basic():
    m = models.metrics([1, 2, 3, 4], [1, 2, 3, 4])
    assert m["pearson"] == pytest.approx(1) and m["r2"] == pytest.approx(1) and m["rmse"] == pytest.approx(0)


@pytest.mark.skipif(not (PUB / "gdsc_ic50.csv").exists(), reason="run scripts/fetch_data.py first")
def test_real_data_alignment():
    for drug in data.DRUGS:
        X, y, lin = data.load_drug(drug)
        assert X.index.equals(y.index) and X.index.equals(lin.index)
        assert X.shape[1] == 697 and not X.isna().any().any()
        assert 400 < len(y) < 600
        assert not y.isna().any()
