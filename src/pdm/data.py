"""Load and align the pinned public GDSC / CCLE files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PUB = ROOT / "data" / "public"
DRUGS = {"PD0325901": "GDSC:1060", "Nutlin-3a": "GDSC:1047"}  # MEK inhibitor, MDM2 inhibitor


def load_drug(drug: str, pub: Path = PUB):
    """Return X (cell lines x genes, log2 TPM+1), y (ln IC50), lineage (CCLE `type`), all aligned."""
    ic = pd.read_csv(pub / "gdsc_ic50.csv", index_col=0)
    ex = pd.read_csv(pub / "ccle_expression.csv", index_col=0)
    an = pd.read_csv(pub / "ccle_annotations.txt", sep="\t").drop_duplicates("depMapID").set_index("depMapID")
    y = ic.loc[DRUGS[drug]].dropna()
    idx = y.index.intersection(ex.index)
    X, y = ex.loc[idx], y.loc[idx].astype(float)
    lineage = an["type"].reindex(idx).fillna("unknown")
    keep = X.notna().all(axis=1)
    return X[keep], y[keep], lineage[keep]
