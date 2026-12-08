#!/usr/bin/env python
"""Figures from results/*.csv. Plain matplotlib; text >= 7 pt at the 7.2 in page width."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titleweight": "regular", "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})
EN, RF = "#0072B2", "#D55E00"   # elastic net, random forest (colour-blind safe)
NICE = {"PD0325901": "PD0325901 (MEK inhibitor)", "Nutlin-3a": "Nutlin-3a (MDM2 inhibitor)"}


def fig_heldout():
    p = pd.read_csv(RES / "heldout_predictions.csv"); m = pd.read_csv(RES / "heldout_metrics.csv")
    fig, axs = plt.subplots(2, 2, figsize=(6.2, 5.6))
    for i, drug in enumerate(NICE):
        d = p[p.drug == drug]
        for j, (col, name, c) in enumerate((("pred_elastic_net", "elastic_net", EN), ("pred_random_forest", "random_forest", RF))):
            ax = axs[i, j]
            ax.scatter(d.observed, d[col], s=14, color=c, alpha=0.75, linewidths=0)
            lo, hi = min(d.observed.min(), d[col].min()), max(d.observed.max(), d[col].max())
            ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, ls=":")
            r = m[(m.drug == drug) & (m.model == name)].iloc[0]
            ax.set_title(f"{NICE[drug]}\n{name.replace('_', ' ')}: r = {r.pearson:.2f}, R² = {r.r2:.2f}, n = {int(r.n)}")
            ax.set_xlabel("observed ln(IC50), held-out lines"); ax.set_ylabel("predicted ln(IC50)")
            ax.margins(0.05)
    fig.tight_layout(); fig.savefig(FIG / "heldout_scatter.png"); return fig


def fig_lolo():
    d = pd.read_csv(RES / "leave_lineage_out.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True)
    for ax, drug in zip(axs, NICE):
        x = d[(d.drug == drug) & (d.model == "random_forest")].set_index("lineage")
        e = d[(d.drug == drug) & (d.model == "elastic_net")].set_index("lineage").reindex(x.index)
        order = x.spearman.sort_values().index
        y = np.arange(len(order))
        ax.barh(y + 0.2, e.loc[order, "spearman"], height=0.38, color=EN, label="elastic net")
        ax.barh(y - 0.2, x.loc[order, "spearman"], height=0.38, color=RF, label="random forest")
        ax.set_yticks(y); ax.set_yticklabels([f"{l} (n={int(x.loc[l, 'n'])})" for l in order])
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set_title(NICE[drug]); ax.set_xlabel("Spearman r on the unseen lineage")
        if drug == "PD0325901": ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "leave_lineage_out.png"); return fig


def fig_genes():
    st = pd.read_csv(RES / "elastic_net_stability.csv"); co = pd.read_csv(RES / "elastic_net_coefficients.csv")
    im = pd.read_csv(RES / "rf_importance.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for i, drug in enumerate(NICE):
        s = st[st.drug == drug].head(12).iloc[::-1]; c = co[co.drug == drug].set_index("gene")["coef_per_sd"]
        ax = axs[i, 0]
        cols = [EN if c.get(g, 0) > 0 else "#CC79A7" for g in s.gene]
        ax.barh(s.gene, s.selection_freq, color=cols)
        ax.set_xlim(0, 1.05); ax.set_title(f"{NICE[drug]}\nGenes the elastic net keeps most often")
        ax.set_xlabel("fraction of 30 bootstrap fits with non-zero coefficient")
        r = im[im.drug == drug].head(12).iloc[::-1]
        ax = axs[i, 1]
        ax.barh(r.gene, r.perm_importance, xerr=r.perm_sd, color=RF, error_kw={"lw": 0.8})
        ax.set_title(f"{NICE[drug]}\nGenes the random forest needs most"); ax.set_xlabel("drop in held-out R² when the gene is shuffled")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=EN, label="higher expression, higher IC50 (resistance)"),
                        Patch(color="#CC79A7", label="higher expression, lower IC50 (sensitivity)")],
               loc="lower left", ncol=2, frameon=False, bbox_to_anchor=(0.02, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIG / "top_genes.png"); return fig


def fig_pathways():
    e = pd.read_csv(RES / "pathway_enrichment.csv")
    fig, axs = plt.subplots(2, 2, figsize=(9.4, 6.0))
    for i, drug in enumerate(NICE):
        for j, lst in enumerate(("elastic_net_top30_stable", "random_forest_top30_perm")):
            ax = axs[i, j]; d = e[(e.drug == drug) & (e.gene_list == lst)].head(6).iloc[::-1]
            lab = [p.replace("REACTOME_", "R: ").replace("HALLMARK_", "H: ").replace("_", " ").lower()[:52] for p in d.pathway]
            ax.barh(lab, -np.log10(d.p), color=EN if j == 0 else RF)
            for k, f in enumerate(d.fdr):
                if f < 0.05: ax.text(-np.log10(d.p.iloc[k]) + 0.1, k, "FDR<0.05", va="center", fontsize=7)
            ax.axvline(-np.log10(0.05), color="0.5", lw=0.8, ls=":")
            ax.set_title(f"{NICE[drug]}\n{'elastic net' if j == 0 else 'random forest'} top 30 genes", fontsize=8)
            ax.set_xlabel("−log10 p (Fisher); dotted: p = 0.05")
    fig.tight_layout(); fig.savefig(FIG / "pathway_enrichment.png"); return fig


if __name__ == "__main__":
    for f in (fig_heldout, fig_lolo, fig_genes, fig_pathways):
        plt.close(f())
    print("figures written")
