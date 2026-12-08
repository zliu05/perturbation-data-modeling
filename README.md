# perturbation-data-modeling

Predict cancer cell-line sensitivity to two drugs from baseline gene expression, test the models on cell lines they never saw, and ask which genes and pathways drive the predictions.

| | |
|---|---|
| Drug response | GDSC ln(IC50), via the public DeepCDR copy |
| Features | CCLE / DepMap expression, log2(TPM+1), **697-gene cancer panel** (not genome-wide) |
| Drugs | PD0325901 (MEK inhibitor), Nutlin-3a (MDM2 inhibitor) |
| Models | elastic net (inner 5-fold CV), random forest (300 trees), plus lineage-mean and train-mean baselines |
| Samples | 471 (PD0325901) and 476 (Nutlin-3a) cell lines |

## Results

All numbers are in `results/*.csv`; figures are in `results/figures/`.

**Fixed 80/20 split of cell lines** (n = 95 and 96 held-out lines; 95% bootstrap CIs in `heldout_bootstrap_ci.csv`)

| Drug | Model | Pearson r | R² |
|---|---|---|---|
| PD0325901 | elastic net | 0.57 | 0.31 |
| PD0325901 | random forest | 0.58 | 0.33 |
| PD0325901 | lineage-mean baseline | 0.53 | 0.26 |
| Nutlin-3a | elastic net | 0.69 | 0.47 |
| Nutlin-3a | random forest | 0.65 | 0.40 |
| Nutlin-3a | lineage-mean baseline | 0.48 | 0.22 |

Ten repeated random splits give the same picture (mean R²: PD0325901 EN 0.32, RF 0.31, lineage mean 0.27; Nutlin-3a EN 0.41, RF 0.36, lineage mean 0.10).

**Leave-one-lineage-out** (train on all other tissues, test on one unseen tissue; 7 lineages with at least 20 lines) is much harder. Median R² is below zero for PD0325901 (EN −0.07, RF −0.17) and modestly positive for Nutlin-3a (EN 0.20, RF 0.12). R² is above 0 in only 2/7 lineages for the PD0325901 elastic net and 0/7 for its random forest, versus 6/7 for both Nutlin-3a models. Rank correlation stays positive in most lineages (`leave_lineage_out.png`).

**What drives the predictions**

- *Nutlin-3a* recovers the biology: MDM2, CDKN1A, BAX, DDB2, XPC and CDKN2A are top genes (higher MDM2/CDKN1A/BAX expression goes with sensitivity, consistent with an intact p53 response). The Hallmark p53 pathway is the top enrichment in both gene lists and is the only Hallmark/Reactome set that survives multiple-testing correction (random-forest list, FDR 2e-5; sumoylation of transcription factors also passes, FDR 0.005).
- *PD0325901*: ETV4 and ETV5, known MAPK-pathway output genes, dominate the random forest (ETV4 shuffle costs ~0.07 R², the largest of any gene), and ETV4 is selected in every elastic-net bootstrap. No pathway passes FDR 0.05 here; the nominal hits (TGF-beta, KRAS signalling up, AKT) are suggestive only.
- Several stable elastic-net genes (MAFB, SIX2, TERT) appear for both drugs, which suggests they partly track lineage rather than drug-specific biology.

## Limitations (please read)

- **No Perturb-seq, and no independent second dataset.** The sandbox this was built in could only reach GitHub and package indexes, so the official GDSC, DepMap and Perturb-seq downloads were not reachable. "Held-out" here means unseen cell lines from the same GDSC/CCLE release (random split, and unseen tissue lineages), not a second cohort. Expect lower performance on truly external data.
- The expression matrix is the 697-gene panel from DeepCDR, so genes outside it cannot appear as drivers, and enrichment uses that panel as the background. Enrichment of a top-30 list in a 697-gene panel has low power.
- Two drugs, one random split with 20% held out: confidence intervals are wide (e.g. PD0325901 EN R² 0.13–0.47). The elastic net and random forest are not distinguishable on PD0325901.
- Feature importance is associative, not causal; correlated genes share importance.
- Part of the signal is tissue of origin: lineage means alone reach R² 0.26 (PD0325901). The models add a modest amount beyond that on the random split, and little on unseen lineages for PD0325901.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/fetch_data.py      # downloads pinned, hash-checked public files into data/public/
python scripts/run_analysis.py    # ~20 min on 2 CPUs; resumable (stages cached in results/parts/)
python scripts/make_figures.py
pytest
```

Data sources (pinned): DeepCDR repository files (GDSC IC50, CCLE expression and annotations, GDSC drug list), commit `4dc5a90`; MSigDB v7.1 Hallmark and Reactome gene sets via the `numpde/genesets` mirror, commit `f3654ee`. Please consult the original GDSC, DepMap and MSigDB terms for reuse.

## Layout

```
src/pdm/        data loading, models, interpretation (permutation importance, stability, enrichment)
scripts/        fetch_data.py, run_analysis.py, make_figures.py
tests/          synthetic-data tests (planted genes are recovered; null labels give no signal)
results/        CSV outputs and figures
```
