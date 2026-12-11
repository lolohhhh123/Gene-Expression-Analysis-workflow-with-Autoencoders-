# Gene Expression Analysis with DAE-Lin and Autoencoders

A workflow for cross-dataset gene expression analysis with **DAE-Lin**, a discriminative
autoencoder whose decoder is fully linear. The linear decoder makes the model
interpretable in a way that conventional autoencoders are not: every gene-to-factor
contribution can be read directly from a loading matrix, and the shift between two
phenotype groups can be projected back to gene space as a **signed** per-gene contrast.

This repository accompanies the revised manuscript. It supersedes the scripts used for
the original submission; those are kept unchanged in `legacy/` with a mapping in
`legacy/DEPRECATED.md`.

## What the method produces

Two quantities are used downstream, and they answer different questions.

* **Importance** — `Σ_j |W_gj| · RF_j`, a direction-free score used only to rank genes.
* **CLS (Conditional Latent Shift)** — `W_g · (mean Z_cases − mean Z_controls)`, a signed
  per-gene quantity used for every directional claim.

Because each dataset is modelled on its own scale, aggregation never compares expression
values across datasets. This is what allows series from different species, tissues and
phenotype definitions to be analysed together without cross-species normalisation.

## Installation

```bash
git clone https://github.com/lolohhhh123/Gene-Expression-Analysis-workflow-with-Autoencoders-.git
cd Gene-Expression-Analysis-workflow-with-Autoencoders-
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

`torch` is needed for training, `gseapy` only for the gene-set enrichment stage, and
`scikit-learn` for the baselines and the random-forest weighting. See
`requirements.txt` for how these are separated.

## Data

**No data are redistributed with this repository.** Expression matrices, the KEGG pathway
export, the GWAS catalogue extract and the ADNI network file must be downloaded from
their original sources under their own terms; `data/README.md` gives the exact URLs and
the expected file layout.

Place the downloaded matrices as follows, then pass the directories on the command line:

```
normalized_symbols/     one CSV/XLSX per human AD dataset
mice_aging/             one CSV per mouse ageing dataset
data/hsa05010.csv       KEGG pathway export (optional, see data/README.md)
```

Each matrix needs a gene identifier column and a two-group label, taken from the sample
names (`control`/`AD`, `young`/`old`) or from a `label` column.

## Quick start

Every analysis stage is reached through a single entry point, and every path is supplied
by the user; nothing is hard-coded.

```bash
python daelin_revision.py list          # every stage and the script behind it
python daelin_revision.py retrain --help
```

A minimal run:

```bash
# per-dataset models
python daelin_revision.py retrain --input normalized_symbols --out processed_clean --device cuda

# the signed contrast and its permutation null
python daelin_revision.py cls         --processed processed_clean --out results/01_cls
python daelin_revision.py permutation --input normalized_symbols --out results/03_perm --device cuda

# ablation, aggregation and the composition-adjusted gene set
python daelin_revision.py ablation    --input normalized_symbols --out results/02_ablation --device cuda
python daelin_revision.py rra         --input results/02_ablation/per_dataset --out results/09_rra
python daelin_revision.py composition --processed processed_clean --out results/15_composition --fdr by

# external validation
python daelin_revision.py external --ranking results/09_rra/rra_ranking.csv --out results/17_external \
       --gwas path/to/gwas.tsv --adni path/to/adni_connectivity.csv
python daelin_revision.py gsea     --ranking results/09_rra/rra_ranking.csv --out results/21_gsea
```

The full sequence, with the settings used for the manuscript, is in `run_all.sh`; paths
are read from environment variables so that the script works from any checkout:

```bash
MATRICES=normalized_symbols MICE=mice_aging_norm bash run_all.sh all
```

## Scope of the analyses

The manuscript reports two aggregation scopes, and the code supports both.

* **AD-specific** — the 20 human AD datasets. Used for the stability analysis, the GWAS
  and ADNI validation, and the KEGG overlap.
* **Cross-tissue** — the collection that additionally includes the mouse ageing series.
  Used for the PPI candidate selection and the qPCR panel.

The two scopes differ only in which datasets enter the aggregation, not in the model or in
the definition of gene importance.

## Which script produces which result

| Manuscript item | Stage | Main output |
| --- | --- | --- |
| Figure 2, factorial ablation | `ablation`, `ablation_report` | `ablation_summary_recomputed.csv` |
| Figure 3, α–β sensitivity | `ablation` | `sensitivity_grid.csv` |
| Figure 4, method comparison | `baselines`, `compare_methods` | `ranking_comparison.csv` |
| Figure 5, RRA versus DAE-Lin | `rra` | `rra_ranking.csv` |
| Figure 6, CLS versus observed change | `cls`, `permutation` | `per_dataset_rho.csv` |
| Figure 8, GSEA of the CLS ranking | `gsea` | `gsea_full.csv`, `gsea_fdr005.csv` |
| Table 4, ADNI and KEGG | `external`, `ppi_kegg` | `kegg_ad_pathway.csv` |
| Table 5–6, PPI candidates and qPCR panel | `ppi_kegg` | `ppi_ad_connected_candidates.csv` |
| Co-directional gene set | `stouffer`, `composition` | `composition_adjusted.csv` |
| Leave-one-out stability | `lodo_null` | `lodo_null.csv` |

## Reproducibility

* Every model is trained with a fixed seed and a fixed budget of 3,000 gradient steps, so
  a rerun reproduces the reported numbers rather than depending on early stopping.
* The label-permutation null retrains the whole model for each permutation, because
  shuffling labels against a fixed model cannot show whether label conditioning itself
  produces the observed agreement.
* Permutation p values are reported as `(1 + #{null ≥ observed}) / (1 + n_perm)` and are
  therefore never zero.
* The gene-aggregation rule is fixed in advance: a gene enters an aggregation only if it
  is measured in at least half of the datasets in that scope, and the same rule is applied
  to every method that is compared.

## Repository layout

```
daelin_revision.py     single entry point for every stage
scripts/               one script per analysis stage
configs/               dataset and platform lists
data/                  download instructions (no data)
exploratory/           scripts for analyses that are not part of the manuscript
legacy/                scripts from the original submission, kept for provenance
run_all.sh             full pipeline with configurable paths
```

## Legacy code

The scripts used for the original submission are in `legacy/`. They are kept unchanged so
that the provenance of the revision can be inspected, but they are not maintained. Two of
them implement behaviour that the revision replaces on methodological grounds: the
ablation scripts train the `no classification loss`, `no L1` and `nonlinear decoder`
variants without FiLM, which confounds FiLM with every other component; and the
leave-one-out script treats a high Jaccard as evidence of stability without a null
distribution. `legacy/DEPRECATED.md` documents both cases and maps every legacy file to
its replacement.
