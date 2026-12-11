# Legacy scripts and what replaced them

The files in `legacy/` are the scripts used for the original submission. They are kept
unchanged so that the provenance of the revision can be inspected, but they are **not
maintained** and should not be used to reproduce the revised results.

Several of them implement behaviour that the revision replaces on methodological grounds.
The two most important cases are:

* the ablation scripts train the "no classification loss", "no L1" and "nonlinear decoder"
  variants **without FiLM**, so their comparison against the full model confounds FiLM with
  every other component. The revised design keeps FiLM in every variant except `noFiLM`.
* the leave-one-out script treats a high Jaccard as evidence of cross-dataset stability
  without a null distribution. The revised analysis calibrates this quantity against a
  permutation null and reports it against that null.

## Mapping

### Model and shared utilities

| Legacy file | Replaced by |
| --- | --- |
| `DAE-Lin.py`, `DAE.py`, `DAE_v0.1.py` … `DAE_v0.6.py`, `DAE_single.py` | `scripts/daelin_core.py` |
| `utils.py` | `scripts/daelin_core.py` |

### Ablation

| Legacy file | Replaced by |
| --- | --- |
| `run_ablation.py`, `run_ablation_compare.py`, `run_ablation_final.py`, `run_ablation_final_v0.1.py` | `scripts/02_rerun_2x2_ablation.py` |
| `ablation_FDAE.py`, `ablation_FDAE1.py`, `ablation_FDAEP.py` | `scripts/02_rerun_2x2_ablation.py` |
| `draw_figure_table2.py` | `scripts/16_ablation_report.py` |
| `sensitivity_analysis.py`, `sensitivity_analysis_1.py`, `sensitivity_analysis_DAE.py`, `sensitivity_analysis_DAE_top500.py` | `scripts/04_rerun_multiseed.py`, Figure 3 |
| `draw_figure_table3.py` | `scripts/16_ablation_report.py` |

### Conditional Latent Shift Analysis

| Legacy file | Replaced by |
| --- | --- |
| `CLSA_paper_results.py`, `CLSA_paper_results_v0.1.py` | `scripts/01_cls_concordance.py` |
| `compute_clsa.py` | `scripts/01_cls_concordance.py` |
| `full_CLSA_pipeline.py`, `full_CLSA_pipeline_v0.1.py` | `scripts/01_cls_concordance.py` |
| `unified_CLSA_pipeline.py` | `scripts/01_cls_concordance.py` |

### Ranking, aggregation and stability

| Legacy file | Replaced by |
| --- | --- |
| `compute_ranking.py`, `compute_ranking_1.py`, `compute_ranking_2.py` | `scripts/08_rebuild_ranking.py` |
| `process_and_rank.py`, `RRA_graph.py` | `scripts/09_rra_aggregate.py` |
| `rank_ratio.py`, `rank_run.py`, `ratio.py`, `rho.py`, `spearmanr.py` | `scripts/06_meta_aggregate.py` |
| `stability_analysis_advanced.py` | `scripts/27_lodo_null.py` |
| `Permutation.py` | `scripts/03_rerun_permutation.py` |

### Identifier handling and preprocessing

| Legacy file | Replaced by |
| --- | --- |
| `ID_convert.py`, `run_id_converter.py`, `batch_convert.py`, `batch_convert_all.py` | `scripts/07_map_probes.py`, `scripts/13_normalize_symbols.py` |
| `extract_gene.py`, `extract_gene_ranks.py`, `transpose.py` | `scripts/13_normalize_symbols.py` |
| `Z-check_result.py`, `Z-log_analysis.py`, `importance_analysis.py` | preprocessing in `scripts/daelin_core.py` |

### Baselines and method comparison

| Legacy file | Replaced by |
| --- | --- |
| `evaluate_baselines.py`, `evaluate_baselines_accelerated.py` | `scripts/24_baselines.py` |
| `compare_models.py`, `Ranking_compare_AE-DAE.py`, `run_all_benchmarks.py` | `scripts/25_ranking_comparison.py` |
| `baseline_figure.py`, `draw_figure_1.py` | `scripts/25_ranking_comparison.py` |

### External validation and enrichment

| Legacy file | Replaced by |
| --- | --- |
| `GWAS_enrichment.py`, `ad_known_enrichment.py` | `scripts/17_external_validation.py` |
| `compare_ranking_with_kTotal.py`, `crwkT.py`, `crwkT_AE.py`, `overlap.py` | `scripts/17_external_validation.py` |
| `kegg_overlap.py`, `Fisher_overlap.py`, `Fisher_overlap_1.py`, `fisher_exact.py`, `btjacc.py` | `scripts/23_ppi_kegg.py` |
| `plot_gsea_from_csv.py` | `scripts/21_gsea.py` |

### Driver scripts

| Legacy file | Replaced by |
| --- | --- |
| `run_all_analyses.py`, `run_all_analyse1.py` | `daelin_revision.py`, `run_all.sh` |

## Retained unchanged

The following legacy files are **not** superseded, because they implement the comparison
methods rather than DAE-Lin. They are kept in `legacy/` and are still the code that
produces the baseline rankings.

| File | Purpose |
| --- | --- |
| `SSAE.py`, `SSAE_v0.1.py`, `SSAE_v0.2.py` | sparse supervised autoencoder baseline |
| `run_ldvae.py` | LDVAE (LinearSCVI) baseline |
| `run_vega.py` | VEGA baseline |
| `test_DAEvsAE.py`, `test_DAEvsAE_V0.1.py` | early comparison scripts, retained for provenance |
