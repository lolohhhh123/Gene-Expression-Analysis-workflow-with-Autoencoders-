#!/usr/bin/env python3
"""
compare_ranking_with_kTotal.py

Compare DAE-Lin cross-dataset ranking with ADNI WGCNA kTotal.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

def load_kTotal(kTotal_file):
    """Load kTotal table; assumes columns 'Gene' and 'kTotal'."""
    df = pd.read_csv(kTotal_file)
    df['Gene'] = df['Gene'].str.upper()
    df = df.drop_duplicates(subset='Gene')
    return df.set_index('Gene')['kTotal']

def load_ranking(ranking_file):
    """Load DAE-Lin final ranking CSV (gene, mean_Z_score, rank)."""
    df = pd.read_csv(ranking_file)
    df['gene'] = df['gene'].str.upper()
    df = df.drop_duplicates(subset='gene')
    return df.set_index('gene')[['mean_Z_score', 'rank']]

def permutation_test_median_kTotal(ranked_genes, kTotal_series, top_n=100, n_perm=10000):
    """
    ranked_genes: pandas Series with index=gene, values=rank (lower is better)
    kTotal_series: pandas Series with index=gene, values=kTotal
    """
    # 取交集
    common = ranked_genes.index.intersection(kTotal_series.index)
    if len(common) == 0:
        raise ValueError("No common genes between ranking and kTotal.")
    ranked_common = ranked_genes.loc[common].sort_values()
    if len(ranked_common) < top_n:
        top_n = len(ranked_common)
        print(f"Warning: only {top_n} common genes available for top_n={top_n}.")
    top_genes = ranked_common.head(top_n).index
    observed_median = kTotal_series[top_genes].median()
    
    all_genes = kTotal_series.index
    perm_medians = []
    for _ in range(n_perm):
        random_genes = np.random.choice(all_genes, size=top_n, replace=False)
        perm_medians.append(kTotal_series[random_genes].median())
    p_value = (np.sum(np.array(perm_medians) >= observed_median) + 1) / (n_perm + 1)
    return observed_median, perm_medians, p_value

def plot_correlation(df_merged, output_prefix):
    fig, axes = plt.subplots(1, 2, figsize=(12,5))
    # mean_Z_score vs kTotal
    ax = axes[0]
    x = df_merged['mean_Z_score']
    y = df_merged['kTotal']
    ax.scatter(x, y, alpha=0.6, s=20)
    ax.set_xlabel('DAE-Lin mean Z-score')
    ax.set_ylabel('kTotal (log scale)')
    ax.set_yscale('log')
    corr, p = spearmanr(x, y)
    ax.set_title(f'Spearman ρ = {corr:.3f}, p = {p:.2e}')
    # rank vs kTotal
    ax = axes[1]
    rank = df_merged['rank']
    ax.scatter(rank, y, alpha=0.6, s=20)
    ax.set_xlabel('DAE-Lin rank')
    ax.set_ylabel('kTotal (log scale)')
    ax.set_yscale('log')
    corr_r, p_r = spearmanr(rank, y)
    ax.set_title(f'Spearman (rank) ρ = {corr_r:.3f}, p = {p_r:.2e}')
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_correlation.png', dpi=150)
    plt.close()

def plot_permutation(observed, perm_medians, output_file):
    plt.figure(figsize=(6,4))
    plt.hist(perm_medians, bins=30, alpha=0.7, label='Random median kTotal')
    plt.axvline(observed, color='red', linestyle='--', label='Observed (top genes)')
    plt.xlabel('Median kTotal')
    plt.ylabel('Frequency')
    plt.title('Permutation test')
    plt.legend()
    plt.savefig(output_file, dpi=150)
    plt.close()


def main():
    # File paths (modify as needed)
    dae_ranking = "/home/hong/GAN/DAEvsVAE/AE_results_new.csv"   # from DAE-Lin pipeline
    ktotal_file = "/home/hong/GAN/DAEvsVAE/ADNI_Full_Network_Connectivity_All_Genes.csv"         # your ADNI kTotal table (Gene, kTotal)

    # Load data
    kTotal = load_kTotal(ktotal_file)
    dae = load_ranking(dae_ranking)
    # Merge for correlation
    merged = dae.merge(kTotal, left_index=True, right_index=True, how='inner')
    print(f"Genes in both: {len(merged)}")
    plot_correlation(merged, 'DAE_vs_kTotal')
    # Permutation test for top 500
    rank_series = dae['rank']
    observed, perm_medians, p = permutation_test_median_kTotal(rank_series, kTotal, top_n=500)
    print(f"Top 500 median kTotal = {observed:.2f}, p = {p:.4f}")
    plot_permutation(observed, perm_medians, 'permutation_top500.png')
    # Additional top N values
    for n in [50, 200, 500, 2000, 5000, 20000]:
        try:
            obs, _, pv = permutation_test_median_kTotal(rank_series, kTotal, top_n=n)
            print(f"Top {n}: median kTotal = {obs:.2f}, p = {pv:.4f}")
        except ValueError as e:
            print(f"Top {n}: {e}")

if __name__ == "__main__":
    main()