#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLSA_results
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import argparse
import warnings
warnings.filterwarnings('ignore')

try:
    import gseapy as gp
    GSEA_AVAILABLE = True
except ImportError:
    GSEA_AVAILABLE = False
    print("gseapy not installed. GSEA will be skipped.")
    print("Install with: pip install gseapy")

# ============================================================================
# 1. Core gene set (for highlight only)
# ============================================================================

HIGHLIGHT_GENES = [
    'PSEN1', 'APH1B', 'CD33', 'APP', 'APOE',
    'BACE1', 'MAPT', 'TREM2', 'BIN1', 'CLU',
    'PICALM', 'CR1', 'ABCA7', 'SORL1', 'NCSTN'
]

# ============================================================================
# 2. Graph plotting
# ============================================================================

def plot_scatter_clean(cls_df, output_dir, highlight_genes=HIGHLIGHT_GENES):
    """scatter plot with highlighted genes"""
    fig, ax = plt.subplots(figsize=(14, 10))
    rho, p_rho = spearmanr(cls_df['CLS'], cls_df['log2FC'])

    # Background
    ax.scatter(cls_df['CLS'], cls_df['log2FC'], alpha=0.2, s=5, color='lightsteelblue', edgecolors='none')

    # Extract top genes
    top10_abs = cls_df.iloc[cls_df['CLS'].abs().argsort()[-10:]]
    present_highlights = [g for g in highlight_genes if g in cls_df['gene'].values]
    highlight_df = cls_df[cls_df['gene'].isin(present_highlights)]
    all_annotate = pd.concat([top10_abs, highlight_df]).drop_duplicates(subset=['gene'])

    # Annotation
    for _, row in all_annotate.iterrows():
        color = '#d62728' if row['CLS'] > 0 else '#1f77b4'
        ax.annotate(
            row['gene'],
            (row['CLS'], row['log2FC']),
            fontsize=11,
            fontweight='bold',
            color=color,
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor='gray', alpha=0.8)
        )

    ax.axhline(0, color='gray', linestyle='--', alpha=0.4, linewidth=1)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.4, linewidth=1)
    ax.set_xlabel('Conditional Latent Shift (CLS)', fontsize=16)
    ax.set_ylabel('Observed log2 Fold Change', fontsize=16)
    ax.tick_params(labelsize=12)

    stats_text = f'Spearman ρ = {rho:.3f} (p = {p_rho:.2e})\nN = {len(cls_df)} genes'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=14, verticalalignment='top',
            bbox=dict(boxstyle="round", facecolor='white', alpha=0.8))

    ax.set_title('DAE-Lin: Conditional Latent Shift Analysis', fontsize=18, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_CLS_vs_log2FC_clean.png'), dpi=300)
    plt.close()
    return rho, p_rho


def plot_top_barchart_clean(cls_df, output_dir, top_n=15):
    """Barchart that only shows Top 15 (two poles)"""
    top_pos = cls_df.nlargest(top_n, 'CLS')[['gene', 'CLS']]
    top_neg = cls_df.nsmallest(top_n, 'CLS')[['gene', 'CLS']]
    combined = pd.concat([top_pos, top_neg]).sort_values('CLS', ascending=False)
    colors = ['#d62728' if x > 0 else '#1f77b4' for x in combined['CLS']]

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(combined['gene'], combined['CLS'], color=colors, height=0.7)
    for bar, val in zip(bars, combined['CLS']):
        if abs(val) > 5:
            ax.text(val + (1 if val > 0 else -1), bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}', va='center', ha='left' if val > 0 else 'right', fontsize=9)
    ax.axvline(0, color='black', linewidth=1.5)
    ax.set_xlabel('Conditional Latent Shift (CLS)', fontsize=14)
    ax.set_title(f'Top {top_n} Positive and Negative CLS Genes', fontsize=14)
    ax.tick_params(labelsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_top_CLS_barchart_clean.png'), dpi=300)
    plt.close()


def run_gsea_on_cls(cls_df, output_dir):
    """
    GSEA based on cls ranking
    """
    if not GSEA_AVAILABLE:
        print("Skipping GSEA (gseapy not installed).")
        return None

    rnk_df = cls_df[['gene', 'CLS']].copy()
    rnk_df.columns = ['Gene', 'score']
    
    gsea_outdir = os.path.join(output_dir, 'gsea_results')
    os.makedirs(gsea_outdir, exist_ok=True)

    try:
        pre_res = gp.prerank(
            rnk=rnk_df, 
            gene_sets=['KEGG_2021_Human', 'GO_Biological_Process_2021'],
            processes=4,
            permutation_num=1000,
            outdir=gsea_outdir,
            seed=42,
            format='pdf'
        )

        for gs in ['KEGG_2021_Human', 'GO_Biological_Process_2021']:
            if gs in pre_res.results:
                df = pre_res.results[gs]
                df.to_csv(os.path.join(output_dir, f'GSEA_{gs}.csv'), index=False)

                ad_pathways = df[df['Term'].str.contains('Alzheimer|AD|neurodegenerative', case=False)]
                if not ad_pathways.empty:
                    print("\n=== AD-related pathways enriched by CLS ===")
                    print(ad_pathways[['Term', 'NES', 'pval', 'FDR q-val']].to_string(index=False))

        if 'KEGG_2021_Human' in pre_res.results:
            kegg_df = pre_res.results['KEGG_2021_Human']
            if len(kegg_df) > 0:
                top10 = kegg_df.head(10)
                fig, ax = plt.subplots(figsize=(10, 8))
                ax.barh(top10['Term'], top10['NES'], color='steelblue')
                ax.axvline(0, color='black', linewidth=1)
                ax.set_xlabel('Normalized Enrichment Score (NES)', fontsize=14)
                ax.set_title('Top KEGG Pathways Enriched by CLS', fontsize=14)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'GSEA_top_KEGG_pathways.png'), dpi=300)
                plt.close()

        return pre_res

    except Exception as e:
        print(f"GSEA error: {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cls_file', required=True, help='Path to CLS_results.csv')
    parser.add_argument('--summary_file', required=True, help='Path to summary.csv')
    parser.add_argument('--output_dir', default='./paper_figures', help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cls_df = pd.read_csv(args.cls_file)
    summary = pd.read_csv(args.summary_file).iloc[0]

    print(f"Loaded {len(cls_df)} genes. Spearman ρ = {summary['spearman_rho']:.4f}")

    plot_scatter_clean(cls_df, args.output_dir)
    plot_top_barchart_clean(cls_df, args.output_dir, top_n=15)
    run_gsea_on_cls(cls_df, args.output_dir)

    print(f"\nAll outputs saved to {args.output_dir}")
    print("  - Figure_CLS_vs_log2FC_clean.png")
    print("  - Figure_top_CLS_barchart_clean.png")
    print("  - GSEA_*.csv (if gseapy ran successfully)")


if __name__ == '__main__':
    main()