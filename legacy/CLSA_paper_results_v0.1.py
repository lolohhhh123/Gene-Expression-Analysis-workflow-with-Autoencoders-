#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLSA_paper_results.py

基于统一的 CLSA 结果，生成论文级别的图表和表格：
1. 散点图（CLS vs log2FC）标注关键 AD 基因
2. Top 30 CLS 基因条形图
3. 置换检验结果图（可选，已生成）
4. GO/KEGG 富集分析（GSEA 基于 CLS 排序）
5. AD 基因集超几何富集
6. 生成 LaTeX 表格代码

Usage:
python CLSA_paper_results.py --cls_file ./unified_results/CLS_results.csv --summary_file ./unified_results/summary.csv --output_dir ./paper_figures
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, hypergeom
import argparse
import warnings
warnings.filterwarnings('ignore')

try:
    import gseapy as gp
except ImportError:
    gp = None
    print("gseapy not installed. GSEA will be skipped.")
    print("Install with: pip install gseapy")

# ============================================================================
# 1. 预定义的 AD 相关基因集
# ============================================================================

AD_GENES_CORE = [
    'APP', 'PSEN1', 'PSEN2', 'APH1A', 'APH1B', 'NCSTN', 'PEN2',
    'MAPT', 'BACE1', 'BACE2', 'APOE', 'CLU', 'PICALM', 'CR1',
    'BIN1', 'CD33', 'MS4A6A', 'ABCA7', 'EPHA1', 'TREM2', 'SORL1',
    'TOMM40', 'ADAM10', 'MEF2C', 'CASS4', 'INPP5D', 'CSF1R', 'TNK1'
]

# 扩展 AD 通路基因（来自 KEGG hsa05010 的补充）
AD_KEGG_EXTENDED = [
    'APP', 'PSEN1', 'PSEN2', 'APH1A', 'APH1B', 'NCSTN', 'PEN2',
    'BACE1', 'BACE2', 'MAPT', 'APOE', 'CLU', 'PICALM', 'CR1',
    'BIN1', 'CD33', 'MS4A6A', 'ABCA7', 'EPHA1', 'TREM2', 'SORL1',
    'TOMM40', 'PVRL2', 'DSP', 'SLC24A4', 'ZNF296', 'ADAM10',
    'MEF2C', 'CASS4', 'INPP5D', 'ADAMTS4', 'PLS3', 'NME8', 'IL34',
    'CSF1R', 'TNK1', 'PTK2B', 'FERMT2', 'CELF1', 'NME8', 'ZCWPW1'
]


# ============================================================================
# 2. 主要函数
# ============================================================================

def load_data(cls_file, summary_file):
    cls_df = pd.read_csv(cls_file)
    summary = pd.read_csv(summary_file).iloc[0]
    return cls_df, summary


def plot_scatter_with_annotation(cls_df, output_dir, ad_genes=AD_GENES_CORE, top_annotate=20):
    """散点图：CLS vs log2FC，标注重要 AD 基因"""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    rho, p_rho = spearmanr(cls_df['CLS'], cls_df['log2FC'])
    
    ax.scatter(cls_df['CLS'], cls_df['log2FC'], alpha=0.4, s=8, color='steelblue')
    
    # 选择要标注的基因：AD 基因中 |CLS| 最大的前 N 个
    ad_genes_present = [g for g in ad_genes if g in cls_df['gene'].values]
    ad_subset = cls_df[cls_df['gene'].isin(ad_genes_present)]
    ad_subset = ad_subset.iloc[ad_subset['CLS'].abs().argsort()[-top_annotate:]]
    
    for _, row in ad_subset.iterrows():
        ax.annotate(row['gene'], (row['CLS'], row['log2FC']),
                    fontsize=10, alpha=0.9, weight='bold')
    
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Conditional Latent Shift (CLS)', fontsize=14)
    ax.set_ylabel('Observed log2 Fold Change', fontsize=14)
    
    n_samples = len(cls_df)
    ax.set_title(f'CLS vs log2FC\nSpearman ρ = {rho:.3f} (p = {p_rho:.2e}), N = {n_samples} genes', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_CLS_vs_log2FC.png'), dpi=300)
    plt.close()
    
    return rho, p_rho


def plot_top_cls_barchart(cls_df, output_dir, top_n=30):
    """Top N CLS 基因条形图（正负分开）"""
    top_positive = cls_df.nlargest(top_n, 'CLS')[['gene', 'CLS']]
    top_negative = cls_df.nsmallest(top_n, 'CLS')[['gene', 'CLS']]
    
    # 合并，按 CLS 排序
    combined = pd.concat([top_positive, top_negative])
    combined = combined.sort_values('CLS', ascending=False)
    
    colors = ['#d62728' if x > 0 else '#1f77b4' for x in combined['CLS']]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(combined['gene'], combined['CLS'], color=colors)
    ax.axvline(0, color='black', linewidth=1)
    ax.set_xlabel('Conditional Latent Shift (CLS)', fontsize=14)
    ax.set_title(f'Top {top_n} Positive and Negative CLS Genes', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'Figure_top_CLS_barchart.png'), dpi=300)
    plt.close()


def export_top_gene_table(cls_df, output_dir, top_n=30):
    """导出 Top N 基因表格（含功能注释，需手动补充）"""
    top_abs = cls_df.iloc[cls_df['CLS'].abs().argsort()[-top_n:]].sort_values('CLS', ascending=False)
    top_abs = top_abs[['gene', 'CLS', 'log2FC']]
    top_abs.to_csv(os.path.join(output_dir, f'Table_top_{top_n}_CLS_genes.csv'), index=False)
    
    # 同时生成 LaTeX 表格代码
    with open(os.path.join(output_dir, f'Table_top_{top_n}_CLS_genes.tex'), 'w') as f:
        f.write('\\begin{table}[htbp]\n\\centering\n\\caption{Top CLS genes}\n\\begin{tabular}{lrr}\n\\toprule\nGene & CLS & log2FC \\\\\n\\midrule\n')
        for _, row in top_abs.iterrows():
            f.write(f"{row['gene']} & {row['CLS']:.2f} & {row['log2FC']:.3f} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')


def ad_gene_enrichment(cls_df, ad_genes=AD_GENES_CORE, output_dir=None):
    """AD 基因集在 Top CLS 基因中的富集分析"""
    all_genes = set(cls_df['gene'])
    ad_genes_present = set([g for g in ad_genes if g in all_genes])
    
    # 取 CLS 绝对值排名前 500 的基因
    top_abs = cls_df.iloc[cls_df['CLS'].abs().argsort()[-500:]]
    top_set = set(top_abs['gene'])
    
    overlap = top_set & ad_genes_present
    k = len(overlap)
    K = len(ad_genes_present)
    n = len(top_set)
    N = len(all_genes)
    
    p_hyper = hypergeom.sf(k-1, N, K, n) if n > 0 and K > 0 else 1.0
    
    result = {
        'gene_set': 'AD_related_genes',
        'overlap_genes': sorted(overlap),
        'k': k, 'K': K, 'n': n, 'N': N,
        'p_value': p_hyper,
        'fold_enrichment': (k/n) / (K/N) if K>0 and n>0 else np.nan
    }
    
    if output_dir:
        pd.DataFrame([result]).to_csv(os.path.join(output_dir, 'AD_gene_enrichment.csv'), index=False)
    
    return result


def run_gsea_cls(cls_df, output_dir):
    """基于 CLS 排名的 GSEA（需要 gseapy）"""
    if gp is None:
        print("Skipping GSEA (gseapy not installed).")
        return None
    
    # 准备排名文件
    rnk = cls_df.set_index('gene')['CLS'].to_dict()
    
    try:
        pre_res = gp.prerank(
            rnk=rnk,
            gene_sets='KEGG_2021_Human',
            processes=4,
            permutation_num=1000,
            outdir=None,
            seed=42
        )
        res_df = pre_res.res2d
        res_df.to_csv(os.path.join(output_dir, 'GSEA_KEGG_results.csv'), index=False)
        
        # 绘制 Top 10 通路
        top_terms = res_df.head(10)
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(top_terms['Term'], top_terms['NES'])
        ax.set_xlabel('Normalized Enrichment Score (NES)')
        ax.set_title('Top KEGG Pathways Enriched by CLS')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'GSEA_top_pathways.png'), dpi=300)
        plt.close()
        
        return res_df
    except Exception as e:
        print(f"GSEA error: {e}")
        return None


def generate_summary_table(summary, cls_df):
    """生成汇总统计表"""
    rho, _ = spearmanr(cls_df['CLS'], cls_df['log2FC'])
    summary_dict = {
        'metric': ['Spearman ρ', 'CLS variance explained', 'Number of genes', 'Number of samples', 'Number of datasets'],
        'value': [
            f"{rho:.3f}",
            f"{rho**2:.3f}",
            len(cls_df),
            summary['n_samples'],
            summary['n_datasets']
        ]
    }
    summary_df = pd.DataFrame(summary_dict)
    return summary_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cls_file', required=True, help='Path to CLS_results.csv')
    parser.add_argument('--summary_file', required=True, help='Path to summary.csv')
    parser.add_argument('--output_dir', default='./paper_figures', help='Output directory')
    parser.add_argument('--top_n', type=int, default=30, help='Number of top genes for tables/plots')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cls_df, summary = load_data(args.cls_file, args.summary_file)
    print(f"Loaded {len(cls_df)} genes. Spearman ρ from summary: {summary['spearman_rho']:.4f}")

    # 1. 散点图
    rho, p_rho = plot_scatter_with_annotation(cls_df, args.output_dir)
    print(f"Plot saved. Spearman ρ = {rho:.4f}, p = {p_rho:.2e}")

    # 2. Top CLS 条形图
    plot_top_cls_barchart(cls_df, args.output_dir, args.top_n)

    # 3. 表格
    export_top_gene_table(cls_df, args.output_dir, args.top_n)

    # 4. AD 基因富集
    enrich = ad_gene_enrichment(cls_df, AD_GENES_CORE, args.output_dir)
    print("\nAD gene enrichment:")
    print(f"  Overlap: {enrich['overlap_genes']}")
    print(f"  p = {enrich['p_value']:.4f}, fold enrichment = {enrich['fold_enrichment']:.2f}")

    # 5. GSEA
    gsea_res = run_gsea_cls(cls_df, args.output_dir)
    if gsea_res is not None:
        print(f"GSEA completed. Top 5 pathways:")
        print(gsea_res.head(5)[['Term', 'NES', 'pval']])

    # 6. 汇总表
    summary_table = generate_summary_table(summary, cls_df)
    summary_table.to_csv(os.path.join(args.output_dir, 'Table_summary_stats.csv'), index=False)
    print(f"\nAll outputs saved to {args.output_dir}")

if __name__ == '__main__':
    main()