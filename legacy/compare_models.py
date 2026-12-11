#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare top-k gene rankings between Autoencoder and DAE-Lin models.
Output: (1) overlap summary CSV, (2) overlap gene lists CSV, (3) bar plots.
"""

import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

def load_top_genes_with_full(file_path, top_k):
    """
    读取 CSV，返回 top_k 基因名的 set 以及完整排序的 DataFrame（用于可能的高级操作）
    """
    df = pd.read_csv(file_path)
    # 确定基因名列
    if 'gene_names' in df.columns:
        gene_col = 'gene_names'
    elif 'gene' in df.columns:
        gene_col = 'gene'
    else:
        gene_col = df.columns[0]
    imp_col = df.columns[1]
    df_sorted = df.sort_values(by=imp_col, ascending=False)
    top_genes = set(df_sorted.head(top_k)[gene_col].tolist())
    return top_genes, df_sorted

def compare_models(auto_dir, dae_dir, out_dir, top_k_list=[10, 50, 100, 500]):
    auto_files = glob.glob(os.path.join(auto_dir, "*_weights.csv"))
    if not auto_files:
        auto_files = glob.glob(os.path.join(auto_dir, "*_weights.xlsx"))

    summary_rows = []
    overlap_records = []  # 存储每个 (dataset, k) 的重叠基因

    for auto_path in tqdm(auto_files, desc="Processing"):
        base = os.path.basename(auto_path).replace("_weights.csv", "").replace("_weights.xlsx", "")
        dae_path = os.path.join(dae_dir, f"{base}_DAE_Lin_importance.csv")
        if not os.path.exists(dae_path):
            print(f"Skip {base}: no DAE-Lin file")
            continue

        row = {'dataset': base}
        for k in top_k_list:
            auto_genes, _ = load_top_genes_with_full(auto_path, k)
            dae_genes, _ = load_top_genes_with_full(dae_path, k)
            overlap = auto_genes.intersection(dae_genes)
            row[f'top{k}_overlap'] = len(overlap)
            row[f'top{k}_overlap_pct'] = len(overlap) / k * 100
            overlap_records.append({
                'dataset': base,
                'top_k': k,
                'overlap_genes': ';'.join(sorted(overlap))
            })
        summary_rows.append(row)

    if not summary_rows:
        print("No valid dataset pairs found.")
        return

    df_summary = pd.DataFrame(summary_rows)
    df_overlap = pd.DataFrame(overlap_records)
    os.makedirs(out_dir, exist_ok=True)
    df_summary.to_csv(os.path.join(out_dir, "overlap_summary.csv"), index=False)
    df_overlap.to_csv(os.path.join(out_dir, "overlap_gene_lists.csv"), index=False)
    print(f"Saved summary to {out_dir}/overlap_summary.csv")
    print(f"Saved gene lists to {out_dir}/overlap_gene_lists.csv")

    # 绘图
    for k in top_k_list:
        pct_col = f'top{k}_overlap_pct'
        if pct_col not in df_summary.columns:
            continue
        plt.figure(figsize=(12, 6))
        df_sorted = df_summary.sort_values(pct_col, ascending=False)
        # 修复警告：使用 hue 并禁用 legend
        sns.barplot(data=df_sorted, x='dataset', y=pct_col, hue='dataset', palette='viridis', legend=False)
        plt.title(f'Top-{k} Gene Overlap: Autoencoder vs DAE-Lin')
        plt.xlabel('Dataset')
        plt.ylabel('Overlap (%)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'top{k}_overlap_bar.png'), dpi=150)
        plt.close()

    # 箱线图
    plt.figure(figsize=(8, 6))
    df_melt = pd.melt(df_summary, id_vars='dataset',
                      value_vars=[f'top{k}_overlap_pct' for k in top_k_list],
                      var_name='TopK', value_name='Overlap%')
    df_melt['TopK'] = df_melt['TopK'].str.replace('_overlap_pct', '').str.replace('top', 'Top ')
    sns.boxplot(data=df_melt, x='TopK', y='Overlap%')
    sns.stripplot(data=df_melt, x='TopK', y='Overlap%', color='black', alpha=0.5)
    plt.title('Overlap Distribution Across Datasets')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'overlap_boxplot.png'), dpi=150)
    plt.close()

if __name__ == "__main__":
    # 请根据实际路径修改
    AUTO_DIR = "/home/hong/GAN/DAEvsVAE/newFinish"      # 存放 *_weights.csv 的目录
    DAE_DIR = "/home/hong/GAN/DAEvsVAE/DAE"           # 存放 *_DAE_Lin_importance.csv 的目录
    OUT_DIR = "/home/hong/GAN/DAEvsVAE/comparison_results"

    compare_models(AUTO_DIR, DAE_DIR, OUT_DIR)