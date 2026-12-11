#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_gsea_from_csv.py

读取 gseapy 生成的 prerank 结果 CSV，绘制论文级条形图
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# 配置
# ============================================================================

CSV_FILE = "/home/hong/GAN/DAEvsVAE/results/paper_figures_v0.2/gsea_results/gseapy.gene_set.prerank.report.csv"  # 修改为你的实际路径
OUTPUT_DIR = "/home/hong/GAN/DAEvsVAE/results/paper_figures_v0.2/gsea_results"
FDR_CUTOFF = 0.05
TOP_N = 20
AD_KEYWORDS = ['Alzheimer', 'AD', 'neurodegenerative', 'amyloid', 'tau', 'presenilin']

# ============================================================================
# 主逻辑
# ============================================================================

def main():
    # 1. 读取 CSV
    if not os.path.exists(CSV_FILE):
        print(f"Error: File not found: {CSV_FILE}")
        return

    df = pd.read_csv(CSV_FILE)
    print(f"Loaded {len(df)} pathways from CSV.")
    print(f"Columns: {df.columns.tolist()}")

    # 确定 FDR 列和 p 值列
    if 'FDR q-val' in df.columns:
        fdr_col = 'FDR q-val'
    elif 'FDR' in df.columns:
        fdr_col = 'FDR'
    else:
        fdr_col = 'pval'  # 备用

    if 'NES' not in df.columns:
        print("Error: 'NES' column not found.")
        return

    # 2. 筛选显著通路
    df_sig = df[df[fdr_col] < FDR_CUTOFF].copy()
    print(f"Found {len(df_sig)} significant pathways (FDR < {FDR_CUTOFF})")

    if len(df_sig) == 0:
        print("No significant pathways found. Falling back to top 20 by NOM p-val.")
        if 'NOM p-val' in df.columns:
            pval_col = 'NOM p-val'
        elif 'pval' in df.columns:
            pval_col = 'pval'
        else:
            pval_col = fdr_col
        df_sig = df.nsmallest(20, pval_col).copy()

    # 3. 按 |NES| 排序，取全局前 TOP_N 条（不分正负）
    df_sig['absNES'] = df_sig['NES'].abs()
    top_n_df = df_sig.nlargest(TOP_N, 'absNES').drop(columns=['absNES']).copy()

    # 4. 可选：添加 AD 相关通路（只添加不在 top_n_df 中的前 5 条，以免过多）
    ad_df = df[df['Term'].str.contains('|'.join(AD_KEYWORDS), case=False, na=False)]
    if not ad_df.empty:
        ad_df_sig = ad_df[ad_df[fdr_col] < FDR_CUTOFF]  # 只取显著的
        if not ad_df_sig.empty:
            print(f"\n=== AD-related significant pathways ===")
            print(ad_df_sig[['Term', 'NES', fdr_col]].to_string(index=False))
            # 将 AD 通路加入，最多加 5 条，避免过多
            added = 0
            for _, row in ad_df_sig.iterrows():
                if row['Term'] not in top_n_df['Term'].values and added < 5:
                    top_n_df = pd.concat([top_n_df, pd.DataFrame([row])], ignore_index=True)
                    added += 1

    # 5. 最终排序（按 NES 升序，使负值在下，正值在上）
    top_n_df = top_n_df.sort_values('NES', ascending=True)

    # 6. 绘图
    n_pathways = len(top_n_df)
    # 动态高度：每个条 0.4 英寸，最小 5 英寸，最大 20 英寸（避免过大）
    fig_height = max(5, min(20, n_pathways * 0.4))
    fig, ax = plt.subplots(figsize=(16, fig_height))

    colors = ['#d62728' if x > 0 else '#1f77b4' for x in top_n_df['NES']]
    bars = ax.barh(top_n_df['Term'], top_n_df['NES'], color=colors)

    # 手动设置 x 轴范围，预留边距（0.5 或 10%）
    max_nes = max(abs(top_n_df['NES']))
    ax.set_xlim(-max_nes - 0.5, max_nes + 0.5)

    # 添加 NES 数值（放在条形末端，偏移量固定 0.1）
    for bar, val in zip(bars, top_n_df['NES']):
        if val > 0:
            x_pos = val + 0.1
            ha = 'left'
        else:
            x_pos = val - 0.1
            ha = 'right'
        ax.text(x_pos, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', va='center', ha=ha, fontsize=8)

    ax.axvline(0, color='black', linewidth=1.5)
    ax.set_xlabel('Normalized Enrichment Score (NES)', fontsize=14)
    ax.set_title(f'Top {TOP_N} GSEA Pathways (by |NES|, FDR < {FDR_CUTOFF})', fontsize=14)
    ax.tick_params(labelsize=11)

    # 调整布局，确保标题可见
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)  # 为标题留空间

    # 保存（不再使用 bbox_inches='tight'，以免裁剪边距）
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUTPUT_DIR, 'GSEA_top_pathways_custom.png'), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, 'GSEA_top_pathways_custom.pdf'))
    plt.close()

    print(f"\nPlot saved to {OUTPUT_DIR}/GSEA_top_pathways_custom.png")

    # 保存显著通路表
    df_sig_sorted = df_sig.sort_values('NES', ascending=False)
    df_sig_sorted.to_csv(os.path.join(OUTPUT_DIR, 'GSEA_significant_pathways.csv'), index=False)
    print(f"Significant pathways table saved to {OUTPUT_DIR}/GSEA_significant_pathways.csv")

if __name__ == '__main__':
    main()