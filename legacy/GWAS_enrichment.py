#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GWAS 富集分析脚本
用途：比较 DAE-Lin 与 cVAE 排名前N的基因在 AD GWAS 基因集中的富集情况
输入：
    - DAE-Lin 结果文件 (CSV格式，列: Gene_symbol, Score, Rank)
    - cVAE 结果文件 (CSV格式，列: Gene_symbol, Score, Rank)
    - GWAS 基因列表文件 (CSV格式，列: GENE)
输出：
    - 控制台打印富集统计
    - 柱状图 (PDF + PNG)
"""

import pandas as pd
import numpy as np
from scipy.stats import hypergeom
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
import os

# =============================================================================
# 用户配置参数（请根据实际路径修改）
# =============================================================================

# DAE-Lin 结果文件路径
DAE_RESULT_FILE = r"B:\latest work\20241015-latest manuscript\20260710-BMC bioinformatics\Supp\S8 DAE-Lin_results_Supplementary Material.csv"

# cVAE 结果文件路径
CVAE_RESULT_FILE = r"B:\latest work\20241015-latest manuscript\20260710-BMC bioinformatics\Supp\S7 AE_results_Supplementary Material.csv"

# GWAS 基因列表文件路径（一列，列名为 GENE）
GWAS_FILE = r"B:\latest work\20241015-latest manuscript\20260710-BMC bioinformatics\Supp\gwas.csv"

# 取前 N 个基因（默认 500）
TOP_N = 500

# 输出图片文件名（可自定义）
OUTPUT_PREFIX = "GWAS_enrichment"

# =============================================================================
# 1. 读取数据
# =============================================================================

def load_result_file(filepath):
    """读取结果CSV，返回DataFrame，要求包含 Gene_symbol, Score, Rank 列"""
    df = pd.read_csv(filepath)
    required_cols = ['Gene_symbol', 'Score', 'Rank']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"文件 {filepath} 缺少必需的列: {col}")
    return df

def load_gwas_file(filepath):
    """读取GWAS基因列表，返回去重后的基因列表"""
    df = pd.read_csv(filepath)
    if 'GENE' not in df.columns:
        raise ValueError(f"GWAS文件 {filepath} 缺少 'GENE' 列")
    genes = df['GENE'].dropna().str.strip().unique().tolist()
    return genes

# 读取
print("正在读取数据...")
dae_df = load_result_file(DAE_RESULT_FILE)
cvae_df = load_result_file(CVAE_RESULT_FILE)
gwas_genes = load_gwas_file(GWAS_FILE)

print(f"DAE-Lin 结果总行数: {len(dae_df)}")
print(f"cVAE 结果总行数: {len(cvae_df)}")
print(f"GWAS 基因数 (去重后): {len(gwas_genes)}")

# =============================================================================
# 2. 构建背景基因集 (N)
#    将两个结果文件中的所有基因合并去重作为背景
# =============================================================================

all_genes = pd.concat([dae_df['Gene_symbol'], cvae_df['Gene_symbol']], ignore_index=True)
all_genes = all_genes.dropna().str.strip().unique().tolist()
N = len(all_genes)
print(f"\n背景基因总数 (N) = {N}")

# =============================================================================
# 3. 提取每个方法的 Top N 基因
# =============================================================================

def get_top_genes(df, n):
    """按 Rank 升序取前 n 个基因"""
    df_sorted = df.sort_values('Rank').head(n)
    return df_sorted['Gene_symbol'].dropna().str.strip().unique().tolist()

dae_top = get_top_genes(dae_df, TOP_N)
cvae_top = get_top_genes(cvae_df, TOP_N)

print(f"\nDAE-Lin Top {TOP_N} 基因数: {len(dae_top)}")
print(f"cVAE Top {TOP_N} 基因数: {len(cvae_top)}")

# =============================================================================
# 4. 计算重叠和富集
# =============================================================================

gwas_set = set(gwas_genes)
dae_set = set(dae_top)
cvae_set = set(cvae_top)

dae_overlap = dae_set & gwas_set
cvae_overlap = cvae_set & gwas_set

k_dae = len(dae_overlap)
k_cvae = len(cvae_overlap)

# 超几何检验 (survival function: P(X >= k))
p_dae = hypergeom.sf(k_dae - 1, N, len(gwas_genes), TOP_N)
p_cvae = hypergeom.sf(k_cvae - 1, N, len(gwas_genes), TOP_N)

# 富集倍数
expected_k = (len(gwas_genes) / N) * TOP_N
fold_dae = (k_dae / TOP_N) / (len(gwas_genes) / N)
fold_cvae = (k_cvae / TOP_N) / (len(gwas_genes) / N)

# =============================================================================
# 5. 输出结果
# =============================================================================

print("\n" + "="*60)
print("GWAS 富集分析结果")
print("="*60)
print(f"背景基因总数 (N)             : {N}")
print(f"GWAS 基因总数 (K)            : {len(gwas_genes)}")
print(f"取 Top 基因数                : {TOP_N}")
print(f"随机期望重叠数               : {expected_k:.2f}")
print("-"*60)
print(f"DAE-Lin 重叠基因数           : {k_dae}")
print(f"DAE-Lin 富集倍数             : {fold_dae:.2f}x")
print(f"DAE-Lin P-value              : {p_dae:.4e} (超几何检验)")
print("-"*60)
print(f"cVAE 重叠基因数              : {k_cvae}")
print(f"cVAE 富集倍数                : {fold_cvae:.2f}x")
print(f"cVAE P-value                 : {p_cvae:.4e} (超几何检验)")
print("="*60)

# 列出重叠基因（可用于补充材料）
print("\nDAE-Lin 与 GWAS 重叠的基因 (共 {} 个):".format(k_dae))
print(", ".join(sorted(dae_overlap)[:20]) + (", ..." if k_dae>20 else ""))

print("\ncVAE 与 GWAS 重叠的基因 (共 {} 个):".format(k_cvae))
print(", ".join(sorted(cvae_overlap)[:20]) + (", ..." if k_cvae>20 else ""))

# =============================================================================
# 6. 绘制图表
# =============================================================================

sns.set_style("whitegrid")
plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

fig, ax = plt.subplots(figsize=(8, 5))

methods = ['DAE-Lin', 'cVAE', 'Random Expectation']
fold_values = [fold_dae, fold_cvae, 1.0]
p_values = [p_dae, p_cvae, 1.0]  # 随机期望的p值为1
overlap_counts = [k_dae, k_cvae, expected_k]

colors = ['#2E86AB', '#A23B72', '#D3D3D3']
bars = ax.bar(methods, fold_values, color=colors,
              edgecolor='black', linewidth=1.2, zorder=2)

# 在柱子上标注 P 值
for bar, p, count in zip(bars, p_values, overlap_counts):
    height = bar.get_height()
    if p < 0.001:
        label = 'p < 0.001'
    elif p < 0.01:
        label = f'p = {p:.3f}'
    elif p < 0.05:
        label = f'p = {p:.3f}'
    else:
        label = f'p = {p:.2f}'
    # 标注p值
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
            label, ha='center', va='bottom', fontsize=11, fontweight='bold')
    # 在柱内部标注重叠个数
    if height > 0.3:  # 避免文字被挤出
        ax.text(bar.get_x() + bar.get_width()/2., height/2,
                f'n = {count:.0f}', ha='center', va='center',
                color='white', fontweight='bold', fontsize=12)

# 基线（无富集）
ax.axhline(y=1, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
           label='Fold = 1 (baseline)')

# 坐标轴标签
ax.set_ylabel('Fold Enrichment (GWAS genes in Top {})'.format(TOP_N),
              fontsize=14, fontweight='bold')
ax.set_xlabel('Method', fontsize=14, fontweight='bold')
ax.set_ylim(0, max(fold_values) * 1.35)

# 图例
handles = [Patch(facecolor='none', edgecolor='none',
                 label=f'Background: N={N}, K={len(gwas_genes)}'),
           plt.Line2D([0], [0], color='red', linestyle='--',
                      linewidth=1.5, alpha=0.7, label='Fold = 1 (baseline)')]
ax.legend(handles=handles, loc='upper left', frameon=True)

# 网格
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()

# 保存图片
plt.savefig(f"{OUTPUT_PREFIX}.pdf", bbox_inches='tight', dpi=600)
plt.savefig(f"{OUTPUT_PREFIX}.png", bbox_inches='tight', dpi=600)
print(f"\n图表已保存为: {OUTPUT_PREFIX}.pdf 和 {OUTPUT_PREFIX}.png")
plt.show()