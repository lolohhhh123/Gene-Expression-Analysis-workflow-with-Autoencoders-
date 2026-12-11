#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Permutation test for cross-dataset gene ranking consistency.
"""

import os
import glob
import numpy as np
import pandas as pd
from itertools import combinations
from tqdm import tqdm
import random
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
METHOD_DIR = '/home/hong/GAN/DAEvsVAE/DAE_convert'
FILE_PATTERN = '*_DAE_Lin_importance_converted.csv'  # DAE-Lin results
TOP_K = 200
N_PERMUTATIONS = 1000
OUTPUT_DIR = './permutation_test_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Helper: Load top genes from a CSV file
# ------------------------------------------------------------
def load_genes_from_file(file_path, top_k=TOP_K):
    df = pd.read_csv(file_path)
    if 'gene' in df.columns:
        gene_col = 'gene'
    elif 'gene_names' in df.columns:
        gene_col = 'gene_names'
    else:
        gene_col = df.columns[0]
    if 'importance' in df.columns:
        imp_col = 'importance'
    else:
        imp_col = df.columns[1]
    df_sorted = df.sort_values(by=imp_col, ascending=False)
    return set(df_sorted.head(top_k)[gene_col].tolist())

# ------------------------------------------------------------
def permutation_test(method_dir, file_pattern, top_k=TOP_K, n_perm=N_PERMUTATIONS):
    files = glob.glob(os.path.join(method_dir, file_pattern))
    if len(files) < 2:
        return None, None, None, None

    print(f"Loading top-{top_k} genes from {len(files)} datasets...")
    # 加载真实基因集
    real_sets = [load_genes_from_file(f, top_k) for f in files]
    all_genes = sorted(list(set.union(*real_sets)))
    n_genes = len(all_genes)
    print(f"Total unique genes: {n_genes}")

    # 计算真实的跨数据集一致性
    real_jaccards = []
    for (s1, s2) in combinations(real_sets, 2):
        inter = len(s1 & s2)
        union = len(s1 | s2)
        if union > 0:
            real_jaccards.append(inter / union)
    real_mean = np.mean(real_jaccards) if real_jaccards else 0.0
    print(f"Real consistency (mean Jaccard): {real_mean:.6f}")

    # 构建零分布：使用随机基因集
    null_means = []
    print(f"Running {n_perm} permutations...")
    for _ in tqdm(range(n_perm)):
        # 为每个数据集独立生成一个包含 top_k 个随机基因的集合
        # 注意：为了更严格的测试，我们从所有基因中随机抽取
        perm_sets = []
        for _ in range(len(files)):
            # 如果随机基因集大小超过总基因数，则进行有放回采样
            if top_k > n_genes:
                genes = random.choices(all_genes, k=top_k)
            else:
                genes = random.sample(all_genes, top_k)
            perm_sets.append(set(genes))
        perm_jaccards = []
        for (s1, s2) in combinations(perm_sets, 2):
            inter = len(s1 & s2)
            union = len(s1 | s2)
            if union > 0:
                perm_jaccards.append(inter / union)
        null_means.append(np.mean(perm_jaccards) if perm_jaccards else 0.0)

    # 计算 p-value (经验估计，使用 '+1' 平滑)
    p_value = (np.sum(np.array(null_means) >= real_mean) + 1) / (n_perm + 1)
    print(f"Permutation p-value: {p_value:.6f}")

    # 可视化零分布
    plt.figure(figsize=(10, 6))
    sns.histplot(null_means, bins=50, kde=True, color='skyblue', alpha=0.7)
    plt.axvline(real_mean, color='red', linestyle='--', linewidth=2, label=f'Observed Jaccard = {real_mean:.4f}')
    plt.xlabel(f'Mean pairwise Jaccard (Top-{top_k})')
    plt.ylabel('Frequency')
    plt.title(f'Permutation Test for Cross-Dataset Consistency\nMethod: DAE_Lin')
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, f'permutation_distribution_top{top_k}.png'), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, f'permutation_distribution_top{top_k}.pdf'))
    plt.show()

    return real_mean, np.mean(null_means), np.std(null_means), p_value

# ------------------------------------------------------------
if __name__ == "__main__":
    print("=== Permutation Test for DAE-Lin ===")
    observed, null_mean, null_std, p = permutation_test(METHOD_DIR, FILE_PATTERN)
    if observed is not None:
        print("\n=== Results ===")
        print(f"Observed mean Jaccard (Top-{TOP_K}): {observed:.6f}")
        print(f"Null distribution mean ± std: {null_mean:.6f} ± {null_std:.6f}")
        print(f"P-value (empirical): {p:.6f}")
        # 可选: 将结果写入 CSV 文件
        result_df = pd.DataFrame([{
            'Method': 'DAE_Lin',
            'Top_K': TOP_K,
            'Observed_Jaccard': observed,
            'Null_Mean': null_mean,
            'Null_Std': null_std,
            'P_value': p
        }])
        result_df.to_csv(os.path.join(OUTPUT_DIR, 'permutation_results.csv'), index=False)