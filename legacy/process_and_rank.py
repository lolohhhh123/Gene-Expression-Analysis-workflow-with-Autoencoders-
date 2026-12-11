#!/usr/bin/env python3
"""
cross_dataset_ranking_logz.py

For each converted CSV (gene_symbol, importance):
1. Natural log transformation (ln) of importance (offset added if non-positive).
2. Z-score normalization per dataset.
3. Across datasets, average Z-scores for each gene.
4. Output final ranking sorted by mean Z-score.
"""

import os
import sys
import glob
import pandas as pd
import numpy as np
from tqdm import tqdm

def process_and_rank(input_dir, output_file, top_k=None):
    all_files = glob.glob(os.path.join(input_dir, "*_converted.csv"))
    if not all_files:
        print(f"No *_converted.csv files found in {input_dir}")
        return

    gene_z_scores = []
    file_count = 0

    for f in tqdm(all_files, desc="Processing datasets"):
        df = pd.read_csv(f)
        if 'gene_symbol' not in df.columns or 'importance' not in df.columns:
            print(f"Warning: {f} missing required columns, skipping.")
            continue

        imp = df['importance'].values
        # 处理非正值（log要求>0）
        if (imp <= 0).any():
            # 计算一个小的偏移量，基于正数部分的最小值
            positive_vals = imp[imp > 0]
            if len(positive_vals) > 0:
                offset = positive_vals.min() * 0.01
            else:
                offset = 1e-6
            imp = imp + offset
            print(f"Added offset {offset:.2e} to {((imp - offset) <= 0).sum()} non-positive values in {f}")

        # 对数变换
        log_imp = np.log(imp)

        # 每个数据集内部 Z-score 标准化
        mean_log = log_imp.mean()
        std_log = log_imp.std()
        if std_log == 0:
            z_scores = np.zeros_like(log_imp)
        else:
            z_scores = (log_imp - mean_log) / std_log

        gene_z_scores.append(pd.Series(z_scores, index=df['gene_symbol'].values))
        file_count += 1

    if file_count == 0:
        print("No valid files processed.")
        return

    # 合并所有数据集的 Z-score（缺失的基因填 NaN）
    df_z_all = pd.concat(gene_z_scores, axis=1)
    # 计算每个基因的平均 Z-score（忽略 NaN）
    mean_z = df_z_all.mean(axis=1, skipna=True)
    mean_z_sorted = mean_z.sort_values(ascending=False)

    if top_k is not None:
        mean_z_sorted = mean_z_sorted.head(top_k)

    result_df = pd.DataFrame({
        'gene': mean_z_sorted.index,
        'mean_Z_score': mean_z_sorted.values,
        'rank': range(1, len(mean_z_sorted)+1)
    })
    result_df.to_csv(output_file, index=False)
    print(f"Saved {len(result_df)} genes to {output_file}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python cross_dataset_ranking_logz.py <input_converted_dir> <output_ranking.csv>")
        sys.exit(1)
    input_dir = sys.argv[1]
    out_file = sys.argv[2]
    process_and_rank(input_dir, out_file, top_k=None)