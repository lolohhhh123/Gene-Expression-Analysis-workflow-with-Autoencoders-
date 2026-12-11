#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析每个数据集的基因重要性分布（原始 vs log1p变换）
检验变换后的正态性（Jarque-Bera），绘制直方图、Q-Q图，输出统计表。
如果基因重要性文件不存在，则自动切换到分析 Z 分布。
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import jarque_bera, skew, probplot

# ==================== 配置 ====================
# 基因重要性文件所在目录（通常为 integrated_analysis_with_z_log 的输出目录）
IMP_DIR = "./DAE"          # 请根据实际情况修改
# Z 文件所在目录（当分析 Z 时使用）
Z_DIR = "./z_log_analysis_results/z_distributions"

# 优先分析基因重要性（若找不到重要性文件则自动分析 Z）
ANALYZE_IMPORTANCE_FIRST = True

OUTPUT_DIR = "./gene_importance_distribution"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 辅助函数 ====================
def safe_log1p_transform(vals):
    """对 vals 进行平移（确保最小值 > -1）后计算 log1p，返回变换后的数组和平移量"""
    min_val = np.min(vals)
    if min_val < 0:
        shift = -min_val + 1e-6
    else:
        shift = 0.0
    return np.log1p(vals + shift), shift

def analyze_distribution(data, name, dataset_name, suffix=""):
    """分析一维数组的分布，绘制直方图和 Q-Q 图，返回偏度和 Jarque-Bera p值"""
    data = data[~np.isnan(data) & np.isfinite(data)]
    if len(data) == 0:
        print(f"  {name}: 无有效数据")
        return None, None
    skewness = skew(data)
    jb_stat, jb_p = jarque_bera(data)
    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(data, bins=100, density=True, alpha=0.7, color='steelblue')
    axes[0].set_title(f"{name}\nSkew={skewness:.2f}, JB p={jb_p:.4f}")
    axes[0].set_xlabel("Value")
    axes[0].set_ylabel("Density")
    probplot(data, dist="norm", plot=axes[1])
    axes[1].set_title(f"Q-Q plot ({name})")
    plt.suptitle(f"{dataset_name} - {suffix}")
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"{dataset_name}_{suffix.replace(' ', '_')}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return skewness, jb_p

# ==================== 分析基因重要性 ====================
def analyze_importance():
    # 查找所有重要性文件
    imp_files = glob.glob(os.path.join(IMP_DIR, "*_importance.csv"))
    if not imp_files:
        imp_files = glob.glob(os.path.join(IMP_DIR, "*_DAE_Lin_importance.csv"))
    if not imp_files:
        print(f"在 {IMP_DIR} 中未找到任何基因重要性 CSV 文件。")
        return False

    results = []
    for imp_file in imp_files:
        dataset_name = os.path.basename(imp_file).replace("_DAE_Lin_importance.csv", "").replace("_importance.csv", "")
        df = pd.read_csv(imp_file)
        if 'importance' not in df.columns:
            print(f"跳过 {imp_file}: 缺少 'importance' 列")
            continue
        imp_vals = df['importance'].values
        print(f"\n处理 {dataset_name}, 重要性数据点数: {len(imp_vals)}")

        # 原始重要性分布
        skew_raw, p_raw = analyze_distribution(imp_vals, "Raw importance", dataset_name, suffix="raw_importance")
        # 对原始重要性取 log1p
        imp_log, shift = safe_log1p_transform(imp_vals)
        skew_log, p_log = analyze_distribution(imp_log, f"log1p(importance+{shift:.4f})", dataset_name, suffix="log_importance")

        results.append({
            "Dataset": dataset_name,
            "Raw_skew": skew_raw,
            "Raw_JB_p": p_raw,
            "log_skew": skew_log,
            "log_JB_p": p_log,
            "shift": shift
        })

    if results:
        df_results = pd.DataFrame(results)
        df_results.to_csv(os.path.join(OUTPUT_DIR, "importance_distribution_summary.csv"), index=False)
        print("\n\n重要性分布分析完成。结果摘要：")
        print(df_results.to_string())
        return True
    else:
        return False

# ==================== 分析 Z（备用） ====================
def analyze_z():
    orig_files = glob.glob(os.path.join(Z_DIR, "*_Z_original.csv"))
    if not orig_files:
        print(f"在 {Z_DIR} 中未找到任何 Z 文件。")
        return False
    results = []
    for orig_file in orig_files:
        dataset_name = os.path.basename(orig_file).replace("_Z_original.csv", "")
        df = pd.read_csv(orig_file, header=None)
        Z_flat = df.values.flatten()
        print(f"\n处理 {dataset_name}, Z 数据点数: {len(Z_flat)}")

        skew_raw, p_raw = analyze_distribution(Z_flat, "Original Z", dataset_name, suffix="raw_Z")
        Z_log, shift = safe_log1p_transform(Z_flat)
        skew_log, p_log = analyze_distribution(Z_log, f"log1p(Z+{shift:.4f})", dataset_name, suffix="log_Z")
        results.append({
            "Dataset": dataset_name,
            "Raw_skew": skew_raw,
            "Raw_JB_p": p_raw,
            "log_skew": skew_log,
            "log_JB_p": p_log,
            "shift": shift
        })
    if results:
        df_results = pd.DataFrame(results)
        df_results.to_csv(os.path.join(OUTPUT_DIR, "z_distribution_summary.csv"), index=False)
        print("\n\nZ 分布分析完成。结果摘要：")
        print(df_results.to_string())
        return True
    else:
        return False

# ==================== 主流程 ====================
if __name__ == "__main__":
    if ANALYZE_IMPORTANCE_FIRST:
        success = analyze_importance()
        if not success:
            print("\n未找到基因重要性文件，切换到分析 Z 分布...")
            analyze_z()
    else:
        analyze_z()

    print(f"\n所有图表已保存至 {OUTPUT_DIR}")