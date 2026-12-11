#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重新检查每个数据集的 Z 分布：原始 vs log1p(平移后)
输出：
- 每个数据集的分布直方图（原始、平移后log）
- Q-Q 图对比
- Jarque-Bera 检验结果
- 统计摘要（偏度、峰度等）
同时分析基因重要性分布（可选）
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import jarque_bera, skew, kurtosis, probplot

# ==================== 配置 ====================
Z_DIR = "./z_log_analysis_results/z_distributions"   # 存放 Z CSV 的目录
OUTPUT_DIR = "./z_recheck_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 如果还想分析基因重要性文件，请指定重要性文件目录（默认 None）
IMP_DIR = None   # 例如 "./z_log_analysis_results" 或 None

# ==================== 辅助函数 ====================
def safe_log1p_transform(vals):
    """对 vals 进行平移（确保最小值> -1）后计算 log1p，返回变换后的数组和平移量"""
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

# ==================== 主流程 ====================
# 1. 查找所有原始 Z 文件
orig_files = glob.glob(os.path.join(Z_DIR, "*_Z_original.csv"))
if not orig_files:
    raise FileNotFoundError(f"在 {Z_DIR} 中未找到任何 *_Z_original.csv 文件。")

print(f"找到 {len(orig_files)} 个数据集。\n")

results = []

for orig_file in orig_files:
    base = os.path.basename(orig_file)
    dataset_name = base.replace("_Z_original.csv", "")
    print(f"\n处理数据集: {dataset_name}")

    # 读取原始 Z（形状：样本 × 潜在维度）
    df_raw = pd.read_csv(orig_file, header=None)
    Z_raw = df_raw.values   # 2D array
    # 将所有元素展平为一维（因为我们要看所有潜在维度合并后的分布）
    Z_raw_flat = Z_raw.flatten()
    print(f"  原始 Z 形状: {Z_raw.shape}, 展平后点数: {len(Z_raw_flat)}")

    # 读取对应的变换后 Z 文件
    trans_file = os.path.join(Z_DIR, f"{dataset_name}_Z_transformed.csv")
    if not os.path.exists(trans_file):
        print(f"  警告：未找到变换后文件 {trans_file}，跳过该数据集的变换后分析。")
        Z_trans_flat = None
    else:
        df_trans = pd.read_csv(trans_file, header=None)
        Z_trans = df_trans.values
        Z_trans_flat = Z_trans.flatten()
        print(f"  变换后 Z 形状: {Z_trans.shape}, 展平后点数: {len(Z_trans_flat)}")

    # ---- 分析原始 Z 的分布（直接原始值）----
    skew_raw, p_raw = analyze_distribution(Z_raw_flat, "Original Z (raw)", dataset_name, suffix="original_Z_raw")
    results.append({
        "Dataset": dataset_name,
        "Type": "raw",
        "Skewness": skew_raw,
        "JB_p": p_raw
    })

    # ---- 对原始 Z 重新进行 safe_log1p 变换（保证与生成时一致）----
    Z_log_trans, shift_used = safe_log1p_transform(Z_raw_flat)
    skew_log, p_log = analyze_distribution(Z_log_trans, f"log1p(Z+{shift_used:.4f})", dataset_name, suffix="log1p_transformed")
    results.append({
        "Dataset": dataset_name,
        "Type": "log1p_transformed",
        "Skewness": skew_log,
        "JB_p": p_log
    })

    # ---- 使用文件中已保存的变换后数据（如果有）进行对比 ----
    if Z_trans_flat is not None:
        skew_saved, p_saved = analyze_distribution(Z_trans_flat, "Saved transformed Z (from file)", dataset_name, suffix="saved_transformed")
        results.append({
            "Dataset": dataset_name,
            "Type": "saved_transformed",
            "Skewness": skew_saved,
            "JB_p": p_saved
        })
        # 检查与重新计算的是否一致
        if not np.allclose(Z_log_trans, Z_trans_flat, rtol=1e-5):
            print(f"  警告：重新计算的变换结果与保存的文件不一致！请检查生成过程。")

# ==================== 保存结果表格 ====================
df_results = pd.DataFrame(results)
df_results.to_csv(os.path.join(OUTPUT_DIR, "z_distribution_summary.csv"), index=False)
print("\n\n" + "="*60)
print("所有数据集的分布分析完成，结果摘要：")
print(df_results.to_string())

# ==================== 可选：分析基因重要性分布 ====================
if IMP_DIR is not None and os.path.isdir(IMP_DIR):
    print("\n" + "="*60)
    print("分析基因重要性分布（如果有）...")
    imp_files = glob.glob(os.path.join(IMP_DIR, "*_importance.csv"))  # 根据实际文件名模式调整
    if not imp_files:
        imp_files = glob.glob(os.path.join(IMP_DIR, "*_DAE_Lin_importance.csv"))
    for imp_file in imp_files:
        ds_name = os.path.basename(imp_file).replace("_DAE_Lin_importance.csv", "").replace("_importance.csv", "")
        df_imp = pd.read_csv(imp_file)
        if 'importance' in df_imp.columns:
            imp_vals = df_imp['importance'].values
            skew_imp, p_imp = analyze_distribution(imp_vals, "Gene Importance", ds_name, suffix="gene_importance")
            print(f"  {ds_name}: importance skew={skew_imp:.4f}, JB p={p_imp:.4f}")

print(f"\n所有图表已保存至 {OUTPUT_DIR}")