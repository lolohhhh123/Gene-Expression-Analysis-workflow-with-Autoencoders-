#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
筛选原始 Z 服从 log‑normal 分布的数据集（基于 Jarque-Bera 检验），
并整合其分布进行可视化。
输出：
  1. 过滤后的整体原始 Z 分布图
  2. 过滤后的整体变换后 Z 分布图
  3. 过滤后的整体 Q‑Q 图
  4. 统计报告
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis, jarque_bera, probplot

# ===================== 配置 =====================
Z_DIR = "./z_log_analysis_results/z_distributions"      # CSV 存放目录
OUTPUT_DIR = "./z_filtered_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 正态性检验的显著性水平
ALPHA = 0.05

# ===================== 辅助函数 =====================
def safe_log1p_shift(vals):
    """
    安全地计算 log1p(vals + shift)，使所有输入 > -1。
    返回变换后的数组以及使用的平移量。
    """
    min_val = np.min(vals)
    if min_val < 0:
        shift = -min_val + 1e-6    # 确保最小值变成 1e-6，log1p 安全
    else:
        shift = 0.0
    return np.log1p(vals + shift), shift

def is_lognormal(vals, alpha=0.05):
    """
    判断一组数据是否来自（平移后的）log‑normal 分布。
    使用 Jarque-Bera 检验（基于偏度和峰度，无样本量限制，结果稳定）。
    返回：(是否服从 log‑normal, p_value, 平移量)
    """
    log_vals, shift = safe_log1p_shift(vals)
    # 去除无效值
    log_vals = log_vals[~np.isnan(log_vals) & np.isfinite(log_vals)]
    if len(log_vals) < 3:
        return False, 0.0, shift
    # Jarque-Bera 检验
    _, p = jarque_bera(log_vals)
    return p >= alpha, p, shift

# ===================== 读取所有数据集 =====================
pattern_orig = "*_Z_original.csv"
orig_files = glob.glob(os.path.join(Z_DIR, pattern_orig))
if not orig_files:
    raise FileNotFoundError(f"未找到任何 {pattern_orig} 文件，请检查目录 {Z_DIR}")

dataset_info = []   # (name, raw_vals, trans_vals, is_log_normal, p_value, shift)

for f in orig_files:
    base = os.path.basename(f)
    ds_name = base.replace("_Z_original.csv", "")
    # 读取原始 Z
    raw_df = pd.read_csv(f, header=None)
    raw_vals = raw_df.values.flatten()
    raw_vals = raw_vals[~np.isnan(raw_vals) & np.isfinite(raw_vals)]
    if len(raw_vals) == 0:
        continue
    
    # 对应的变换后 Z 文件
    trans_file = os.path.join(Z_DIR, f"{ds_name}_Z_transformed.csv")
    if not os.path.exists(trans_file):
        print(f"警告：未找到 {ds_name} 的变换后文件，跳过该数据集")
        continue
    trans_df = pd.read_csv(trans_file, header=None)
    trans_vals = trans_df.values.flatten()
    trans_vals = trans_vals[~np.isnan(trans_vals) & np.isfinite(trans_vals)]
    
    # 判断原始 Z 是否服从（平移后）log‑normal
    is_ln, p_val, shift = is_lognormal(raw_vals, alpha=ALPHA)
    dataset_info.append((ds_name, raw_vals, trans_vals, is_ln, p_val, shift))

# 打印每个数据集检验结果
print("\n各数据集正态性检验结果（Jarque-Bera 检验，log1p(Z+shift)）：")
print(f"{'数据集':<20} {'p-value':<12} {'log‑normal?':<12} {'平移量':<12}")
print("-" * 60)
for name, _, _, is_ln, p_val, shift in dataset_info:
    print(f"{name:<20} {p_val:<12.4f} {'是' if is_ln else '否'} {shift:<12.4e}")

# 筛选出服从 log‑normal 的数据集
filtered_raw = []
filtered_trans = []
filtered_names = []

for name, raw_vals, trans_vals, is_ln, _, _ in dataset_info:
    if is_ln:
        filtered_raw.append(raw_vals)
        filtered_trans.append(trans_vals)
        filtered_names.append(name)

if len(filtered_raw) == 0:
    print("\n警告：没有数据集通过 log‑normal 检验，无法绘图。")
    exit(0)

print(f"\n通过筛选的数据集（共 {len(filtered_names)} 个）：{', '.join(filtered_names)}")

# 合并所有保留数据集的数值
all_raw = np.concatenate(filtered_raw)
all_trans = np.concatenate(filtered_trans)

# ===================== 统计摘要 =====================
def describe(vals, name):
    print(f"\n【{name}】（已筛选，仅保留 log‑normal 数据集）")
    print(f"  样本量: {len(vals):,}")
    print(f"  最小值: {np.min(vals):.6f}")
    print(f"  最大值: {np.max(vals):.6f}")
    print(f"  均值:   {np.mean(vals):.6f}")
    print(f"  标准差: {np.std(vals):.6f}")
    print(f"  偏度:   {skew(vals):.4f}")
    print(f"  峰度:   {kurtosis(vals):.4f}")

describe(all_raw, "原始 Z")
describe(all_trans, "log1p(Z+shift)")

# ===================== 绘图：分布对比 =====================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 原始 Z 分布
ax = axes[0]
sns.histplot(all_raw, bins=200, kde=True, color='steelblue', stat='density', ax=ax)
ax.set_title(f'Original Z (skew={skew(all_raw):.2f})')
ax.set_xlabel('Z value')
ax.set_ylabel('Density')
x = np.linspace(all_raw.min(), all_raw.max(), 200)
ax.plot(x, stats.norm.pdf(x, np.mean(all_raw), np.std(all_raw)), 'r--', linewidth=1.5, label='Normal fit')
ax.legend()

# 变换后 Z 分布
ax = axes[1]
sns.histplot(all_trans, bins=200, kde=True, color='darkorange', stat='density', ax=ax)
ax.set_title(f'log1p(Z+shift) (skew={skew(all_trans):.2f})')
ax.set_xlabel('log1p(Z+shift)')
ax.set_ylabel('Density')
x2 = np.linspace(all_trans.min(), all_trans.max(), 200)
ax.plot(x2, stats.norm.pdf(x2, np.mean(all_trans), np.std(all_trans)), 'r--', linewidth=1.5, label='Normal fit')
ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "filtered_distribution_comparison.png"), dpi=300)
plt.savefig(os.path.join(OUTPUT_DIR, "filtered_distribution_comparison.pdf"))
plt.show()

# ===================== Q-Q 图（随机采样最多10000点，仅用于绘图，不影响检验） =====================
sample_size = min(10000, len(all_raw))
raw_sample = np.random.choice(all_raw, sample_size, replace=False)
trans_sample = np.random.choice(all_trans, sample_size, replace=False)

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))

probplot(raw_sample, dist="norm", plot=axes2[0])
axes2[0].set_title(f'Original Z Q-Q (sample n={sample_size})')

probplot(trans_sample, dist="norm", plot=axes2[1])
axes2[1].set_title(f'log1p(Z+shift) Q-Q (sample n={sample_size})')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "filtered_qq_plots.png"), dpi=300)
plt.savefig(os.path.join(OUTPUT_DIR, "filtered_qq_plots.pdf"))
plt.show()

# ===================== 箱线图（截尾） =====================
def cap_outliers(vals, low=0.01, high=0.99):
    q_low, q_high = np.percentile(vals, [low, high])
    return vals[(vals >= q_low) & (vals <= q_high)]

raw_capped = cap_outliers(all_raw)
trans_capped = cap_outliers(all_trans)

fig3, ax3 = plt.subplots(figsize=(8, 6))
ax3.boxplot([raw_capped, trans_capped], labels=['Original Z', 'log1p(Z+shift)'])
ax3.set_title('Filtered datasets (capped at 1st and 99th percentile)')
ax3.set_ylabel('Value')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "filtered_boxplot.png"), dpi=300)
plt.show()

# ===================== 保存报告 =====================
report = f"""
========================================
筛选 log‑normal 数据集后的分布分析报告
========================================
原始数据总体本量: {len(all_raw):,}
变换后总样本量:   {len(all_trans):,}

筛选条件: 每个数据集的原始 Z 经过平移后，其 log1p 值通过 Jarque-Bera 检验 (p >= {ALPHA})
保留数据集数量: {len(filtered_names)}
保留数据集列表: {', '.join(filtered_names)}

统计指标（合并后）:
                        原始 Z              log1p(Z+shift)
最小值:        {np.min(all_raw):<18.6f}  {np.min(all_trans):<18.6f}
最大值:        {np.max(all_raw):<18.6f}  {np.max(all_trans):<18.6f}
均值:          {np.mean(all_raw):<18.6f}  {np.mean(all_trans):<18.6f}
标准差:        {np.std(all_raw):<18.6f}  {np.std(all_trans):<18.6f}
偏度:          {skew(all_raw):<18.4f}  {skew(all_trans):<18.4f}
峰度:          {kurtosis(all_raw):<18.4f}  {kurtosis(all_trans):<18.4f}

结论:
- 原始 Z 偏度 {skew(all_raw):.2f} → 变换后 {skew(all_trans):.2f}
- Q-Q 图的直线吻合程度直观反映正态性改善情况。
========================================
"""
print(report)
with open(os.path.join(OUTPUT_DIR, "filtered_statistics_report.txt"), "w") as f:
    f.write(report)

print(f"\n所有结果已保存到: {OUTPUT_DIR}")