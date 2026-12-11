#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_ablation_figure.py

将 Ablation 实验结果（Table 2）转换为 Figure（双面板图）。
Panel A: Jaccard index 对比（各 Variant 在不同 Top-K 下的表现）
Panel B: Spearman ρ 对比

Usage:
python plot_ablation_figure.py
"""

import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# 数据
# ============================================================================

variants = ['Full', 'No_ClassLoss', 'No_L1', 'NonLinearDecoder']
top_k = ['Top-100', 'Top-200', 'Top-500', 'Top-1000']

# Jaccard 数据 (行 = variants, 列 = top_k)
jaccard_data = {
    'Full': [0.10815, 0.11644, 0.12684, 0.13415],
    'No_ClassLoss': [0.10809, 0.11622, 0.12683, 0.13364],
    'No_L1': [0.10803, 0.11615, 0.12668, 0.13411],
    'NonLinearDecoder': [0.01854, 0.04424, 0.06661, 0.07271]
}

# Spearman ρ 数据
rho_data = {
    'Full': 0.339,
    'No_ClassLoss': 0.316,
    'No_L1': 0.291,
    'NonLinearDecoder': 0.289
}

# 颜色方案
colors = {
    'Full': '#d62728',           # 红色
    'No_ClassLoss': '#1f77b4',   # 蓝色
    'No_L1': '#ff7f0e',          # 橙色
    'NonLinearDecoder': '#2ca02c' # 绿色
}

# ============================================================================
# 绘图
# ============================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# ---- Panel A: Jaccard 柱状图 ----
x = np.arange(len(top_k))
width = 0.2  # 每个柱子的宽度

for i, (variant, color) in enumerate(colors.items()):
    offset = (i - 1.5) * width  # 居中偏移
    bars = ax1.bar(x + offset, jaccard_data[variant], width, 
                   label=variant, color=color, edgecolor='black', linewidth=0.5)

ax1.set_xlabel('Top-K Genes', fontsize=12)
ax1.set_ylabel('Jaccard Index', fontsize=12)
ax1.set_xticks(x)
ax1.set_xticklabels(top_k)
ax1.set_ylim(0, 0.16)
ax1.legend(loc='upper left', fontsize=10)
ax1.set_title('A: Cross-dataset Jaccard consistency', fontsize=13)
ax1.grid(axis='y', alpha=0.3)

# 在柱子上添加数值标签（仅对 Full 和 NonLinearDecoder 标注关键值，避免拥挤）
for i, variant in enumerate(variants):
    offset = (i - 1.5) * width
    vals = jaccard_data[variant]
    if variant == 'Full':
        for j, v in enumerate(vals):
            ax1.text(x[j] + offset, v + 0.003, f'{v:.4f}', 
                     ha='center', va='bottom', fontsize=7, color='black')
    elif variant == 'NonLinearDecoder':
        for j, v in enumerate(vals):
            if j == 0 or j == 3:  # 只标注两端
                ax1.text(x[j] + offset, v + 0.003, f'{v:.4f}', 
                         ha='center', va='bottom', fontsize=7, color='black')


# ---- Panel B: Spearman ρ 柱状图 ----
variants_list = list(rho_data.keys())
rho_values = [rho_data[v] for v in variants_list]
rho_colors = [colors[v] for v in variants_list]

bars = ax2.bar(variants_list, rho_values, color=rho_colors, 
               edgecolor='black', linewidth=0.5)

ax2.set_ylabel('Spearman ρ', fontsize=12)
ax2.set_ylim(0, 0.45)
ax2.set_title('B: Spearman ρ (Z-score vs ranking)', fontsize=13)
ax2.grid(axis='y', alpha=0.3)

# 在柱子上添加数值标签
for bar, val in zip(bars, rho_values):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.01, f'{val:.3f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')


# ---- 总结信息（在图下方添加注释） ----
plt.tight_layout()

# 额外在底部添加文字说明（使用 subplots_adjust 预留空间）
#fig.subplots_adjust(bottom=0.12)
#fig.text(0.5, 0.02, 
#         'NonLinearDecoder shows 47% reduction in Top-500 Jaccard compared to Full',
#         ha='center', fontsize=10, style='italic', color='#2ca02c')

# 保存图片
plt.savefig('Figure_Ablation.png', dpi=300, bbox_inches='tight')
plt.savefig('Figure_Ablation.pdf', bbox_inches='tight')

print("Figure saved as: Figure_Ablation.png and Figure_Ablation.pdf")

# ============================================================================
# 可选：生成补充材料用的完整表格（文本版）
# ============================================================================

print("\n" + "="*60)
print("Data used for plotting (can be used for Supplemental Table):")
print("="*60)
print(f"{'Variant':<18} {'Top-100':<10} {'Top-200':<10} {'Top-500':<10} {'Top-1000':<10} {'ρ':<8}")
print("-"*70)
for variant in variants:
    print(f"{variant:<18} {jaccard_data[variant][0]:<10.5f} {jaccard_data[variant][1]:<10.5f} "
          f"{jaccard_data[variant][2]:<10.5f} {jaccard_data[variant][3]:<10.5f} {rho_data[variant]:<8.3f}")