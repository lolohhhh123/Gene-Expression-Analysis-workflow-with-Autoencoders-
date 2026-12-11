import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置风格，适合学术期刊
sns.set_style("whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.linewidth'] = 0.8

# 数据
top_k = [100, 200, 500, 1000, 2000, 5000]
methods = {
    'Sparse PCA': [0.0026, 0.0041, 0.0073, 0.0114, 0.0170, 0.0325],
    'PCA + Logistic': [0.0025, 0.0050, 0.0077, 0.0114, 0.0167, 0.0309],
    'LASSO': [0.0127, 0.0175, 0.0249, 0.0377, 0.0521, 0.0643],
    'Elastic Net': [0.0184, 0.0196, 0.0233, 0.0314, 0.0434, 0.0596],
    'AE-cVAE': [0.0191, 0.0324, 0.0414, 0.0484, 0.0616, 0.1081],
    'DAE-Lin (ours)': [0.0181, 0.0409, 0.0638, 0.0709, 0.0836, 0.1252]
}

# 颜色方案（避免太鲜艳）
colors = {
    'Sparse PCA': '#7f7f7f',
    'PCA + Logistic': '#bdbdbd',
    'LASSO': '#4c72b0',
    'Elastic Net': '#dd8452',
    'AE-cVAE': '#55a868',
    'DAE-Lin (ours)': '#c44e52'
}
line_styles = {
    'Sparse PCA': '--',
    'PCA + Logistic': ':',
    'LASSO': '-',
    'Elastic Net': '-',
    'AE-cVAE': '-',
    'DAE-Lin (ours)': '-'
}
markers = {
    'Sparse PCA': 's',
    'PCA + Logistic': '^',
    'LASSO': 'o',
    'Elastic Net': 'D',
    'AE-cVAE': '^',
    'DAE-Lin (ours)': 'o'
}

# 绘图
fig, ax = plt.subplots(figsize=(8, 5))

for name, values in methods.items():
    ax.plot(top_k, values, 
            label=name, 
            color=colors[name], 
            linestyle=line_styles.get(name, '-'),
            marker=markers.get(name, 'o'),
            markersize=6, 
            linewidth=2,
            alpha=0.9)

# 对数坐标（x轴为 log2 可读性更好）
ax.set_xscale('log')
ax.set_xticks(top_k)
ax.set_xticklabels(top_k)
ax.set_xlabel('Top K genes', fontsize=12)
ax.set_ylabel('Jaccard consistency (average pairwise)', fontsize=12)
ax.set_title('Cross-dataset ranking stability', fontsize=14)
ax.legend(loc='lower right', fontsize=9, frameon=True, fancybox=False, edgecolor='gray')
ax.grid(True, linestyle='--', alpha=0.6)

# 优化 y 轴范围
ax.set_ylim(0, 0.14)
ax.set_yticks(np.arange(0, 0.15, 0.02))

plt.tight_layout()
plt.savefig('consistency_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('consistency_comparison.pdf', bbox_inches='tight')
plt.show()