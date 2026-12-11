import matplotlib.pyplot as plt
import numpy as np

# Table 4 数据
methods = ['DAE-Lin', 'cVAE', 'LASSO', 'Elastic Net', 'Sparse PCA', 'PCA+Logit']
top_k = [100, 200, 500, 1000, 2000]
jaccard = {
    'DAE-Lin': [0.0197, 0.0456, 0.0684, 0.0752, 0.0878],
    'cVAE': [0.0191, 0.0324, 0.0414, 0.0484, 0.0616],
    'LASSO': [0.0127, 0.0175, 0.0249, 0.0377, 0.0521],
    'Elastic Net': [0.0184, 0.0196, 0.0233, 0.0314, 0.0434],
    'Sparse PCA': [0.0026, 0.0041, 0.0073, 0.0114, 0.017],
    'PCA+Logit': [0.0025, 0.005, 0.0077, 0.0114, 0.0167]
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Panel A: 柱状图
colors = ['#d62728', '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b']
x = np.arange(len(top_k))
width = 0.12
for i, method in enumerate(methods):
    ax1.bar(x + i*width, jaccard[method], width, label=method, color=colors[i])
ax1.set_xlabel('Top-K Genes')
ax1.set_ylabel('Jaccard Index')
ax1.set_xticks(x + width*2.5)
ax1.set_xticklabels(top_k)
ax1.legend()
ax1.set_title('A: Cross-dataset ranking consistency')

# Panel B: LODO 箱线图
lodo_data = {
    'DAE-Lin': [0.9627],
    'cVAE': [0.9125],
    'Elastic Net': [0.8922],
    'LASSO': [0.891],
    'Sparse PCA': [0.9375],
    'PCA+Logit': [0.8939]
}
lodo_std = [0.0299, 0.0387, 0.1085, 0.1011, 0.2111, 0.1937]
ax2.bar(methods, [lodo_data[m][0] for m in methods], yerr=lodo_std, 
        color=colors, capsize=5)
ax2.set_ylabel('LODO Jaccard (Top 200)')
ax2.set_title('B: Leave-one-dataset-out stability')
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('Figure1.png', dpi=300, bbox_inches='tight')