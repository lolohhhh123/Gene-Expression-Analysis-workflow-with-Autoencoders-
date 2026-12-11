import matplotlib.pyplot as plt
import numpy as np

# ================= 数据 =================
topK = [100, 200, 500, 1000]

# RRA LODO 稳定性（Mean ± SD）
rra_lodo_mean = [0.789891312, 0.765089112, 0.796296748, 0.823108548]
rra_lodo_sd   = [0.163847889, 0.170042301, 0.148202215, 0.132468477]

# RRA vs DAE-Lin 最终排名的 Jaccard
rra_vs_dae = [0.005025126, 0.002506266, 0.002004008, 0.002506266]

# DAE-Lin 的 LODO Top-200 参考值
dae_lin_lodo_mean = 0.9627
dae_lin_lodo_sd   = 0.0299

# ================= 绘图 =================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ---- 子图 A：LODO 稳定性对比（Top-200） ----
ax1 = axes[0]
methods = ['DAE-Lin', 'RRA']
means = [dae_lin_lodo_mean, rra_lodo_mean[1]]  # Top-200 对应索引 1
sds   = [dae_lin_lodo_sd,   rra_lodo_sd[1]]
colors = ['#2E86AB', '#D64933']

bars = ax1.bar(methods, means, yerr=sds, capsize=8,
               color=colors, alpha=0.85, edgecolor='black', linewidth=1.2)
ax1.set_ylabel('LODO Jaccard (Top-200)', fontsize=12)
ax1.set_title('A. Leave-one-dataset-out stability', fontsize=13, fontweight='bold')
ax1.set_ylim(0, 1.15)
ax1.axhline(y=dae_lin_lodo_mean, color='#2E86AB', linestyle='--', linewidth=1, alpha=0.6)

for bar, mean, sd in zip(bars, means, sds):
    ax1.text(bar.get_x() + bar.get_width()/2, mean + sd + 0.03,
             f'{mean:.3f}±{sd:.3f}', ha='center', va='bottom', fontsize=10)

ax1.grid(axis='y', linestyle='--', alpha=0.3)
ax1.set_axisbelow(True)

# ---- 子图 B：RRA vs DAE-Lin 的 Jaccard 重叠 ----
ax2 = axes[1]
x = np.arange(len(topK))
width = 0.6
bars2 = ax2.bar(x, rra_vs_dae, width, color='#F18F01',
                alpha=0.85, edgecolor='black', linewidth=1.2)

ax2.set_xticks(x)
ax2.set_xticklabels([f'Top-{k}' for k in topK])
ax2.set_ylabel('Jaccard index', fontsize=12)
ax2.set_title('B. Overlap between RRA and DAE-Lin rankings', fontsize=13, fontweight='bold')
ax2.set_ylim(0, 0.01)  # 放大显示极低的重叠

for bar, val in zip(bars2, rra_vs_dae):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.0002,
             f'{val:.4f}', ha='center', va='bottom', fontsize=10)

ax2.grid(axis='y', linestyle='--', alpha=0.3)
ax2.set_axisbelow(True)

plt.tight_layout()
plt.savefig(r'B:\latest work\20241015-latest manuscript\20260710-BMC bioinformatics\important score\output\RRA_comparison.pdf', dpi=300, bbox_inches='tight')
plt.savefig(r'B:\latest work\20241015-latest manuscript\20260710-BMC bioinformatics\important score\output\RRA_comparison.png', dpi=300, bbox_inches='tight')
plt.show()