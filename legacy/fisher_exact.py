from scipy.stats import fisher_exact

# 构建2×2列联表
# 对于DAE-Lin:
#                GWAS   非GWAS  合计
# Top 500        5      495     500
# 非Top 500     1983   26892   28875
# 合计           1988   27387   29375

table_dae = [[5, 495], [1983, 26892]]
odds_dae, p_dae = fisher_exact(table_dae, alternative='two-sided')
print(f"DAE-Lin Fisher's exact p (two-sided): {p_dae:.4e}")

# 对于cVAE:
table_cvae = [[7, 493], [1981, 26894]]
odds_cvae, p_cvae = fisher_exact(table_cvae, alternative='two-sided')
print(f"cVAE Fisher's exact p (two-sided): {p_cvae:.4e}")