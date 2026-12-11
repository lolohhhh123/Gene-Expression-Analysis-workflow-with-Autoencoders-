import pandas as pd
import numpy as np
from scipy.stats import permutation_test
dae_ranking = "/home/hong/GAN/DAEvsVAE/DAE_results.csv"
ae_ranking = "/home/hong/GAN/DAEvsVAE/AE_results_new.csv"
ktotal_file = "/home/hong/GAN/DAEvsVAE/ADNI_Full_Network_Connectivity_All_Genes.csv"  
df_dae = pd.read_csv(dae_ranking)  # 应包含 'gene' 列，且已按 'mean_Z_score' 降序排列
df_ae = pd.read_csv(ae_ranking)
def mean_kTotal_top_k(ranking_df, kTotal_series, top_k=200):
    top_genes = ranking_df.head(top_k)['gene']
    return kTotal_series[top_genes].mean()

# 加载 kTotal 数据（假设 'gene', 'kTotal' 列）
kTotal_df = pd.read_csv(ktotal_file)
kTotal = kTotal_df.set_index('Gene')['kTotal']

# 只保留在kTotal中出现的基因
df_dae_sub = df_dae[df_dae['gene'].isin(kTotal.index)]
df_ae_sub = df_ae[df_ae['gene'].isin(kTotal.index)]

# 观察值
obs_dae = mean_kTotal_top_k(df_dae_sub, kTotal, top_k=200)
obs_ae = mean_kTotal_top_k(df_ae_sub, kTotal, top_k=200)

# 置换检验函数
def perm_func(ranking_df, kTotal, top_k=200):
    random_genes = np.random.choice(kTotal.index, size=top_k, replace=False)
    return kTotal[random_genes].mean()

# 对DAE-Lin检验
perm_dae = permutation_test(
    (df_dae_sub, kTotal), 
    lambda x: mean_kTotal_top_k(x[0], x[1], top_k=200),
    n_resamples=5000,
    alternative='greater'
)

# 对Autoencoder检验
perm_ae = permutation_test(
    (df_ae_sub, kTotal),
    lambda x: mean_kTotal_top_k(x[0], x[1], top_k=200),
    n_resamples=5000,
    alternative='greater'
)

print(f"DAE-Lin: observed mean kTotal = {obs_dae:.3f}, p = {perm_dae.pvalue:.4f}")
print(f"Autoencoder: observed mean kTotal = {obs_ae:.3f}, p = {perm_ae.pvalue:.4f}")