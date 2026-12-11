import pandas as pd
import numpy as np
from sklearn.utils import resample
from scipy.stats import wilcoxon
dae_ranking = "/home/hong/GAN/DAEvsVAE/DAE_results.csv"
ae_ranking = "/home/hong/GAN/DAEvsVAE/AE_results_new.csv"
def bootstrap_stability(ranking_df, n_bootstrap=50, top_k=200):
    """
    ranking_df: DataFrame with columns 'gene', 'rank' (or 'mean_Z_score')
    Returns mean Jaccard similarity of top-k genes across bootstrap resamples
    """
    original_top = set(ranking_df.head(top_k)['gene'])
    jaccards = []
    for _ in range(n_bootstrap):
        # Bootstrap重采样排名列表（有放回）
        boot_indices = np.random.choice(len(ranking_df), size=len(ranking_df), replace=True)
        boot_df = ranking_df.iloc[boot_indices].drop_duplicates(subset='gene').head(top_k)
        boot_top = set(boot_df['gene'])
        jacc = len(original_top & boot_top) / len(original_top | boot_top)
        jaccards.append(jacc)
    return np.mean(jaccards)

# 加载数据
df_dae = pd.read_csv(dae_ranking)  # 应包含 'gene' 列，且已按 'mean_Z_score' 降序排列
df_ae = pd.read_csv(ae_ranking)

# 确保按排名排序（如果已有序，跳过）
if 'mean_Z_score' in df_dae.columns:
    df_dae = df_dae.sort_values('mean_Z_score', ascending=False)
if 'mean_Z_score' in df_ae.columns:
    df_ae = df_ae.sort_values('mean_Z_score', ascending=False)

# 计算稳定性
stability_dae = bootstrap_stability(df_dae, n_bootstrap=50, top_k=200)
stability_ae = bootstrap_stability(df_ae, n_bootstrap=50, top_k=200)

print(f"DAE-Lin stability (Jaccard): {stability_dae:.3f}")
print(f"Autoencoder stability (Jaccard): {stability_ae:.3f}")