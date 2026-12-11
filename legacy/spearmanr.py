import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
# File paths (modify as needed)
dae_ranking = "/home/hong/GAN/DAEvsVAE/DAE_results.csv"   # from DAE-Lin pipeline
ae_ranking = "/home/hong/GAN/DAEvsVAE/AE_results_new.csv"   # from AE pipeline
ktotal_file = "/home/hong/GAN/DAEvsVAE/ADNI_Full_Network_Connectivity_All_Genes.csv"   

def load_kTotal(kTotal_file):
    """Load kTotal table; assumes columns 'Gene' and 'kTotal'."""
    df = pd.read_csv(kTotal_file)
    df['Gene'] = df['Gene'].str.upper()
    df = df.drop_duplicates(subset='Gene')
    df['gene'] = df['Gene']
    return df.set_index('gene')['kTotal']

def load_ranking(ranking_file):
    """Load DAE-Lin final ranking CSV (gene, mean_Z_score, rank)."""
    df = pd.read_csv(ranking_file)
    df['gene'] = df['gene'].str.upper()
    df = df.drop_duplicates(subset='gene')
    return df.set_index('gene')[['mean_Z_score', 'rank']]

df_kTotal = load_kTotal(ktotal_file)
df_dae = load_ranking(dae_ranking)
df_ae = load_ranking(ae_ranking)
# 合并
merged_dae = df_dae.merge(df_kTotal, on='gene', how='inner')
merged_ae = df_ae.merge(df_kTotal, on='gene', how='inner')

corr_dae, p_dae = spearmanr(merged_dae['mean_Z_score'], merged_dae['kTotal'])
corr_ae, p_ae = spearmanr(merged_ae['mean_Z_score'], merged_ae['kTotal'])

print(f"DAE-Lin correlation: ρ = {corr_dae:.3f}, p = {p_dae:.4f}")
print(f"Autoencoder correlation: ρ = {corr_ae:.3f}, p = {p_ae:.4f}")

fig, axes = plt.subplots(1,2, figsize=(10,4))
axes[0].scatter(merged_ae['mean_Z_score'], merged_ae['kTotal'], alpha=0.5, s=5)
axes[0].set_title(f'Autoencoder (ρ={corr_ae:.3f})')
axes[0].set_xlabel('Mean Z-score'); axes[0].set_ylabel('kTotal')
axes[1].scatter(merged_dae['mean_Z_score'], merged_dae['kTotal'], alpha=0.5, s=5)
axes[1].set_title(f'DAE-Lin (ρ={corr_dae:.3f})')
axes[1].set_xlabel('Mean Z-score')
plt.tight_layout()
plt.savefig('kTotal_correlation_comparison.png', dpi=150)