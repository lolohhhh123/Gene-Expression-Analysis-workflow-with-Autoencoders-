import pandas as pd
from scipy.stats import fisher_exact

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

# 假设您已将KEGG通路基因集整理成CSV文件，例如 'kegg_ad_genes.csv'，包含两列：'gene', 'species'
ad_genes = set(pd.read_csv('/home/hong/GAN/DAEvsVAE/hsa05010.csv')['gene'])

# 假设您有DAE-Lin和Autoencoder的最终排名DataFrame，列: 'gene', 'mean_Z_score', 'rank'
dae = set(df_dae.head(500)['gene'])
ae = set(df_ae.head(500)['gene'])

# 计算重叠基因数
overlap_dae = len(dae.intersection(ad_genes))
overlap_ae = len(ae.intersection(ad_genes))

# 使用Fisher精确检验评估富集显著性
# 背景基因集 = 两个模型最终排名中所有基因的并集
background_genes = set(dae['gene']).union(set(ae['gene']))
bg_ad = len(background_genes.intersection(ad_genes))
bg_non_ad = len(background_genes) - bg_ad

# 构建2x2列联表
table_dae = [[overlap_dae, 100 - overlap_dae], [bg_ad - overlap_dae, bg_non_ad - (100 - overlap_dae)]]
table_ae = [[overlap_ae, 100 - overlap_ae], [bg_ad - overlap_ae, bg_non_ad - (100 - overlap_ae)]]

# 计算p值和比值比(odds ratio)
_, p_dae = fisher_exact(table_dae, alternative='greater')
_, p_ae = fisher_exact(table_ae, alternative='greater')

print(f"DAE-Lin: Overlap = {overlap_dae}/100, Fold enrichment = {overlap_dae / (bg_ad/len(background_genes)*100):.2f}, Fisher's exact p = {p_dae:.4f}")
print(f"Autoencoder: Overlap = {overlap_ae}/100, Fold enrichment = {overlap_ae / (bg_ad/len(background_genes)*100):.2f}, Fisher's exact p = {p_ae:.4f}")