import pandas as pd
from scipy.stats import fisher_exact

# 文件路径
dae_ranking = "/home/hong/GAN/DAEvsVAE/DAE_results.csv"
ae_ranking = "/home/hong/GAN/DAEvsVAE/AE_results_new.csv"
ad_genes_file = "/home/hong/GAN/DAEvsVAE/hsa05010.csv"

def load_ranking(ranking_file):
    """读取排名文件，返回 DataFrame (gene, mean_Z_score, rank)，不设索引"""
    df = pd.read_csv(ranking_file)
    df['gene'] = df['gene'].str.upper().str.strip()
    df = df.drop_duplicates(subset='gene')
    return df[['gene', 'mean_Z_score', 'rank']]  # 保留 gene 列为普通列

# 加载数据
df_dae = load_ranking(dae_ranking)
df_ae = load_ranking(ae_ranking)

# 读取 AD 通路基因集
ad_genes = set(pd.read_csv(ad_genes_file)['gene'].str.upper().str.strip())

# 取 top N (例如 500)
top_k = 2000
dae_top_genes = set(df_dae.head(top_k)['gene'])
ae_top_genes = set(df_ae.head(top_k)['gene'])

# 重叠基因数
overlap_dae = len(dae_top_genes & ad_genes)
overlap_ae = len(ae_top_genes & ad_genes)

# 背景基因集 = 两个模型全部基因的并集（而非 top500 的并集）
all_genes = set(df_dae['gene']).union(set(df_ae['gene']))
bg_ad = len(all_genes & ad_genes)
bg_non_ad = len(all_genes) - bg_ad

# 列联表
table_dae = [
    [overlap_dae, top_k - overlap_dae],
    [bg_ad - overlap_dae, bg_non_ad - (top_k - overlap_dae)]
]
table_ae = [
    [overlap_ae, top_k - overlap_ae],
    [bg_ad - overlap_ae, bg_non_ad - (top_k - overlap_ae)]
]

# Fisher 精确检验（单侧，检验是否富集）
_, p_dae = fisher_exact(table_dae, alternative='greater')
_, p_ae = fisher_exact(table_ae, alternative='greater')

# 富集倍数 (observed/expected)
expected_ratio = bg_ad / len(all_genes)
fold_dae = (overlap_dae / top_k) / expected_ratio
fold_ae = (overlap_ae / top_k) / expected_ratio

print(f"Background total genes: {len(all_genes)}, AD genes: {bg_ad} ({expected_ratio:.2%})")
print(f"DAE-Lin Top {top_k}: overlap = {overlap_dae} ({overlap_dae/top_k:.2%}), fold enrichment = {fold_dae:.2f}, p = {p_dae:.4e}")
print(f"Autoencoder Top {top_k}: overlap = {overlap_ae} ({overlap_ae/top_k:.2%}), fold enrichment = {fold_ae:.2f}, p = {p_ae:.4e}")