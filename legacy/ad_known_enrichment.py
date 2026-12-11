import pandas as pd
from scipy.stats import hypergeom, fisher_exact
import numpy as np
def clean_gwas_genes(gene_symbol_series):
    cleaned = []
    for g in gene_symbol_series.dropna():
        g = g.strip()
        # 排除特征
        if g.startswith(('LINC', 'RN7SL', 'RP', 'GS1-', 'METTL21E', 'CICP')):
            continue
        if '-' in g or g.endswith('P') or (g[-1].isdigit() and 'P' in g):
            continue
        if len(g) < 3:
            continue
        cleaned.append(g)
    return set(cleaned)
# 1. 读取 DAE-Lin 全局排名（假设有两列：gene, importance，按 importance 降序）
rank_df = pd.read_csv(r"B:\latest work\20241015-latest manuscript\20260525-bioinformatics\supplemental list\S10 DAE-Lin_results.csv")  # 根据实际文件名修改
# 提取 Top-1000 基因
top_k = 1000
top_genes = set(rank_df.head(top_k)['gene'].tolist())

# 2. 读取已知 AD 基因列表（Open Targets）
ad_df = pd.read_csv(r"B:\latest work\20241015-latest manuscript\20260525-bioinformatics\overlap\Open_target_AD.csv")  # 请确认文件路径
ad_genes = set(ad_df['gene'].dropna().unique().tolist())  # 根据列名修改
#ad_genes = clean_gwas_genes(ad_df['gene'])
#ad_genes = set(["APP","APOE","SORL1","ADAM10","ACE","APH1B","CR1","CD33","GRN","EPHA1","TREM2","ABCA7","CLU","BIN1","PLCG2","NCK2","MS4A6A","PICALM","CD2AP","CASS4","CTSB"])
# 3. 背景基因集：所有被测量过的基因（从你的 rnk 文件或所有数据集中提取）
# 这里简单使用排名文件中的所有基因（约 2 万个）
background_genes = set(rank_df['gene'].tolist())

# 4. 计算重叠
overlap = top_genes & ad_genes
print(f"Overlap in Top-{top_k}: {len(overlap)} genes")
print(list(overlap)[:10])  # 打印前10个

# 5. 超几何检验
# 参数：
#   N = 背景基因总数
#   K = 已知 AD 基因总数
#   n = Top-K 基因总数
#   k = 重叠数
N = len(background_genes)
K = len(ad_genes & background_genes)  # 只考虑背景中存在的已知 AD 基因
n = top_k
k = len(overlap)

p_value = hypergeom.sf(k-1, N, K, n)  # 单侧检验，P(X >= k)
fold_enrichment = (k / n) / (K / N)

# 也可以用 Fisher 精确检验（2x2 列联表）
# 构建列联表
a = k
b = K - a
c = n - a
d = N - a - b - c
_, p_fisher = fisher_exact([[a, b], [c, d]], alternative='greater')

print("\n=== Enrichment Results ===")
print(f"Background genes (N)      : {N}")
print(f"Known AD genes in BG (K)  : {K}")
print(f"Top-{top_k} genes (n)      : {n}")
print(f"Overlap (k)               : {k}")
print(f"Fold enrichment           : {fold_enrichment:.2f}")
print(f"Hypergeometric p-value    : {p_value:.2e}")
print(f"Fisher exact p-value      : {p_fisher:.2e}")

# 保存结果
result = pd.DataFrame([{
    'Top_K': top_k,
    'Overlap': k,
    'Fold_enrichment': fold_enrichment,
    'P_value_hypergeom': p_value,
    'P_value_fisher': p_fisher
}])
result.to_csv(r"B:\latest work\20241015-latest manuscript\20260525-bioinformatics\overlap\ad_opt_top1000.csv", index=False)
print("\nResults saved to ad_enrichment_top200.csv")