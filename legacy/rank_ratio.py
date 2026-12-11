import pandas as pd
import numpy as np
import os

# ==================== 配置路径 ====================
localpath = "/home/hong/GAN/DAEvsVAE"   # 请修改为实际路径
ae_file = os.path.join(localpath, "AE_results_new.csv")
dae_file = os.path.join(localpath, "DAE_results.csv")
ad_gene_file = os.path.join(localpath, "genelist.csv")
output_file = os.path.join(localpath, "rank_comparison.csv")

# ==================== 读取 AD 基因集（验证基因集）====================
def load_validated_genes(filepath):
    df = pd.read_csv(filepath)
    # 假设基因名列名为 'gene' 或第一列即为基因名
    if 'gene' in df.columns:
        gene_col = 'gene'
    else:
        gene_col = df.columns[0]
    genes = set(df[gene_col].dropna().astype(str).str.upper())
    print(f"验证基因集大小: {len(genes)}")
    return genes

# ==================== 读取模型排名 ====================
def load_rank_dict(filepath):
    """返回字典 {gene: rank}，rank 数值越小表示越重要"""
    df = pd.read_csv(filepath)
    required_cols = ['gene', 'rank']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"{filepath} 缺少 '{required_cols}' 中的列，实际列: {df.columns.tolist()}")
    # 确保 rank 列是数值
    df['rank'] = pd.to_numeric(df['rank'], errors='coerce')
    df = df.dropna(subset=['gene', 'rank'])
    df['gene'] = df['gene'].astype(str).str.upper()
    rank_dict = dict(zip(df['gene'], df['rank']))
    print(f"从 {os.path.basename(filepath)} 读取到 {len(rank_dict)} 个基因的排名")
    return rank_dict

# ==================== 主程序 ====================
def main():
    # 1. 加载验证基因集 (AD 相关基因)
    validated_genes = load_validated_genes(ad_gene_file)
    
    # 2. 加载两个模型的排名字典
    auto_rank = load_rank_dict(ae_file)   # AE 模型
    dae_rank = load_rank_dict(dae_file)   # DAE 模型
    
    # 3. 遍历验证基因，提取排名
    records = []
    ranks_auto = []
    ranks_dae = []
    
    for gene in validated_genes:
        auto_r = auto_rank.get(gene, np.nan)
        dae_r = dae_rank.get(gene, np.nan)
        records.append({
            'gene': gene,
            'AE_rank': auto_r,
            'DAE_rank': dae_r
        })
        if not np.isnan(auto_r):
            ranks_auto.append(auto_r)
        if not np.isnan(dae_r):
            ranks_dae.append(dae_r)
    
    # 4. 计算统计量
    mean_auto = np.mean(ranks_auto) if ranks_auto else np.nan
    mean_dae = np.mean(ranks_dae) if ranks_dae else np.nan
    median_auto = np.median(ranks_auto) if ranks_auto else np.nan
    median_dae = np.median(ranks_dae) if ranks_dae else np.nan
    count_auto = len(ranks_auto)
    count_dae = len(ranks_dae)
    
    print("\n=== 排名统计 ===")
    print(f"AE 模型: 平均排名 = {mean_auto:.2f}, 中位数排名 = {median_auto:.2f}, 包含基因数 = {count_auto}")
    print(f"DAE 模型: 平均排名 = {mean_dae:.2f}, 中位数排名 = {median_dae:.2f}, 包含基因数 = {count_dae}")
    
    if mean_auto < mean_dae:
        print("结论: AE 模型的验证基因平均排名更靠前（更小），表现优于 DAE 模型。")
    elif mean_auto > mean_dae:
        print("结论: DAE 模型的验证基因平均排名更靠前（更小），表现优于 AE 模型。")
    else:
        print("结论: 两模型平均排名相同。")
    
    # 5. 保存详细结果
    df_results = pd.DataFrame(records)
    # 添加统计摘要作为附加行（可选）
    summary = pd.DataFrame([
        {'gene': '=== SUMMARY ===', 'AE_rank': f'Mean={mean_auto:.2f}', 'DAE_rank': f'Mean={mean_dae:.2f}'},
        {'gene': '', 'AE_rank': f'Median={median_auto:.2f}', 'DAE_rank': f'Median={median_dae:.2f}'},
        {'gene': '', 'AE_rank': f'Count={count_auto}', 'DAE_rank': f'Count={count_dae}'}
    ])
    df_final = pd.concat([df_results, summary], ignore_index=True)
    df_final.to_csv(output_file, index=False)
    print(f"\n结果已保存至: {output_file}")
    
    # 额外保存仅含统计信息的文件
    stats_df = pd.DataFrame({
        'Model': ['AE', 'DAE'],
        'Mean_Rank': [mean_auto, mean_dae],
        'Median_Rank': [median_auto, median_dae],
        'Genes_Found': [count_auto, count_dae]
    })
    stats_file = os.path.join(localpath, "rank_statistics.csv")
    stats_df.to_csv(stats_file, index=False)
    print(f"统计摘要已保存至: {stats_file}")

if __name__ == "__main__":
    main()