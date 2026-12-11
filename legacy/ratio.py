import pandas as pd
import numpy as np
from scipy.stats import wilcoxon
import os

# ==================== 配置路径 ====================
localpath = "/home/hong/GAN/DAEvsVAE"   # 请修改为实际路径
ae_file = os.path.join(localpath, "AE_results_new.csv")
dae_file = os.path.join(localpath, "DAE_results.csv")
ad_gene_file = os.path.join(localpath, "genelist.csv")
output_file = os.path.join(localpath, "enrichment_results.csv")

TOP_N = 5000   # 取排名前 2000 的基因

# ==================== 读取 AD 基因集 ====================
def load_ad_genes(filepath):
    df = pd.read_csv(filepath)
    # 假设基因名列名为 'gene' 或第一列即为基因名
    if 'gene' in df.columns:
        gene_col = 'gene'
    else:
        gene_col = df.columns[0]
    ad_set = set(df[gene_col].dropna().astype(str).str.upper())
    print(f"AD 基因集大小: {len(ad_set)}")
    return ad_set

# ==================== 读取模型结果，提取 top N 基因 ====================
def load_top_genes(filepath, top_n):
    df = pd.read_csv(filepath)
    # 检查必需的列
    required_cols = ['gene', 'rank']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"{filepath} 缺少 '{required_cols}' 中的列，实际列: {df.columns.tolist()}")
    # 按 rank 升序排序，确保取前 top_n（rank 越小越重要）
    df_sorted = df.sort_values('rank') #.head(top_n)
    genes = set(df_sorted['gene'].astype(str).str.upper())
    print(f"从 {os.path.basename(filepath)} 读取到 {len(genes)} 个基因")
    return genes

# ==================== 计算富集比率 ====================
def enrichment_ratio(gene_set, ad_set):
    if len(gene_set) == 0:
        return 0.0
    inter = len(gene_set.intersection(ad_set))
    return inter / len(gene_set)

# ==================== 主程序 ====================
def main():
    # 1. 加载 AD 基因集
    ad_genes = load_ad_genes(ad_gene_file)
    
    # 2. 加载两个模型的 top 基因
    auto_genes = load_top_genes(ae_file, TOP_N)
    dae_genes = load_top_genes(dae_file, TOP_N)
    
    # 3. 计算富集比率
    ratio_auto = enrichment_ratio(auto_genes, ad_genes)
    ratio_dae = enrichment_ratio(dae_genes, ad_genes)
    
    print(f"Autoencoder (AE) 富集比率: {ratio_auto:.4f}")
    print(f"DAE-Lin 富集比率: {ratio_dae:.4f}")
    
    # 4. 配对检验（目前只有一个数据对，无法进行 Wilcoxon）
    #    如果有多个数据集（即每个模型有多个结果文件），可修改此处为循环读取
    ratios_auto = [ratio_auto]
    ratios_dae = [ratio_dae]
    
    if len(ratios_auto) < 2:
        print("\n警告：仅有一对数据，无法进行 Wilcoxon 符号秩检验。")
        p_value = None
        test_performed = False
    else:
        try:
            stat, p_value = wilcoxon(ratios_auto, ratios_dae, alternative='less')
            test_performed = True
            print(f"\nWilcoxon 配对检验 (单侧: DAE 富集比率 > AE): p = {p_value:.4f}")
        except Exception as e:
            print(f"\n检验失败: {e}")
            p_value = None
            test_performed = False
    
    # 5. 保存结果
    result_df = pd.DataFrame({
        "Model": ["AE", "DAE"],
        #"TopN": [TOP_N, TOP_N],
        "Enrichment_Ratio": [ratio_auto, ratio_dae],
        "Intersection_Size": [len(auto_genes.intersection(ad_genes)), 
                              len(dae_genes.intersection(ad_genes))],
        "AD_Genes_Total": [len(ad_genes), len(ad_genes)]
    })
    
    # 如果进行了检验，附加检验结果
    if test_performed:
        result_df.attrs["wilcoxon_p_value"] = p_value
        # 将 p 值单独保存到一行元数据或单独文件
        meta_df = pd.DataFrame({"Test": ["Wilcoxon_signed_rank"], 
                                "Alternative": ["less (DAE > AE)"],
                                "p_value": [p_value]})
        meta_df.to_csv(os.path.join(localpath, "wilcoxon_result.csv"), index=False)
    
    result_df.to_csv(output_file, index=False)
    print(f"\n结果已保存至: {output_file}")
    
    # 输出简要结论
    if ratio_dae > ratio_auto:
        print("结论: DAE-Lin 模型的富集比率高于 AE 模型。")
    else:
        print("结论: AE 模型的富集比率不低于 DAE-Lin 模型。")

if __name__ == "__main__":
    main()