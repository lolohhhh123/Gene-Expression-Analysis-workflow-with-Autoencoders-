import os
import glob
import pandas as pd
import numpy as np
from itertools import combinations
from tqdm import tqdm

def load_top_genes(file_path, top_k=200):
    """读取重要性文件，返回 top_k 基因的 set"""
    df = pd.read_csv(file_path)
    # 根据列名识别基因列和重要性列
    if 'gene' in df.columns:
        gene_col = 'gene'
    elif 'gene_names' in df.columns:
        gene_col = 'gene_names'
    elif 'gene_symbol' in df.columns:
        gene_col = 'gene_symbol'
    else:
        gene_col = df.columns[0]  # 假设第一列是基因
    # 重要性列通常为第二列
#    if 'importance' in df.columns:
#        imp_col = df.columns['importance']
#    else:
    imp_col = df.columns[2]
    df_sorted = df.sort_values(by=imp_col, ascending=False)
    return set(df_sorted.head(top_k)[gene_col])

def cross_dataset_consistency(file_list, top_k=200):
    """计算所有数据集两两之间的 Jaccard 相似度，返回平均值"""
    jaccards = []
    for (f1, f2) in tqdm(list(combinations(file_list, 2)), desc=f"Top {top_k}"):
        set1 = load_top_genes(f1, top_k)
        set2 = load_top_genes(f2, top_k)
        jacc = len(set1 & set2) / len(set1 | set2)
        jaccards.append(jacc)
    return np.mean(jaccards)

# 请替换为实际路径
dae_dir = "/home/hong/GAN/DAEvsVAE/DAE_convert"
ae_dir = "/home/hong/GAN/DAEvsVAE/AE_convert_1"

dae_files = glob.glob(os.path.join(dae_dir, "*_DAE_Lin_importance_converted.csv"))
ae_files = glob.glob(os.path.join(ae_dir, "*_characteristis_converted.csv"))

for top_k in [100, 200, 500,1000,2000,5000]:
    dae_cons = cross_dataset_consistency(dae_files, top_k)
    ae_cons = cross_dataset_consistency(ae_files, top_k)
    print(f"Top {top_k}: DAE-Lin consistency = {dae_cons:.3f}, Autoencoder = {ae_cons:.3f}")