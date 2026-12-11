# utils.py
import os
import glob
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import spearmanr
from tqdm import tqdm

def load_and_preprocess(file_path, normalize=True):
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, index_col=0)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path, index_col=0)
    else:
        raise ValueError("Unsupported file format")

    # 将索引转换为字符串，填充 NaN
    df.index = df.index.astype(str).fillna('unknown')

    # 方向判断
    if df.shape[0] > df.shape[1] * 2:
        df = df.T
        print(f"Transposed: now {df.shape[0]} samples, {df.shape[1]} genes")
    else:
        print(f"Samples as rows: {df.shape[0]} samples, {df.shape[1]} genes")

    # 清理
    df = df.dropna(axis=0, how='any')
    df = df.dropna(axis=1, how='any')
    df = df.fillna(0)

    # 处理重复基因名
    if df.columns.duplicated().any():
        df = df.T.groupby(level=0).mean().T
        print(f"Duplicated gene names merged. New shape: {df.shape}")

    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("Empty after preprocessing")

    gene_names = df.columns.tolist()
    labels = []
    for name in df.index:
        name_low = str(name).lower()
        if 'control' in name_low or 'ctrl' in name_low:
            labels.append(0)
        elif 'ad' in name_low or 'alzheimer' in name_low:
            labels.append(1)
        else:
            labels.append(0)   # 默认为 Control
    labels = np.array(labels, dtype=np.float32)
    data = df.values.astype(np.float32)

    if normalize:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        data = scaler.fit_transform(data)

    return data, labels, gene_names

def cross_dataset_consistency(imp_dir, pattern="*_importance.csv", top_k_list=[100,200,500,1000,2000,5000]):
    files = glob.glob(os.path.join(imp_dir, pattern))
    if len(files) < 2:
        return {}
    results = {}
    for top_k in top_k_list:
        top_sets = []
        for f in files:
            df = pd.read_csv(f)
            gene_col = df.columns[0]
            imp_col = df.columns[1]
            df_sorted = df.sort_values(by=imp_col, ascending=False)
            top_genes = set(df_sorted.head(top_k)[gene_col].tolist())
            top_sets.append(top_genes)
        jaccards = []
        for (s1, s2) in combinations(top_sets, 2):
            inter = len(s1 & s2)
            union = len(s1 | s2)
            if union > 0:
                jaccards.append(inter / union)
        results[top_k] = np.mean(jaccards) if jaccards else 0.0
    return results

def correlation_with_ktotal(ranking_file, ktotal_file):
    rank_df = pd.read_csv(ranking_file)
    kt_df = pd.read_csv(ktotal_file)
    rank_df['gene'] = rank_df['gene'].str.upper()
    kt_df['Gene'] = kt_df['Gene'].str.upper()
    merged = pd.merge(rank_df, kt_df[['Gene', 'kTotal']], left_on='gene', right_on='Gene', how='inner')
    if len(merged) == 0:
        return np.nan, np.nan
    rho, p = spearmanr(merged['mean_Z_score'], merged['kTotal'])
    return rho, p

def aggregate_rankings(imp_dir, output_dir, pattern="*_importance.csv", method_name="benchmark"):
    imp_files = glob.glob(os.path.join(imp_dir, pattern))
    all_imp = {}
    for f in imp_files:
        df = pd.read_csv(f)
        gene_col = df.columns[0]
        imp_col = df.columns[1]
        base = os.path.splitext(os.path.basename(f))[0]
        all_imp[base] = df.set_index(gene_col)[imp_col]
    if len(all_imp) < 2:
        print("Not enough datasets for cross-dataset ranking")
        return None
    imp_df = pd.DataFrame(all_imp).fillna(0)
    imp_log = np.log1p(imp_df)
    z_scores = (imp_log - imp_log.mean()) / imp_log.std(ddof=0)
    z_scores = z_scores.fillna(0)
    final_score = z_scores.mean(axis=1)
    final_rank = final_score.sort_values(ascending=False)
    final_df = pd.DataFrame({
        'gene': final_rank.index,
        'mean_Z_score': final_rank.values,
        'rank': range(1, len(final_rank)+1)
    })
    out_path = os.path.join(output_dir, f"final_cross_dataset_ranking_{method_name}.csv")
    final_df.to_csv(out_path, index=False)
    print(f"Cross-dataset ranking saved to {out_path}")
    return final_df