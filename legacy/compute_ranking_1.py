#!/usr/bin/env python3
"""
run_ranking_pipeline.py

Full pipeline:
1. Convert mixed gene IDs in *_DAE_Lin_importance.csv to official symbols (batch conversion).
2. For each dataset: ln(importance) -> Z-score normalization.
3. Cross-dataset average Z-score -> final ranking.
"""

import os
import sys
import glob
import re
import pandas as pd
import numpy as np
import mygene
from tqdm import tqdm

# ------------------------------------------------------------
# 1. 基因 ID 转换模块
# ------------------------------------------------------------
mg = mygene.MyGeneInfo()

def is_official_gene_symbol(s: str) -> bool:
    if not isinstance(s, str):
        return False
    s = s.strip()
    if re.match(r'^[A-Z0-9]{2,15}$', s) and not s.startswith(('ENS', 'NM', 'NR', 'XM','ASHGV','LOC')) and not s.endswith('_at'):
        return True
    return False

def batch_convert_ids(raw_ids_list):
    result = {}
    to_query = []
    for rid in raw_ids_list:
        if is_official_gene_symbol(rid):
            result[rid] = rid
        else:
            to_query.append(rid)
    if not to_query:
        return result

    cleaned_map = {}
    cleaned_set = set()
    for rid in to_query:
        cleaned = rid[:-3] if rid.endswith('_at') else rid
        cleaned_map[rid] = cleaned
        cleaned_set.add(cleaned)

    try:
        query_results = mg.querymany(
            list(cleaned_set),
            scopes='ensembl.gene,refseq,symbol,alias,affy.probeset,entrezgene,accession.uniprot,mirbase',
            fields='symbol',
            species='human',
            returnall=True,
            verbose=False
        )
    except Exception as e:
        print(f"Batch query failed: {e}")
        return result

    cleaned_to_symbol = {}
    for hit in query_results.get('out', []):
        q = hit.get('query')
        sym = hit.get('symbol')
        if q and sym:
            cleaned_to_symbol[q] = sym

    for rid in to_query:
        cleaned = cleaned_map[rid]
        result[rid] = cleaned_to_symbol.get(cleaned)
    return result

def convert_files(input_dir, output_dir):
    files = glob.glob(os.path.join(input_dir, "*_DAE_Lin_importance.csv"))
    if not files:
        print(f"No files found in {input_dir}")
        return []
    # 收集所有唯一原始 ID
    all_raw_ids = set()
    file_info = {}
    for f in files:
        df = pd.read_csv(f)
        gene_col = 'gene' if 'gene' in df.columns else (df.columns[0])
        ids = df[gene_col].astype(str).str.strip().tolist()
        all_raw_ids.update(ids)
        file_info[f] = gene_col
    print(f"Collected {len(all_raw_ids)} unique raw IDs from {len(files)} files.")
    # 批量转换
    conversion_map = batch_convert_ids(list(all_raw_ids))
    converted_files = []
    os.makedirs(output_dir, exist_ok=True)
    for f in tqdm(files, desc="Converting files"):
        df = pd.read_csv(f)
        gene_col = file_info[f]
        imp_col = df.columns[1]
        records = []
        for _, row in df.iterrows():
            rid = str(row[gene_col]).strip()
            if not rid or rid == 'nan':
                continue
            sym = conversion_map.get(rid)
            if sym is not None:
                records.append({'gene_symbol': sym, 'original_id': rid, 'importance': row[imp_col]})
        if records:
            df_out = pd.DataFrame(records)
            df_out = df_out.sort_values('importance', ascending=False)
            df_out = df_out.drop_duplicates(subset='gene_symbol', keep='first')
            out_name = os.path.basename(f).replace('.csv', '_converted.csv')
            out_path = os.path.join(output_dir, out_name)
            df_out.to_csv(out_path, index=False)
            converted_files.append(out_path)
            print(f"Saved {len(df_out)} unique symbols to {out_path}")
        else:
            print(f"No conversions for {os.path.basename(f)}")
    return converted_files

# ------------------------------------------------------------
# 2. 跨数据集排名模块
# ------------------------------------------------------------
def compute_ranking(input_dir, output_rank_file, top_k=None):
    all_files = glob.glob(os.path.join(input_dir, "*_converted.csv"))
    if not all_files:
        print("No converted files found.")
        return
    gene_z_scores = []
    for f in tqdm(all_files, desc="Processing datasets for ranking"):
        df = pd.read_csv(f)
        if 'gene_symbol' not in df.columns or 'importance' not in df.columns:
            continue
        
        # ----- 新增过滤：忽略以 ASHGV 或 LOC 开头的基因 -----
        mask = df['gene_symbol'].str.startswith(('ASHGV', 'LOC','NONHSAT','MIR'), na=False)
        if mask.any():
            df = df[~mask].copy()
        # -------------------------------------------------

        imp = df['importance'].values
        # 处理非正值
        if (imp <= 0).any():
            pos = imp[imp > 0]
            offset = pos.min() * 0.01 if len(pos) > 0 else 1e-6
            imp = imp + offset
        log_imp = np.log(imp)
        mean_log = log_imp.mean()
        std_log = log_imp.std()
        if std_log == 0:
            z = np.zeros_like(log_imp)
        else:
            z = (log_imp - mean_log) / std_log
        gene_z_scores.append(pd.Series(z, index=df['gene_symbol'].values))
    if not gene_z_scores:
        print("No valid data for ranking.")
        return
    df_z = pd.concat(gene_z_scores, axis=1)
    mean_z = df_z.mean(axis=1, skipna=True)
    mean_z_sorted = mean_z.sort_values(ascending=False)
    if top_k:
        mean_z_sorted = mean_z_sorted.head(top_k)
    result_df = pd.DataFrame({
        'gene': mean_z_sorted.index,
        'mean_Z_score': mean_z_sorted.values,
        'rank': range(1, len(mean_z_sorted)+1)
    })
    result_df.to_csv(output_rank_file, index=False)
    print(f"Saved final ranking ({len(result_df)} genes) to {output_rank_file}")

# ------------------------------------------------------------
# 3. 主流程
# ------------------------------------------------------------
def main():
    #if len(sys.argv) != 4:
    #    print("Usage: python run_ranking_pipeline.py <input_dir> <temp_converted_dir> <output_ranking.csv>")
    #    sys.exit(1)
    input_dir = "/home/hong/GAN/DAEvsVAE/Finish"
    temp_dir = "/home/hong/GAN/DAEvsVAE/AE_convert"
    out_file = "/home/hong/GAN/DAEvsVAE/AE_results_new.csv"
    # 第一步：转换 ID
    convert_files(input_dir, temp_dir)
    # 第二步：计算排名
    compute_ranking(temp_dir, out_file, top_k=None)

if __name__ == "__main__":
    main()