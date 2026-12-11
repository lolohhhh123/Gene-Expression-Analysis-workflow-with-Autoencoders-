#!/usr/bin/env python3
"""
Usage:
    python id_to_symbol_converter.py

Input_path:/home/hong/GAN/original
Output_path:/home/hong/GAN/DAEvsVAE/o_convert_symbol
"""

import os
import re
import glob
import pandas as pd
import mygene

# ========== 配置 ==========
INPUT_DIR = "/home/hong/GAN/original"
OUTPUT_DIR = "/home/hong/GAN/DAEvsVAE/o_convert_symbol"

# 需要跳过的基因类型（不保留）
SKIP_GENE_TYPES = {
    'pseudogene', 'miRNA', 'snRNA', 'snoRNA', 'rRNA', 'lncRNA',
    'scRNA', 'sRP_RNA', 'telomerase_RNA', 'vault_RNA', 'Y_RNA',
    'misc_RNA', 'Mt_rRNA', 'Mt_tRNA'
}

# mygene 查询范围（支持多种 ID 类型）
SCOPES = 'symbol,alias,entrezgene,ensembl.gene,ensembl.transcript,affy,refseq,unigene'
FIELDS = 'symbol,type_of_gene'
SPECIES = 'human'

# 是否丢弃无法映射的基因（True 丢弃，False 保留原始 ID）
DROP_UNMAPPED = True

# ========== 核心函数 ==========
def clean_ensembl_id(gene_id: str) -> str:
    match = re.match(r'(ENS[GT]\d+(?:\.\d+)?)', gene_id, re.IGNORECASE)
    return match.group(1).upper() if match else None

def is_ensembl_id(gene_id: str) -> bool:
    return clean_ensembl_id(gene_id) is not None

def map_ids_to_symbols(gene_ids, mg):
    # 首先对 Ensembl ID 做简化（去除后缀）但保留查询时仍用原始ID，因为 mygene 可以自动处理版本号
    # 但我们的查询会处理所有
    results = mg.querymany(
        gene_ids,
        scopes=SCOPES,
        fields=FIELDS,
        species=SPECIES,
        returnall=True,
        verbose=False
    )

    id_to_symbol = {}
    id_to_type = {}

    for hit in results.get('out', []):
        query = hit.get('query')
        if not query:
            continue

        # 提取 symbol
        symbol = hit.get('symbol')
        if not symbol:
            # 有时 symbol 可能为 None，尝试从其他字段获取
            continue

        gene_type = hit.get('type_of_gene', 'unknown')

        # 跳过不感兴趣的类型
        if gene_type in SKIP_GENE_TYPES:
            continue

        id_to_symbol[query] = symbol
        id_to_type[query] = gene_type

    return id_to_symbol, id_to_type

def convert_file(file_path, output_dir, drop_unmapped=True):
    print(f"Processing: {os.path.basename(file_path)}")

    # ---------- 读取文件 ----------
    file_ext = os.path.splitext(file_path)[1].lower()
    if file_ext == '.csv':
        df = pd.read_csv(file_path, index_col=0)
    elif file_ext in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path, index_col=0)
    else:
        raise ValueError(f"Unsupported file format: {file_ext}")

    if df.empty:
        print(f"  Skipping: empty file.")
        return

    gene_ids = df.index.tolist()
    sample_names = df.columns.tolist()
    expression = df.values  # shape (n_genes, n_samples)

    # ---------- 映射 ----------
    mg = mygene.MyGeneInfo()
    id_to_symbol, id_to_type = map_ids_to_symbols(gene_ids, mg)

    # 确定保留的基因索引及其对应的 Symbol
    kept_indices = []
    kept_symbols = []
    kept_original = []  # 仅用于调试

    for i, gid in enumerate(gene_ids):
        symbol = id_to_symbol.get(gid)
        if symbol:
            kept_indices.append(i)
            kept_symbols.append(symbol)
            kept_original.append(gid)
        else:
            if not drop_unmapped:
                # 保留原始 ID，但标记为 unknown 类型（不过滤）
                # 但也要跳过已知的坏类型？我们这里选择保留所有未映射的（包括可能的坏类型）
                # 但如果原始 ID 本身就是 Symbol，可能不映射，我们允许保留
                kept_indices.append(i)
                kept_symbols.append(gid)  # 直接使用原始 ID
                kept_original.append(gid)

    if not kept_indices:
        print(f"  No genes retained after mapping. Skipping.")
        return

    # ---------- 构建过滤后的 DataFrame ----------
    filtered_expr = expression[kept_indices, :]  # (n_kept, n_samples)
    filtered_df = pd.DataFrame(
        filtered_expr,
        index=kept_symbols,
        columns=sample_names
    )

    # ---------- 按 Symbol 汇总（取均值） ----------
    # 注意：可能存在多个相同 Symbol，使用 groupby 取平均
    aggregated_df = filtered_df.groupby(level=0).mean()

    # ---------- 保存 ----------
    os.makedirs(output_dir, exist_ok=True)
    out_filename = os.path.basename(file_path).replace('.xlsx', '.csv').replace('.xls', '.csv')
    out_path = os.path.join(output_dir, out_filename)
    aggregated_df.to_csv(out_path, index=True, header=True)
    print(f"  Saved {len(aggregated_df)} genes, {len(sample_names)} samples to {out_filename}")

def main():
    # 支持 CSV 和 Excel
    files = []
    for ext in ['*.csv', '*.xlsx', '*.xls']:
        files.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

    if not files:
        print(f"No input files found in {INPUT_DIR}")
        return

    for file_path in files:
        try:
            convert_file(file_path, OUTPUT_DIR, drop_unmapped=DROP_UNMAPPED)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

if __name__ == "__main__":
    main()