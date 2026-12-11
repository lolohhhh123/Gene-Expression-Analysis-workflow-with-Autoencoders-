#!/usr/bin/env python3
"""
convert_gene_ids_fast.py

Batch convert mixed gene IDs in DAE-Lin output CSV files to official gene symbols.
- Uses mygene.querymany for bulk conversion (single network call).
- Handles standard gene symbols locally without query.
- Drops conversion failures.
- Keeps highest importance per unique gene symbol per dataset.
"""

import os
import sys
import glob
import re
import pandas as pd
import mygene
from tqdm import tqdm

# ------------------------------------------------------------
# 初始化 mygene 查询器
# ------------------------------------------------------------
mg = mygene.MyGeneInfo()

# ------------------------------------------------------------
# 判断是否为标准基因符号（不进行网络查询）
# ------------------------------------------------------------
def is_official_gene_symbol(s: str) -> bool:
    """Heuristic: typical gene symbols are uppercase alphanumeric, 2-15 chars,
       not starting with ENS/NM/NR/XM, not ending with _at."""
    if not isinstance(s, str):
        return False
    s = s.strip()
    if re.match(r'^[A-Z0-9]{2,15}$', s) and not s.startswith(('ENS', 'NM', 'NR', 'XM')) and not s.endswith('_at'):
        return True
    return False

# ------------------------------------------------------------
# 批量转换：给定一组原始ID，返回字典 {raw_id: symbol (or None)}
# ------------------------------------------------------------
def batch_convert_ids(raw_ids_list):
    """
    raw_ids_list: list of strings (unique raw IDs)
    Returns a dictionary mapping each raw_id to official symbol (or None if conversion fails).
    """
    result = {}

    # 1. 分离已经是标准符号的ID
    to_query = []
    for rid in raw_ids_list:
        if is_official_gene_symbol(rid):
            result[rid] = rid
        else:
            to_query.append(rid)

    if not to_query:
        return result

    # 2. 准备查询：去除 _at 后缀（如果有）
    cleaned_map = {}
    cleaned_set = set()
    for rid in to_query:
        cleaned = rid[:-3] if rid.endswith('_at') else rid
        cleaned_map[rid] = cleaned
        cleaned_set.add(cleaned)

    # 3. 批量查询（mygene.querymany 自动分批，一次调用）
    try:
        query_results = mg.querymany(
            list(cleaned_set),
            scopes='ensembl.gene,refseq,symbol,alias,affy.probeset',
            fields='symbol',
            species='human',
            returnall=True,
            verbose=False
        )
    except Exception as e:
        print(f"Batch query failed: {e}")
        # 降级：逐个查询（一般不会执行到这里）
        for rid in to_query:
            symbol = query_single(rid)
            result[rid] = symbol
        return result

    # 4. 构建 cleaned -> symbol 映射
    cleaned_to_symbol = {}
    for hit in query_results.get('out', []):
        q = hit.get('query')
        sym = hit.get('symbol')
        if q and sym:
            cleaned_to_symbol[q] = sym

    # 5. 映射回原始 ID
    for rid in to_query:
        cleaned = cleaned_map[rid]
        symbol = cleaned_to_symbol.get(cleaned)
        result[rid] = symbol

    return result

def query_single(rid):
    """Fallback single query (rarely used)"""
    try:
        res = mg.querymany([rid], scopes='ensembl.gene,refseq,symbol,alias,affy.probeset',
                           fields='symbol', species='human', verbose=False)
        for hit in res.get('out', []):
            if hit.get('query') == rid and hit.get('symbol'):
                return hit['symbol']
    except Exception:
        pass
    return None

# ------------------------------------------------------------
# 处理单个文件：使用预先计算好的转换字典
# ------------------------------------------------------------
def process_file_with_conversion_map(file_path, conversion_map, output_dir):
    df = pd.read_csv(file_path)
    # 确定基因列
    if 'gene' in df.columns:
        gene_col = 'gene'
    elif 'gene_names' in df.columns:
        gene_col = 'gene_names'
    else:
        gene_col = df.columns[0]
    imp_col = df.columns[1]

    records = []
    for _, row in df.iterrows():
        rid = str(row[gene_col]).strip()
        if not rid or rid == 'nan':
            continue
        imp = row[imp_col]
        sym = conversion_map.get(rid)
        if sym is not None:
            records.append({'gene_symbol': sym, 'original_id': rid, 'importance': imp})

    if not records:
        print(f"No conversions for {os.path.basename(file_path)}")
        return

    df_out = pd.DataFrame(records)
    # 按重要性降序排序，然后去重（保留每个基因符号的最高重要性）
    df_out = df_out.sort_values('importance', ascending=False)
    df_out = df_out.drop_duplicates(subset='gene_symbol', keep='first')

    os.makedirs(output_dir, exist_ok=True)
    out_name = os.path.basename(file_path).replace('.csv', '_converted.csv')
    out_path = os.path.join(output_dir, out_name)
    df_out.to_csv(out_path, index=False)
    print(f"Saved {len(df_out)} unique symbols to {out_path}")

# ------------------------------------------------------------
# 主函数：批量处理所有文件
# ------------------------------------------------------------
def batch_convert_all(input_dir, output_dir):
    files = glob.glob(os.path.join(input_dir, "*_DAE_Lin_importance.csv"))
    if not files:
        print(f"No files found in {input_dir}")
        return

    # 第一步：收集所有文件中所有原始ID（去重）
    all_raw_ids = set()
    file_data = {}  # 可选，用于后续处理，但这里直接读取文件
    for f in files:
        df = pd.read_csv(f)
        if 'gene' in df.columns:
            gene_col = 'gene'
        elif 'gene_names' in df.columns:
            gene_col = 'gene_names'
        else:
            gene_col = df.columns[0]
        ids = df[gene_col].astype(str).str.strip().tolist()
        all_raw_ids.update(ids)
        # 存储文件路径和基因列名，以便后续使用
        file_data[f] = gene_col

    print(f"Collected {len(all_raw_ids)} unique raw IDs from {len(files)} files.")

    # 第二步：批量转换所有唯一ID
    print("Batch converting IDs ...")
    conversion_map = batch_convert_ids(list(all_raw_ids))
    converted_count = sum(1 for v in conversion_map.values() if v is not None)
    print(f"Converted {converted_count}/{len(all_raw_ids)} IDs.")

    # 第三步：逐个文件应用转换并保存
    for f in tqdm(files, desc="Processing files"):
        gene_col = file_data[f]
        # 重新读取文件（或者可以在第一步就缓存DataFrame，但为节省内存，重新读取）
        df = pd.read_csv(f)
        process_file_with_conversion_map(f, conversion_map, output_dir)

# ------------------------------------------------------------
# 主入口
# ------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python convert_gene_ids_fast.py <input_dir> <output_dir>")
        sys.exit(1)
    input_dir = sys.argv[1]
    output_dir = sys.argv[2]
    batch_convert_all(input_dir, output_dir)