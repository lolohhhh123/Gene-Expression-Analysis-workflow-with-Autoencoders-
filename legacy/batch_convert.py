#!/usr/bin/env python3
"""
convert_gene_ids.py

Convert mixed gene IDs in DAE-Lin output CSV files to official gene symbols.
- Input: *_DAE_Lin_importance.csv (columns: gene, importance)
- Output: *_converted.csv (columns: gene_symbol, original_id, importance)
- Keeps only the highest importance entry per unique gene symbol.
- Drops rows where conversion fails.
"""

import os
import sys
import glob
import re
import time
import pandas as pd
import mygene
from tqdm import tqdm

# ------------------------------------------------------------
# 1. 初始化 mygene 查询器（自动处理多种 ID 类型）
# ------------------------------------------------------------
mg = mygene.MyGeneInfo()

# ------------------------------------------------------------
# 2. 判断是否为标准基因符号
# ------------------------------------------------------------
def is_official_gene_symbol(s: str) -> bool:
    """Heuristic: standard gene symbols are all-caps alphanumeric (2-15 chars),
       not starting with ENS, NM, NR, XM and not ending with _at.
    """
    if not isinstance(s, str):
        return False
    s = s.strip()
    if re.match(r'^[A-Z0-9]{2,15}$', s) and not s.startswith(('ENS', 'NM', 'NR', 'XM')) and not s.endswith('_at'):
        return True
    return False

# ------------------------------------------------------------
# 3. 单个 ID 转换（带缓存和重试）
# ------------------------------------------------------------
_conversion_cache = {}

def convert_id_to_symbol(query_id: str, max_retries: int = 2) -> str | None:
    """Return official gene symbol or None. Uses cache to avoid repeated queries."""
    if not query_id or pd.isna(query_id):
        return None
    query_id = str(query_id).strip()
    if query_id in _conversion_cache:
        return _conversion_cache[query_id]

    # 已经是标准符号
    if is_official_gene_symbol(query_id):
        _conversion_cache[query_id] = query_id
        return query_id

    # 去除可能的 _at 后缀（Affymetrix probes 或某些 Ensembl ID）
    original = query_id
    if query_id.endswith('_at'):
        query_id = query_id[:-3]

    for attempt in range(max_retries):
        try:
            # 使用 mygene 查询多种范围
            results = mg.querymany(
                [query_id],
                scopes='ensembl.gene,refseq,symbol,alias,affy.probeset',
                fields='symbol',
                species='human',
                returnall=True,
                verbose=False
            )
            for hit in results.get('out', []):
                if hit.get('query') == query_id and hit.get('symbol'):
                    symbol = hit['symbol']
                    _conversion_cache[original] = symbol
                    return symbol
            # 第二次尝试：仅用 symbol 范围（一些 ID 可能就是符号但没被识别）
            if attempt == 0:
                results2 = mg.querymany(
                    [query_id],
                    scopes='symbol',
                    fields='symbol',
                    species='human',
                    verbose=False
                )
                for hit in results2.get('out', []):
                    if hit.get('query') == query_id and hit.get('symbol'):
                        symbol = hit['symbol']
                        _conversion_cache[original] = symbol
                        return symbol
            # 未找到
            break
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            else:
                print(f"Error converting {original}: {e}", flush=True)
    _conversion_cache[original] = None
    return None

# ------------------------------------------------------------
# 4. 处理单个 CSV 文件
# ------------------------------------------------------------
def process_file(input_path: str, output_dir: str):
    df = pd.read_csv(input_path)

    # 识别基因列（通常第一列）
    if 'gene' in df.columns:
        gene_col = 'gene'
    elif 'gene_names' in df.columns:
        gene_col = 'gene_names'
    else:
        gene_col = df.columns[0]          # 假设第一列是基因 ID

    # 识别重要性列（通常第二列）
    if len(df.columns) < 2:
        print(f"Warning: {input_path} has fewer than 2 columns, skipping.")
        return
    imp_col = df.columns[1]

    print(f"Processing {os.path.basename(input_path)} ({len(df)} rows)...")

    converted_records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Converting"):
        orig_id = str(row[gene_col]).strip()
        if not orig_id or orig_id == 'nan':
            continue
        imp = row[imp_col]
        # 转换
        symbol = convert_id_to_symbol(orig_id)
        if symbol is not None:
            converted_records.append({
                'gene_symbol': symbol,
                'original_id': orig_id,
                'importance': imp
            })

    if not converted_records:
        print(f"No IDs could be converted for {os.path.basename(input_path)}, skipping.")
        return

    df_out = pd.DataFrame(converted_records)
    # 按重要性降序排序，再按基因符号去重（保留第一个，即最高重要性）
    df_out = df_out.sort_values('importance', ascending=False)
    df_out = df_out.drop_duplicates(subset='gene_symbol', keep='first')

    # 保存输出
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.basename(input_path).replace('.csv', '_converted.csv')
    out_path = os.path.join(output_dir, base)
    df_out.to_csv(out_path, index=False)
    print(f"Saved {len(df_out)} unique gene symbols to {out_path}")

# ------------------------------------------------------------
# 5. 批量处理
# ------------------------------------------------------------
def batch_convert(input_dir: str, output_dir: str):
    files = glob.glob(os.path.join(input_dir, "*_DAE_Lin_importance.csv"))
    if not files:
        print(f"No *_DAE_Lin_importance.csv files found in {input_dir}")
        return
    for f in files:
        process_file(f, output_dir)

# ------------------------------------------------------------
# 6. 主入口
# ------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python convert_gene_ids.py <input_dir> <output_dir>")
        sys.exit(1)
    input_dir = sys.argv[1]
    output_dir = sys.argv[2]
    batch_convert(input_dir, output_dir)