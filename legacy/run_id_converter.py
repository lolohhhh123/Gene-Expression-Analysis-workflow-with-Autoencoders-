#!/usr/bin/env python3
# run_id_converter.py
import mygene
import pandas as pd
import glob
import re
import os
from DAE_v0_3 import load_and_preprocess   # 你已更新到 v0.3，修复了 groupby 问题

mg = mygene.MyGeneInfo()

# 需要跳过的基因类型（不感兴趣）
SKIP_GENE_TYPES = {
    'pseudogene', 'miRNA', 'snRNA', 'snoRNA', 'rRNA', 'lncRNA',
    'scRNA', 'sRP_RNA', 'telomerase_RNA', 'vault_RNA', 'Y_RNA'
}

def clean_ensembl_id(gene_name: str) -> str:
    """
    清理 Ensembl ID 末尾可能的后缀（如 _at, _x, _st 等）
    返回纯 ENSG 字符串（不含版本号后缀 .数字），若无法匹配则返回 None
    """
    match = re.match(r'(ENSG\d+(?:\.\d+)?)', gene_name, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None

def is_ensembl_id(gene_name: str) -> bool:
    """判断是否为有效的 Ensembl ID（清理后缀后）"""
    return clean_ensembl_id(gene_name) is not None

def convert_gene_symbols_to_ensembl(file_path, output_dir, drop_unmapped=True):
    """
    将基因名转换为 Ensembl ID，过滤非编码 RNA 和假基因。
    输出格式：行为 Ensembl ID，列为样本名（labels），表达值填充。
    drop_unmapped: 若 True，丢弃所有无法转换或不符合要求的基因列；
                    若 False，则保留原始符号（不推荐）。
    """
    # 加载数据，返回 (data, labels, gene_names)
    # data 形状: (n_samples, n_genes)
    # labels: 样本名列表，长度 = n_samples
    data, labels, gene_names = load_and_preprocess(file_path, normalize=False)

    # 记录需要保留的列索引和对应的新基因名 (Ensembl ID)
    keep_indices = []
    new_gene_names = []

    # 第一步：处理已经是 Ensembl ID（可能带后缀）的基因
    for i, g in enumerate(gene_names):
        ensg = clean_ensembl_id(g)
        if ensg:
            keep_indices.append(i)
            new_gene_names.append(ensg)

    # 第二步：收集非 ENSG 的基因名，批量查询 mygene
    non_ensg_indices = [i for i, g in enumerate(gene_names) if not is_ensembl_id(g)]
    non_ensg_genes = [gene_names[i] for i in non_ensg_indices]

    if non_ensg_genes:
        results = mg.querymany(
            non_ensg_genes,
            scopes='symbol,alias,entrezgene',
            fields='ensembl.gene,type_of_gene',
            species='human',
            returnall=True,
            verbose=False
        )

        mapping = {}
        for hit in results.get('out', []):
            q = hit.get('query')
            if not q:
                continue
            ensg_info = hit.get('ensembl')
            if isinstance(ensg_info, dict):
                ensg = ensg_info.get('gene')
            else:
                ensg = None
            gene_type = hit.get('type_of_gene', 'unknown')
            if ensg and gene_type not in SKIP_GENE_TYPES:
                mapping[q] = ensg

        for idx in non_ensg_indices:
            original_gene = gene_names[idx]
            if original_gene in mapping:
                keep_indices.append(idx)
                new_gene_names.append(mapping[original_gene])

    if not drop_unmapped:
        for i, g in enumerate(gene_names):
            if i not in keep_indices:
                keep_indices.append(i)
                new_gene_names.append(g)

    if not keep_indices:
        raise ValueError(f"No valid genes remain after filtering and mapping: {file_path}")

    # 根据保留的列索引过滤数据
    if hasattr(data, 'iloc'):  # DataFrame
        data_filtered = data.iloc[:, keep_indices]
    else:  # numpy array
        data_filtered = data[:, keep_indices]

    # 转置：现在变成 (n_genes, n_samples)
    data_filtered = data_filtered.T

    # 构建输出 DataFrame：行 = Ensembl ID，列 = 样本名
    output_df = pd.DataFrame(
        data_filtered,
        index=new_gene_names,
        columns=labels
    )
    # 将索引名设为空或 "Gene"，使第一列没有多余标题
    output_df.index.name = None

    # 保存 CSV（保留行索引）
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, os.path.basename(file_path))
    output_df.to_csv(out_path, index=True)
    print(f"Converted {len(new_gene_names)} genes, {len(labels)} samples for {os.path.basename(file_path)}")

def main():
    input_dir = "/home/hong/GAN/original"
    output_dir = "/home/hong/GAN/DAEvsVAE/o_convert"
    files = glob.glob(os.path.join(input_dir, "*.csv"))

    for file_path in files:
        try:
            data, labels, gene_names = load_and_preprocess(file_path, normalize=False)
            if data.shape[0] == 0 or data.shape[1] == 0:
                print(f"Skipping {file_path}: empty data after preprocessing (shape {data.shape})")
                continue
            if labels is None or len(labels) == 0:
                print(f"Warning: {file_path} has no sample labels, using dummy names")
                labels = [f"sample_{i}" for i in range(data.shape[0])]
            convert_gene_symbols_to_ensembl(file_path, output_dir, drop_unmapped=True)
        except ValueError as error:
            print(f"Error in {file_path}: {error}")
            continue
        except Exception as e:
            print(f"Unexpected error in {file_path}: {e}")
            continue

if __name__ == "__main__":
    main()