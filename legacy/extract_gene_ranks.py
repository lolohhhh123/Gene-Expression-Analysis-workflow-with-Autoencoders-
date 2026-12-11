#!/usr/bin/env python3
"""
extract_gene_ranks.py

读取最终排名 CSV 文件（包含 'gene' 和 'rank' 列），
输出给定列表中每个基因的排名。
"""

import pandas as pd
import sys

def extract_ranks(ranking_file, gene_list):
    # 读取 CSV
    df = pd.read_csv(ranking_file)
    
    # 检查列名
    if 'gene' not in df.columns or 'rank' not in df.columns:
        print("Error: CSV 文件必须包含 'gene' 和 'rank' 列")
        return
    
    # 将 dataframe 中的基因名转为大写（便于匹配，因为输入列表是大写）
    gene_series = df['gene'].str.upper()
    df['gene_upper'] = gene_series
    
    # 构建基因名到排名的映射字典
    gene_to_rank = dict(zip(df['gene_upper'], df['rank']))
    
    # 输出结果
    print("Gene\tRank")
    for gene in gene_list:
        gene_upper = gene.upper()
        rank = gene_to_rank.get(gene_upper, "Not found")
        print(f"{gene}\t{rank}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python extract_gene_ranks.py <final_ranking.csv>")
        sys.exit(1)
    
    ranking_file = sys.argv[1]
    
    genes_of_interest = [
        "ACD", "APEH", "APH1A", "APH1B", "CAMK2G", "CHURC1", "DLGAP1",
        "DNAJC5", "GPC2", "KIF3C", "LRRC23", "LYSMD2", "MAPT", "ME2",
        "PSEN1", "SCAMP3", "SEC23IP", "STAM2", "STN1", "SYN3", "SYT1",
        "TAB3", "TPP1", "TREH", "TRPM7", "UBAP2", "VKORC1"
    ]
    
    extract_ranks(ranking_file, genes_of_interest)