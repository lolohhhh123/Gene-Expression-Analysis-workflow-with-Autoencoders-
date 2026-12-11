#!/usr/bin/env python3
"""
Calculate overlap between model top-K genes and KEGG AD pathway genes.
Output: overlap count, percentage, fold enrichment, hypergeometric p-value.
"""

import pandas as pd
from scipy.stats import hypergeom

def kegg_enrichment(model_ranking_csv, kegg_genes_file, total_background=29376, top_k_list=[200,500]):
    """
    model_ranking_csv: CSV with columns 'gene' and 'mean_Z_score' (or any, first column assumed gene)
    kegg_genes_file: TXT or CSV with one gene per line (KEGG AD pathway genes)
    total_background: total number of genes in background (default 29376)
    top_k_list: list of top K values to analyze
    """
    # Load KEGG AD pathway genes
    kegg_df = pd.read_csv(kegg_genes_file, header=None)
    kegg_genes = set(kegg_df[0].str.upper().tolist())
    
    # Load model ranking
    rank_df = pd.read_csv(model_ranking_csv)
    # Assume first column is gene symbol
    gene_col = rank_df.columns[0]
    rank_df[gene_col] = rank_df[gene_col].str.upper()
    
    results = []
    for top_k in top_k_list:
        top_genes = set(rank_df.head(top_k)[gene_col].tolist())
        overlap = top_genes & kegg_genes
        overlap_count = len(overlap)
        overlap_percent = overlap_count / top_k * 100
        
        # Hypergeometric test
        # N = total background genes
        # K = total kegg genes in background (use len(kegg_genes) if all are in background)
        # n = top_k
        # k = overlap_count
        N = total_background
        K = len(kegg_genes)
        n = top_k
        k = overlap_count
        p_value = hypergeom.sf(k-1, N, K, n) if k > 0 else 1.0
        fold_enrichment = (k / n) / (K / N)
        
        results.append({
            'Top_K': top_k,
            'Overlap_genes': overlap_count,
            'Overlap_%': round(overlap_percent, 2),
            'Fold_enrichment': round(fold_enrichment, 2),
            'P_value': p_value
        })
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranking", required=True, help="Model ranking CSV (gene, score)")
    parser.add_argument("--kegg", required=True, help="KEGG AD pathway gene list (one per line)")
    parser.add_argument("--total", type=int, default=29376, help="Total background genes")
    parser.add_argument("--top", type=int, nargs='+', default=[200,500], help="Top K values")
    args = parser.parse_args()
    
    df = kegg_enrichment(args.ranking, args.kegg, args.total, args.top)
    print(df.to_string(index=False))