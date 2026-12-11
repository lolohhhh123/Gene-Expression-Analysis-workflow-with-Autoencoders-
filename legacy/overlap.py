import pandas as pd
import glob
import os

def compute_adni_overlap_percentage(ranking_csv, ktotal_file, top_k_list=[200, 500]):
    """
    Compute the percentage of top K genes that appear in ADNI kTotal gene list.
    """
    # Load ADNI kTotal genes
    kt_df = pd.read_csv(ktotal_file)
    adni_genes = set(kt_df['Gene'].str.upper().unique())
    
    results = []
    for top_k in top_k_list:
        rank_df = pd.read_csv(ranking_csv)
        top_genes = set(rank_df.head(top_k)['gene'].str.upper())
        overlap = top_genes & adni_genes
        percentage = len(overlap) / top_k * 100
        results.append({
            'Top_K': top_k,
            'Overlap_genes': len(overlap),
            'Percentage': percentage
        })
    return pd.DataFrame(results)
def compute_adni_high_centrality_overlap(ranking_csv, ktotal_file, top_k=500, top_centrality_ratio=0.1):
    """
    Compute overlap between top K model genes and top X% highest kTotal genes.
    """
    kt_df = pd.read_csv(ktotal_file)
    kt_df['kTotal'] = pd.to_numeric(kt_df['kTotal'], errors='coerce')
    kt_df = kt_df.dropna(subset=['kTotal'])
    # Sort by kTotal descending and take top X%
    n_top = int(len(kt_df) * top_centrality_ratio)
    high_centrality_genes = set(kt_df.nlargest(n_top, 'kTotal')['Gene'].str.upper())
    
    rank_df = pd.read_csv(ranking_csv)
    top_genes = set(rank_df.head(top_k)['gene'].str.upper())
    overlap = top_genes & high_centrality_genes
    return len(overlap) / top_k * 100
# Example usage:
# For DAE-Lin final ranking file
dae_ranking = "/home/hong/GAN/DAEvsVAE/ablation_parallel_results3/final_ranking_Full.csv"   # adjust path 
ktotal_file = "/home/hong/GAN/DAEvsVAE/ADNI_Full_Network_Connectivity_All_Genes.csv"

dae_df = compute_adni_high_centrality_overlap(dae_ranking, ktotal_file, top_centrality_ratio=0.25)

print("DAE-Lin:")
print(dae_df)