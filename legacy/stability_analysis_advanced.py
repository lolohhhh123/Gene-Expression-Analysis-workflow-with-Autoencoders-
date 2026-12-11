#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Advanced stability analysis for gene rankings:
1. Exact LODO: recompute cross-dataset Z-score after removing one dataset
2. Voting LODO: consensus based on occurrence frequency (for comparison)
3. Multiprocessing acceleration
"""

import os
import glob
import numpy as np
import pandas as pd
from itertools import combinations
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# Configuration - MODIFY THESE PATHS
# ------------------------------------------------------------
# Directories containing importance CSV files for each method
METHOD_DIRS = {
    'DAE_Lin': '/home/hong/GAN/DAEvsVAE/DAE_convert',
    'AE_cVAE': '/home/hong/GAN/DAEvsVAE/AE_convert_1',
    'Elastic_Net': '/home/hong/GAN/baseline_comparison/elastic_net',
    'LASSO': '/home/hong/GAN/baseline_comparison/lasso',
    'Sparse_PCA': '/home/hong/GAN/baseline_comparison/sparse_pca',
    'PCA_Logit': '/home/hong/GAN/baseline_comparison/pca_logit'
}
# File patterns for each method
FILE_PATTERNS = {
    'DAE_Lin': '*_DAE_Lin_importance_converted.csv',
    'AE_cVAE': '*_characteristis_converted.csv',
    'Elastic_Net': '*_elastic_net_importance.csv',
    'LASSO': '*_lasso_importance.csv',
    'Sparse_PCA': '*_sparse_pca_importance.csv',
    'PCA_Logit': '*_pca_logit_importance.csv'
}
OUTPUT_DIR = './stability_results_advanced'
os.makedirs(OUTPUT_DIR, exist_ok=True)

TOP_K_LIST = [100, 200, 500, 1000, 2000, 5000]
N_JOBS = 8  # number of parallel processes, adjust based on your CPU

# ------------------------------------------------------------
# Helper: Load importance data for all datasets of a method
# ------------------------------------------------------------
def load_importance_data(method_dir, file_pattern):
    """Return a dict: {dataset_base_name: Series(gene -> importance)}"""
    files = glob.glob(os.path.join(method_dir, file_pattern))
    data_dict = {}
    for f in files:
        base = os.path.splitext(os.path.basename(f))[0]
        # Remove method suffix if present (e.g., _DAE_Lin_importance_converted)
        base = base.replace('_DAE_Lin_importance_converted', '')
        base = base.replace('_characteristis_converted', '')
        base = base.replace('_elastic_net_importance', '')
        base = base.replace('_lasso_importance', '')
        base = base.replace('_sparse_pca_importance', '')
        base = base.replace('_pca_logit_importance', '')
        df = pd.read_csv(f)
        # Identify gene and importance columns
        if 'gene' in df.columns:
            gene_col = 'gene'
        elif 'gene_names' in df.columns:
            gene_col = 'gene_names'
        else:
            gene_col = df.columns[0]
        if 'importance' in df.columns:
            imp_col = 'importance'
        else:
            imp_col = df.columns[1]
        # Create Series: index=gene, values=importance
        s = df.set_index(gene_col)[imp_col].copy()
        data_dict[base] = s
    return data_dict

# ------------------------------------------------------------
# Helper: Compute top-K genes from a dictionary of importance Series
# (using log + Z-score aggregation)
# ------------------------------------------------------------
def compute_top_genes_from_importance_dict(imp_dict, top_k):
    """
    imp_dict: {dataset_name: Series(gene -> importance)}
    Returns set of top_k gene names after cross-dataset Z-score aggregation.
    """
    # Combine all importance values into a DataFrame
    df_imp = pd.DataFrame(imp_dict).fillna(0)
    # Log1p transformation
    df_log = np.log1p(df_imp)
    # Z-score per dataset (column-wise)
    df_z = (df_log - df_log.mean()) / df_log.std(ddof=0)
    df_z = df_z.fillna(0)
    # Average across datasets
    avg_z = df_z.mean(axis=1)
    # Sort and take top_k
    top_genes = avg_z.sort_values(ascending=False).head(top_k).index.tolist()
    return set(top_genes)

# ------------------------------------------------------------
# Exact LODO for a single left-out dataset (worker)
# ------------------------------------------------------------
def exact_lodo_worker(args):
    """Worker for exact LODO: compute Jaccard between full ranking and ranking without left_out_key."""
    left_out_key, all_keys, imp_dict, top_k = args
    # Full ranking (all datasets)
    full_top = compute_top_genes_from_importance_dict({k: imp_dict[k] for k in all_keys}, top_k)
    # Ranking without left_out
    reduced_keys = [k for k in all_keys if k != left_out_key]
    reduced_top = compute_top_genes_from_importance_dict({k: imp_dict[k] for k in reduced_keys}, top_k)
    # Jaccard
    inter = len(full_top & reduced_top)
    union = len(full_top | reduced_top)
    jacc = inter / union if union > 0 else 0.0
    return jacc

# ------------------------------------------------------------
# Voting LODO for a single left-out dataset (worker)
# ------------------------------------------------------------
def voting_lodo_worker(args):
    """Voting-based LODO: consensus from remaining datasets by majority frequency."""
    left_out_key, all_keys, top_sets_dict, top_k = args
    # Full consensus: genes appearing in >50% of all datasets
    full_set_counts = {}
    for k in all_keys:
        for g in top_sets_dict[k]:
            full_set_counts[g] = full_set_counts.get(g, 0) + 1
    full_consensus = {g for g, cnt in full_set_counts.items() if cnt > len(all_keys)/2}
    # Reduced consensus without left_out
    reduced_keys = [k for k in all_keys if k != left_out_key]
    red_counts = {}
    for k in reduced_keys:
        for g in top_sets_dict[k]:
            red_counts[g] = red_counts.get(g, 0) + 1
    red_consensus = {g for g, cnt in red_counts.items() if cnt > len(reduced_keys)/2}
    # Jaccard between full consensus and reduced consensus
    inter = len(full_consensus & red_consensus)
    union = len(full_consensus | red_consensus)
    jacc = inter / union if union > 0 else 0.0
    return jacc

# ------------------------------------------------------------
# Main analysis for one method
# ------------------------------------------------------------
def analyze_method(method_name, method_dir, file_pattern, top_k_list, n_jobs=8):
    print(f"\n=== Processing {method_name} ===")
    # Load all importance data
    imp_dict = load_importance_data(method_dir, file_pattern)
    all_keys = list(imp_dict.keys())
    if len(all_keys) < 2:
        print(f"  Not enough datasets for {method_name} (found {len(all_keys)})")
        return None
    
    # Precompute top sets for each dataset (for voting method)
    top_sets_dict = {k: set(imp_dict[k].sort_values(ascending=False).head(max(top_k_list)).index) for k in all_keys}
    
    results = {}
    for top_k in top_k_list:
        print(f"  Top K = {top_k}")
        # Exact LODO (based on Z-score aggregation)
        exact_args = [(left, all_keys, imp_dict, top_k) for left in all_keys]
        with Pool(processes=n_jobs) as pool:
            exact_jaccs = list(tqdm(pool.imap(exact_lodo_worker, exact_args), total=len(all_keys), desc="Exact LODO"))
        exact_mean = np.mean(exact_jaccs)
        exact_std = np.std(exact_jaccs)
        
        # Voting LODO (consensus based)
        voting_args = [(left, all_keys, top_sets_dict, top_k) for left in all_keys]
        with Pool(processes=n_jobs) as pool:
            voting_jaccs = list(tqdm(pool.imap(voting_lodo_worker, voting_args), total=len(all_keys), desc="Voting LODO"))
        voting_mean = np.mean(voting_jaccs)
        voting_std = np.std(voting_jaccs)
        
        # Full consistency (pairwise Jaccard among all datasets) using top sets
        full_jaccs = []
        for (s1, s2) in combinations(top_sets_dict.values(), 2):
            inter = len(s1 & s2)
            union = len(s1 | s2)
            if union > 0:
                full_jaccs.append(inter / union)
        full_consistency = np.mean(full_jaccs) if full_jaccs else np.nan
        
        results[top_k] = {
            'full_consistency': full_consistency,
            'exact_lodo_mean': exact_mean,
            'exact_lodo_std': exact_std,
            'voting_lodo_mean': voting_mean,
            'voting_lodo_std': voting_std
        }
    return results

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    all_results = {}
    for method_name, method_dir in METHOD_DIRS.items():
        if not os.path.exists(method_dir):
            print(f"Warning: {method_dir} does not exist, skipping {method_name}")
            continue
        file_pattern = FILE_PATTERNS.get(method_name, '*_importance.csv')
        res = analyze_method(method_name, method_dir, file_pattern, TOP_K_LIST, N_JOBS)
        if res:
            all_results[method_name] = res
    
    # Save to CSV
    rows = []
    for method, res_dict in all_results.items():
        for top_k, metrics in res_dict.items():
            rows.append({
                'Method': method,
                'Top_K': top_k,
                'Full_consistency': metrics['full_consistency'],
                'Exact_LODO_mean_Jaccard': metrics['exact_lodo_mean'],
                'Exact_LODO_std': metrics['exact_lodo_std'],
                'Voting_LODO_mean_Jaccard': metrics['voting_lodo_mean'],
                'Voting_LODO_std': metrics['voting_lodo_std']
            })
    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUTPUT_DIR, 'LODO_stability_comparison.csv')
    df.to_csv(out_csv, index=False)
    print("\n=== Results Summary ===")
    print(df.round(4))
    print(f"\nSaved to {out_csv}")

if __name__ == "__main__":
    main()