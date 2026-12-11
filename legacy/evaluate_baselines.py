#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate baseline methods (Sparse PCA, LASSO, Elastic Net, PCA+Logistic)
against DAE-Lin and Autoencoder (cVAE) on cross-dataset gene ranking consistency.

Usage:
    python evaluate_baselines.py --dae_dir <DAE_results_dir> --ae_dir <AE_results_dir> --data_dir <raw_data_dir>

Input raw data should be CSV/XLSX files with genes as rows? (the load_and_preprocess function handles orientation)
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from itertools import combinations
from tqdm import tqdm
from sklearn.decomposition import SparsePCA, PCA
from sklearn.linear_model import LassoCV, ElasticNetCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import torch

# Import the preprocessing function from DAE_v0.2.py
# Make sure DAE_v0.2.py is in the same directory or Python path
try:
    from DAE_v0_2 import load_and_preprocess   # note: file name may have underscores
except ImportError:
    # Alternative: copy the function here
    from DAE_v0_2 import load_and_preprocess


# ------------------------------
# Baseline model: Sparse PCA
# ------------------------------
def sparse_pca_importance(file_path, n_components=32, alpha=0.1, ridge_alpha=0.01, normalize=True):
    """
    Sparse PCA: fit on the data (samples x genes).
    Gene importance = sum over components: |component_weights| * explained_variance_ratio
    """
    data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
    # data shape: (n_samples, n_genes)
    # If too many genes, SparsePCA can be slow; we set max_iter and tol
    spca = SparsePCA(n_components=n_components, alpha=alpha, ridge_alpha=ridge_alpha,
                     max_iter=200, tol=1e-3, random_state=42)
    spca.fit(data)
    # components_ shape: (n_components, n_genes)
    # Explained variance ratio not directly available; use variance of transformed data
    X_trans = spca.transform(data)
    var_ratio = np.var(X_trans, axis=0, ddof=1)
    var_ratio = var_ratio / np.sum(var_ratio)  # normalize to sum=1
    # Weighted sum of absolute component weights
    importance = np.sum(np.abs(spca.components_.T) * var_ratio, axis=1)
    return importance, gene_names


# ------------------------------
# Baseline model: LASSO (classifier)
# ------------------------------
def lasso_importance(file_path, normalize=True):
    """
    LASSO: train a LassoCV classifier on the raw data (samples x genes) to predict labels.
    Importance = absolute coefficients.
    """
    data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
    # labels are 0/1
    # Use LassoCV for binary classification (or LogisticRegression with L1)
    # But LassoCV is for regression; better to use LogisticRegression with L1 penalty.
    # We'll use LogisticRegression with L1 (liblinear solver) for fair comparison.
    # Alternatively, use LassoCV on labels as continuous (not ideal). We'll use L1 logistic.
    from sklearn.linear_model import LogisticRegressionCV
    # Logistic regression with L1 penalty (solver='liblinear')
    lr_l1 = LogisticRegressionCV(Cs=10, penalty='l1', solver='liblinear',
                                 cv=5, random_state=42, max_iter=1000)
    lr_l1.fit(data, labels.ravel())
    # Coefficients shape: (n_genes,)
    importance = np.abs(lr_l1.coef_.ravel())
    return importance, gene_names


# ------------------------------
# Baseline model: Elastic Net (classifier)
# ------------------------------
def elasticnet_importance(file_path, normalize=True):
    """
    Elastic Net: Logistic regression with elastic net penalty.
    Using SGDClassifier with elastic net or LogisticRegressionCV with l1_ratio.
    """
    from sklearn.linear_model import LogisticRegressionCV
    # For elastic net, we need to specify l1_ratio and penalty='elasticnet'
    # LogisticRegressionCV with penalty='elasticnet' requires solver='saga'
    lr_en = LogisticRegressionCV(Cs=10, penalty='elasticnet', solver='saga',
                                 l1_ratios=[.1, .5, .7, .9, .95, .99, 1],
                                 cv=5, random_state=42, max_iter=2000)
    lr_en.fit(data, labels.ravel())
    # Coefficients
    importance = np.abs(lr_en.coef_.ravel())
    return importance, gene_names


# ------------------------------
# Baseline model: PCA + Logistic Regression
# ------------------------------
def pca_logit_importance(file_path, n_components=32, normalize=True):
    """
    PCA + Logistic regression:
    - Reduce data to n_components PCs.
    - Train logistic regression on PCs.
    - Gene importance = sum(|PC_loadings| * |coef| across components)
    """
    data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(data)
    # Logistic regression on PCs
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_pca, labels.ravel())
    coef = lr.coef_.ravel()  # shape (n_components,)
    # components_ shape: (n_components, n_genes)
    # Importance: weighted sum of absolute loadings
    importance = np.sum(np.abs(pca.components_.T) * np.abs(coef), axis=1)
    return importance, gene_names


# ------------------------------
# Common function to save importance CSV
# ------------------------------
def save_importance_csv(importance, gene_names, output_path):
    df = pd.DataFrame({'gene': gene_names, 'importance': importance})
    df = df.sort_values('importance', ascending=False).reset_index(drop=True)
    df.to_csv(output_path, index=False)


# ------------------------------
# Process all datasets for a given baseline method
# ------------------------------
def process_baseline(data_dir, output_dir, method_name, method_func, **kwargs):
    """
    data_dir: directory containing raw CSV/XLSX files
    output_dir: where to save the importance CSVs
    method_name: string used for progress printing
    method_func: function that takes file_path and returns (importance, gene_names)
    """
    files = glob.glob(os.path.join(data_dir, "*.csv")) + glob.glob(os.path.join(data_dir, "*.xlsx"))
    if not files:
        print(f"No data files found in {data_dir}")
        return
    os.makedirs(output_dir, exist_ok=True)
    for file_path in tqdm(files, desc=f"Processing {method_name}"):
        try:
            imp, genes = method_func(file_path, **kwargs)
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            out_path = os.path.join(output_dir, f"{base_name}_{method_name}_importance.csv")
            save_importance_csv(imp, genes, out_path)
        except Exception as e:
            print(f"Error processing {file_path} with {method_name}: {e}")
            continue


# ------------------------------
# Load top-k gene sets from a directory of importance CSVs
# ------------------------------
def load_top_genes_from_dir(dir_path, top_k=200):
    """
    Read all CSV files in dir_path, each with 'gene' and 'importance' columns.
    Return a list of sets, each set contains top_k gene names.
    Also return a list of file names (or indices).
    """
    files = glob.glob(os.path.join(dir_path, "*_importance.csv"))
    gene_sets = []
    file_names = []
    for f in files:
        try:
            df = pd.read_csv(f)
            # Identify gene column and importance column
            if 'gene' in df.columns:
                gene_col = 'gene'
            elif 'gene_names' in df.columns:
                gene_col = 'gene_names'
            elif 'gene_symbol' in df.columns:
                gene_col = 'gene_symbol'
            else:
                # assume first column
                gene_col = df.columns[0]
            # importance column: usually second column, or named 'importance'
            if 'importance' in df.columns:
                imp_col = 'importance'
            else:
                imp_col = df.columns[2]
            df_sorted = df.sort_values(by=imp_col, ascending=False)
            top_genes = set(df_sorted.head(top_k)[gene_col].tolist())
            gene_sets.append(top_genes)
            file_names.append(os.path.basename(f))
        except Exception as e:
            print(f"Error reading {f}: {e}")
            continue
    return gene_sets, file_names


def cross_dataset_consistency(gene_sets):
    """Compute average Jaccard similarity across all pairs of gene sets."""
    if len(gene_sets) < 2:
        return 0.0
    jaccards = []
    for (s1, s2) in combinations(gene_sets, 2):
        inter = len(s1 & s2)
        union = len(s1 | s2)
        if union == 0:
            jacc = 0.0
        else:
            jacc = inter / union
        jaccards.append(jacc)
    return np.mean(jaccards)


def evaluate_consistency(dir_path, top_k_list=[100, 200, 500, 1000, 2000, 5000]):
    """For a given directory of importance CSVs, compute consistency at various top_k."""
    results = {}
    for k in top_k_list:
        gene_sets, _ = load_top_genes_from_dir(dir_path, top_k=k)
        if len(gene_sets) < 2:
            results[k] = np.nan
        else:
            results[k] = cross_dataset_consistency(gene_sets)
    return results


# ------------------------------
# Main comparison
# ------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Compare baselines with DAE-Lin and AE")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing raw data files (CSV/XLSX)")
    parser.add_argument("--dae_dir", type=str, required=True,
                        help="Directory containing DAE-Lin importance CSVs (from DAE_v0.2.py output)")
    parser.add_argument("--ae_dir", type=str, required=True,
                        help="Directory containing Autoencoder (cVAE) importance CSVs")
    parser.add_argument("--output_dir", type=str, default="./baseline_comparison",
                        help="Output directory for baseline results and summary")
    parser.add_argument("--latent_dim", type=int, default=32,
                        help="Latent dimension for PCA and Sparse PCA")
    args = parser.parse_args()

    # Create subdirectories for each baseline method
    baseline_methods = {
        'sparse_pca': lambda f: sparse_pca_importance(f, n_components=args.latent_dim),
        'lasso': lasso_importance,
        'elastic_net': elasticnet_importance,
        'pca_logit': lambda f: pca_logit_importance(f, n_components=args.latent_dim)
    }

    baseline_dirs = {}
    for name, func in baseline_methods.items():
        out_dir = os.path.join(args.output_dir, name)
        baseline_dirs[name] = out_dir
        print(f"\nProcessing {name} ...")
        process_baseline(args.data_dir, out_dir, name, func)

    # Evaluate consistency for each baseline
    top_k_list = [100, 200, 500, 1000, 2000, 5000]
    results = {}
    for name, d in baseline_dirs.items():
        results[name] = evaluate_consistency(d, top_k_list)

    # Evaluate DAE-Lin and AE directories (provided by user)
    if os.path.exists(args.dae_dir):
        results['DAE_Lin'] = evaluate_consistency(args.dae_dir, top_k_list)
    else:
        print(f"Warning: DAE directory not found: {args.dae_dir}")

    if os.path.exists(args.ae_dir):
        results['AE_cVAE'] = evaluate_consistency(args.ae_dir, top_k_list)
    else:
        print(f"Warning: AE directory not found: {args.ae_dir}")

    # Create summary DataFrame
    summary_df = pd.DataFrame(results).T
    summary_df = summary_df[top_k_list]  # reorder columns
    summary_df.index.name = 'Method'
    summary_df.columns = [f'Top_{k}' for k in top_k_list]
    # Save summary
    os.makedirs(args.output_dir, exist_ok=True)
    summary_csv = os.path.join(args.output_dir, 'consistency_summary.csv')
    summary_df.to_csv(summary_csv)
    print("\n=== Consistency Summary (Jaccard index) ===")
    print(summary_df.round(4))
    print(f"\nSaved summary to {summary_csv}")

    # Also save detailed gene sets? optional: save the top-k gene lists for each method.
    # We'll skip for brevity.


if __name__ == "__main__":
    main()