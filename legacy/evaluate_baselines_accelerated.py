#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Accelerated evaluation of baseline methods (Sparse PCA, LASSO, Elastic Net, PCA+Logistic)
against DAE-Lin and Autoencoder (cVAE) on cross-dataset gene ranking consistency.

Fixed: multiprocessing with picklable functions (no lambda, use partial).
"""

import os
import glob
import numpy as np
import pandas as pd
from itertools import combinations
from tqdm import tqdm
from sklearn.decomposition import SparsePCA, PCA
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from multiprocessing import Pool, cpu_count
from functools import partial
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. Preprocessing with caching
# ------------------------------------------------------------
def load_and_preprocess(file_path, normalize=True):
    """Load expression data, orient correctly, extract labels, standardize."""
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, index_col=0)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path, index_col=0)
    else:
        raise ValueError("Unsupported file format")

    # orientation: if many more rows than columns, transpose
    if df.shape[0] > df.shape[1] * 2:
        df = df.T
        print(f"Transposed: now {df.shape[0]} samples, {df.shape[1]} genes")
    else:
        print(f"Samples as rows: {df.shape[0]} samples, {df.shape[1]} genes")

    df = df.dropna(axis=0, how='any')
    df = df.dropna(axis=1, how='any')
    df = df.fillna(0)

    if df.columns.duplicated().any():
        df = df.groupby(axis=1, level=0).mean()
        print(f"Duplicated gene names merged. New shape: {df.shape}")

    gene_names = df.columns.tolist()

    # labels from index
    labels = []
    for name in df.index:
        name_low = name.lower()
        if 'control' in name_low or 'ctrl' in name_low:
            labels.append(0)
        elif 'ad' in name_low or 'alzheimer' in name_low:
            labels.append(1)
        else:
            labels.append(0)
    labels = np.array(labels, dtype=np.float32)

    data = df.values.astype(np.float32)

    if normalize:
        scaler = StandardScaler()
        data = scaler.fit_transform(data)

    return data, labels, gene_names


def get_preprocessed_data(file_path, cache_dir="./preprocess_cache", normalize=True):
    """Cache preprocessed data to avoid repeated I/O and scaling."""
    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(file_path))[0]
    cache_file = os.path.join(cache_dir, f"{base}_preprocessed.npz")
    if os.path.exists(cache_file):
        npz = np.load(cache_file, allow_pickle=True)
        data = npz['data']
        labels = npz['labels']
        gene_names = npz['gene_names'].tolist()
        return data, labels, gene_names
    else:
        data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
        np.savez(cache_file, data=data, labels=labels, gene_names=np.array(gene_names, dtype=object))
        return data, labels, gene_names


# ------------------------------------------------------------
# 2. Baseline methods (global, picklable)
# ------------------------------------------------------------
def sparse_pca_importance(file_path, n_components=32, alpha=0.1, ridge_alpha=0.01, normalize=True):
    data, labels, gene_names = get_preprocessed_data(file_path, normalize=normalize)
    n_samples, n_features = data.shape
    max_comp = min(n_samples, n_features, 50)
    if n_components > max_comp:
        n_components = max_comp
        if n_components < 1:
            n_components = 1
    spca = SparsePCA(n_components=n_components, alpha=alpha, ridge_alpha=ridge_alpha,
                     max_iter=100, tol=1e-2, random_state=42)
    spca.fit(data)
    X_trans = spca.transform(data)
    var_ratio = np.var(X_trans, axis=0, ddof=1)
    var_ratio = var_ratio / (np.sum(var_ratio) + 1e-8)
    importance = np.sum(np.abs(spca.components_.T) * var_ratio, axis=1)
    return importance, gene_names


def lasso_importance(file_path, normalize=True):
    data, labels, gene_names = get_preprocessed_data(file_path, normalize=normalize)
    n_samples = data.shape[0]
    cv_folds = min(5, n_samples) if n_samples >= 3 else 2
    lr_l1 = LogisticRegressionCV(Cs=10, penalty='l1', solver='liblinear',
                                 cv=cv_folds, n_jobs=1,  # n_jobs=1 inside multiprocessing to avoid oversubscription
                                 random_state=42, max_iter=500)
    lr_l1.fit(data, labels.ravel())
    importance = np.abs(lr_l1.coef_.ravel())
    return importance, gene_names


def elasticnet_importance(file_path, normalize=True):
    data, labels, gene_names = get_preprocessed_data(file_path, normalize=normalize)
    n_samples = data.shape[0]
    cv_folds = min(5, n_samples) if n_samples >= 3 else 2
    lr_en = LogisticRegressionCV(Cs=10, penalty='elasticnet', solver='saga',
                                 l1_ratios=[.1, .5, .7, .9, .95, .99, 1],
                                 cv=cv_folds, n_jobs=1,
                                 random_state=42, max_iter=500)
    lr_en.fit(data, labels.ravel())
    importance = np.abs(lr_en.coef_.ravel())
    return importance, gene_names


def pca_logit_importance(file_path, n_components=32, normalize=True):
    data, labels, gene_names = get_preprocessed_data(file_path, normalize=normalize)
    n_samples, n_features = data.shape
    max_comp = min(n_samples, n_features)
    if n_components > max_comp:
        n_components = max_comp
        if n_components < 1:
            n_components = 1
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(data)
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_pca, labels.ravel())
    coef = lr.coef_.ravel()
    importance = np.sum(np.abs(pca.components_.T) * np.abs(coef), axis=1)
    return importance, gene_names


# ------------------------------------------------------------
# 3. Save results
# ------------------------------------------------------------
def save_importance_csv(importance, gene_names, output_path):
    df = pd.DataFrame({'gene': gene_names, 'importance': importance})
    df = df.sort_values('importance', ascending=False).reset_index(drop=True)
    df.to_csv(output_path, index=False)


# ------------------------------------------------------------
# 4. Multiprocessing worker
# ------------------------------------------------------------
def process_one_file(file_path, output_dir, method_func, method_name, kwargs):
    """Worker for multiprocessing pool. method_func must be picklable."""
    try:
        imp, genes = method_func(file_path, **kwargs)
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        out_path = os.path.join(output_dir, f"{base_name}_{method_name}_importance.csv")
        save_importance_csv(imp, genes, out_path)
        return True
    except Exception as e:
        print(f"Error processing {file_path} with {method_name}: {e}")
        return False


def process_baseline(data_dir, output_dir, method_name, method_func, n_jobs=None, **kwargs):
    files = glob.glob(os.path.join(data_dir, "*.csv")) + glob.glob(os.path.join(data_dir, "*.xlsx"))
    if not files:
        print(f"No data files found in {data_dir}")
        return
    os.makedirs(output_dir, exist_ok=True)
    if n_jobs is None:
        n_jobs = cpu_count()
    # Create a partial function with fixed arguments except file_path
    # But we need to pass file_path as first argument; we'll use a list of tuples.
    args_list = [(f, output_dir, method_func, method_name, kwargs) for f in files]
    print(f"Processing {method_name} on {len(files)} datasets using {n_jobs} processes...")
    with Pool(processes=n_jobs) as pool:
        results = list(tqdm(pool.starmap(process_one_file, args_list),
                            total=len(files), desc=method_name))
    success = sum(results)
    print(f"{method_name}: {success}/{len(files)} datasets succeeded.")


# ------------------------------------------------------------
# 5. Consistency evaluation for existing result directories
# ------------------------------------------------------------
def load_top_genes_from_dir(dir_path, top_k=200, pattern="*_importance.csv"):
    files = glob.glob(os.path.join(dir_path, pattern))
    gene_sets = []
    for f in files:
        try:
            df = pd.read_csv(f)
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
            df_sorted = df.sort_values(by=imp_col, ascending=False)
            top_genes = set(df_sorted.head(top_k)[gene_col].tolist())
            gene_sets.append(top_genes)
        except Exception as e:
            print(f"Error reading {f}: {e}")
    return gene_sets


def cross_dataset_consistency(gene_sets):
    if len(gene_sets) < 2:
        return np.nan
    jaccards = []
    for (s1, s2) in combinations(gene_sets, 2):
        inter = len(s1 & s2)
        union = len(s1 | s2)
        jacc = inter / union if union > 0 else 0.0
        jaccards.append(jacc)
    return np.mean(jaccards)


def evaluate_consistency(dir_path, top_k_list=[100,200,500,1000,2000,5000], pattern="*_importance.csv"):
    results = {}
    for k in top_k_list:
        gene_sets = load_top_genes_from_dir(dir_path, top_k=k, pattern=pattern)
        results[k] = cross_dataset_consistency(gene_sets)
    return results


# ------------------------------------------------------------
# 6. Main
# ------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Accelerated baseline comparison for DAE-Lin")
    parser.add_argument("--data_dir", required=True, help="Raw data directory (CSV/XLSX)")
    parser.add_argument("--dae_dir", required=True, help="Directory with DAE-Lin results")
    parser.add_argument("--ae_dir", required=True, help="Directory with Autoencoder results")
    parser.add_argument("--output_dir", default="./baseline_comparison", help="Output directory")
    parser.add_argument("--latent_dim", type=int, default=32, help="Latent dimension for PCA/SparsePCA")
    parser.add_argument("--dae_pattern", default="*_DAE_Lin_importance_converted.csv",
                        help="Glob pattern for DAE-Lin result files")
    parser.add_argument("--ae_pattern", default="*_characteristis_converted.csv",
                        help="Glob pattern for Autoencoder result files")
    parser.add_argument("--n_jobs", type=int, default=None, help="Number of parallel processes")
    parser.add_argument("--skip_baselines", action="store_true", help="Skip re-running baselines, only evaluate existing results")
    args = parser.parse_args()

    # Process baseline methods (unless skipped)
    if not args.skip_baselines:
        # Create picklable function objects using partial (no lambda)
        baseline_methods = {
            'sparse_pca': partial(sparse_pca_importance, n_components=args.latent_dim),
            'lasso': lasso_importance,
            'elastic_net': elasticnet_importance,
            'pca_logit': partial(pca_logit_importance, n_components=args.latent_dim)
        }
        baseline_dirs = {}
        for name, func in baseline_methods.items():
            out_dir = os.path.join(args.output_dir, name)
            baseline_dirs[name] = out_dir
            process_baseline(args.data_dir, out_dir, name, func, n_jobs=args.n_jobs)
    else:
        baseline_dirs = {name: os.path.join(args.output_dir, name) for name in ['sparse_pca','lasso','elastic_net','pca_logit']}

    # Evaluate consistency for baselines
    top_k_list = [100, 200, 500, 1000, 2000, 5000]
    results = {}
    for name, d in baseline_dirs.items():
        if os.path.exists(d):
            results[name] = evaluate_consistency(d, top_k_list, pattern="*_importance.csv")
        else:
            print(f"Warning: {d} does not exist, skipping.")

    # DAE-Lin
    if os.path.exists(args.dae_dir):
        results['DAE_Lin'] = evaluate_consistency(args.dae_dir, top_k_list, pattern=args.dae_pattern)
    else:
        print(f"DAE directory not found: {args.dae_dir}")

    # Autoencoder
    if os.path.exists(args.ae_dir):
        results['AE_cVAE'] = evaluate_consistency(args.ae_dir, top_k_list, pattern=args.ae_pattern)
    else:
        print(f"AE directory not found: {args.ae_dir}")

    # Summary table
    summary_df = pd.DataFrame(results).T
    summary_df = summary_df[top_k_list]
    summary_df.index.name = 'Method'
    summary_df.columns = [f'Top_{k}' for k in top_k_list]
    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, 'consistency_summary.csv')
    summary_df.to_csv(out_csv)
    print("\n=== Consistency Summary (Jaccard index) ===")
    print(summary_df.round(4))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()