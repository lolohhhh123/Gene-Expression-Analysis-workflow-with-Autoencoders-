#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sensitivity analysis of DAE-Lin hyperparameters α and β.
Uses only datasets that preprocess successfully.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
import sys

# Force CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''
DEVICE = 'cpu'

# Add current directory to path
sys.path.append(os.path.dirname(__file__))

# Import preprocessing and model (assuming DAE_v0_2.py is in the same directory)
# We'll copy the needed functions to avoid import issues if needed.
from DAE_v0_2 import load_and_preprocess, DAE_Lin, train_model, compute_gene_importance

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
DATA_DIR = "/home/hong/GAN/original"
# Manually specify datasets that are known to work (based on earlier runs)
# Use datasets that have been successfully processed before (e.g., from your previous baseline runs)
# Let's filter files that are not problematic: GSE4227, GSE4226, GSE15222, GDS2601, etc.
def get_valid_datasets(data_dir):
    all_files = glob.glob(os.path.join(data_dir, "*.csv")) + glob.glob(os.path.join(data_dir, "*.xlsx"))
    # List of problematic ones (based on error messages)
    problematic = ['GSE37264.csv', 'GSE193391.csv', 'GSE122063.csv', 'GSE117585.csv', 'GSE29378.csv', 'GSE93885.csv','GSE13214.csv']
    valid = [f for f in all_files if os.path.basename(f) not in problematic]
    # Also filter out files that are too large (e.g., > 500,000 genes)
    valid = [f for f in valid if os.path.getsize(f) < 500 * 1024 * 1024]  # < 500MB
    return valid[:5]  # Use up to 5 datasets

dataset_files = get_valid_datasets(DATA_DIR)
print(f"Using {len(dataset_files)} datasets: {[os.path.basename(f) for f in dataset_files]}")

ALPHA_VALS = [0.1, 0.5, 1.0, 2.0, 5.0]
BETA_VALS = [1e-5, 1e-4, 1e-3, 1e-2]
LATENT_DIM = 32
EPOCHS = 100  # reduced for speed
PATIENCE = 10
BATCH_SIZE = 32
OUTPUT_DIR = "./sensitivity_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Modified run function with robust error handling
# ------------------------------------------------------------
def run_dae_lin_on_dataset(file_path, alpha, beta):
    try:
        data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
        # Check if data is empty
        if data.shape[0] == 0 or data.shape[1] == 0:
            print(f"Skipping {os.path.basename(file_path)}: empty after preprocessing")
            return None
        # If too many genes, downsample for speed (optional)
        max_genes = 20000
        if data.shape[1] > max_genes:
            # Randomly select max_genes
            idx = np.random.choice(data.shape[1], max_genes, replace=False)
            data = data[:, idx]
            gene_names = [gene_names[i] for i in idx]
        X = torch.tensor(data, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.float32)
        n_total = len(X)
        if n_total < 4:
            print(f"Skipping {os.path.basename(file_path)}: too few samples ({n_total})")
            return None
        n_val = max(1, int(0.2 * n_total))
        n_train = n_total - n_val
        train_ds, val_ds = random_split(TensorDataset(X, y), [n_train, n_val],
                                        generator=torch.Generator().manual_seed(42))
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
        input_dim = data.shape[1]
        model = DAE_Lin(input_dim, latent_dim=LATENT_DIM).to(DEVICE)
        model, _ = train_model(model, train_loader, val_loader, DEVICE,
                               epochs=EPOCHS, alpha=alpha, beta=beta,
                               patience=PATIENCE, verbose=False)
        imp, _, _ = compute_gene_importance(model, X, y, DEVICE)
        return pd.Series(imp, index=gene_names)
    except Exception as e:
        print(f"Error on {os.path.basename(file_path)} (α={alpha}, β={beta}): {e}")
        return None

# ------------------------------------------------------------
# Evaluate stability for a given (alpha, beta)
# ------------------------------------------------------------
def evaluate_stability(alpha, beta, dataset_files, top_k=200):
    importance_dict = {}
    for f in dataset_files:
        s = run_dae_lin_on_dataset(f, alpha, beta)
        if s is None:
            return np.nan
        base = os.path.splitext(os.path.basename(f))[0]
        importance_dict[base] = s
    if len(importance_dict) < 2:
        return np.nan
    # Cross-dataset Z-score aggregation
    df_imp = pd.DataFrame(importance_dict).fillna(0)
    df_log = np.log1p(df_imp)
    df_z = (df_log - df_log.mean()) / df_log.std(ddof=0)
    df_z = df_z.fillna(0)
    # Pairwise Jaccard among datasets' own top-k genes (for stability)
    all_sets = []
    for col in importance_dict:
        top_genes = importance_dict[col].sort_values(ascending=False).head(top_k).index
        all_sets.append(set(top_genes))
    jaccards = []
    for (s1, s2) in combinations(all_sets, 2):
        inter = len(s1 & s2)
        union = len(s1 | s2)
        if union > 0:
            jaccards.append(inter / union)
    return np.mean(jaccards) if jaccards else 0.0

# ------------------------------------------------------------
# Parameter scan (sequential)
# ------------------------------------------------------------
def run_parameter_scan():
    param_combos = [(a, b) for a in ALPHA_VALS for b in BETA_VALS]
    print(f"Running {len(param_combos)} parameter combinations on {len(dataset_files)} datasets...")
    results = []
    for a, b in tqdm(param_combos):
        jac = evaluate_stability(a, b, dataset_files, top_k=200)
        results.append(jac)
        print(f"α={a}, β={b} -> Jaccard = {jac}")
    df = pd.DataFrame(param_combos, columns=['alpha', 'beta'])
    df['jaccard'] = results
    return df

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
def plot_sensitivity(df):
    df_clean = df.dropna()
    if df_clean.empty:
        print("No valid results to plot.")
        return
    pivot = df_clean.pivot(index='alpha', columns='beta', values='jaccard')
    # Ensure correct dtype
    pivot = pivot.astype(float)
    # Plot heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt='.4f', cmap='viridis', cbar_kws={'label': 'Jaccard'})
    plt.title('DAE-Lin Stability (Top-200 cross-dataset)')
    plt.xlabel('β (L1 penalty)')
    plt.ylabel('α (classification loss)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_heatmap.png'), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_heatmap.pdf'))
    plt.show()
    # Line plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for b in BETA_VALS:
        sub = df_clean[df_clean['beta'] == b]
        axes[0].plot(sub['alpha'], sub['jaccard'], marker='o', label=f'β={b}')
    axes[0].set_xlabel('α')
    axes[0].set_ylabel('Jaccard')
    axes[0].set_title('Varying α')
    axes[0].legend()
    axes[0].set_xscale('log')
    for a in ALPHA_VALS:
        sub = df_clean[df_clean['alpha'] == a]
        axes[1].plot(sub['beta'], sub['jaccard'], marker='s', label=f'α={a}')
    axes[1].set_xlabel('β')
    axes[1].set_ylabel('Jaccard')
    axes[1].set_title('Varying β')
    axes[1].legend()
    axes[1].set_xscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_lines.png'), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_lines.pdf'))
    plt.show()

# ------------------------------------------------------------
# Log-transformation analysis
# ------------------------------------------------------------
def examine_log_transform():
    alpha, beta = 1.0, 1e-4
    for f in dataset_files[:1]:
        s = run_dae_lin_on_dataset(f, alpha, beta)
        if s is None:
            print("Could not run log-transform analysis")
            return
        raw = s.values
        log_vals = np.log1p(raw)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].hist(raw, bins=50, alpha=0.7, color='blue')
        axes[0].set_title('Raw importance')
        axes[1].hist(log_vals, bins=50, alpha=0.7, color='green')
        axes[1].set_title('log1p(importance)')
        from scipy import stats
        sample = log_vals[~np.isnan(log_vals)][:5000]
        if len(sample) > 0:
            stats.probplot(sample, dist="norm", plot=axes[2])
            axes[2].set_title('Q-Q plot (log1p)')
        plt.suptitle('Effect of log-transformation')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'log_transform_effect.png'), dpi=300)
        plt.show()
        from scipy.stats import skew
        print(f"Raw skewness: {skew(raw):.2f} | Log1p skewness: {skew(log_vals):.2f}")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":
    if len(dataset_files) == 0:
        print("No valid datasets found. Exiting.")
        sys.exit(1)
    print("Starting sensitivity analysis (CPU, sequential)...")
    df = run_parameter_scan()
    df.to_csv(os.path.join(OUTPUT_DIR, 'sensitivity_results.csv'), index=False)
    plot_sensitivity(df)
    examine_log_transform()