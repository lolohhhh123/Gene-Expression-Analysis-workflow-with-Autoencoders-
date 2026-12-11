#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sensitivity analysis of DAE-Lin hyperparameters α and β (CPU-only, sequential).
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from tqdm import tqdm

# Force CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''
DEVICE = 'cpu'

# Import DAE-Lin components
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

# Import your existing functions
import sys
sys.path.append(os.path.dirname(__file__))
from DAE_v0_2 import load_and_preprocess, DAE_Lin, train_model, compute_gene_importance


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
# Paths: raw data directory (use a subset of datasets for speed)
DATA_DIR = "/home/hong/GAN/original"   # adjust
# Subset: take up to N datasets (e.g., 5 representative ones, or all small ones)
MAX_DATASETS = 10   # for sensitivity scan; can increase

# Parameter ranges
ALPHA_VALS = [0.1, 0.5, 1.0, 2.0, 5.0]
BETA_VALS  = [1e-5, 1e-4, 1e-3, 1e-2]

# Fixed latent dimension
LATENT_DIM = 32
EPOCHS = 100          # reduced for speed
PATIENCE = 10
BATCH_SIZE = 32
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

OUTPUT_DIR = "/home/hong/GAN/DAEvsVAE/DAE_sensitivity_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Helper: train DAE-Lin on a dataset and return gene importance Series (CPU)
# ------------------------------------------------------------
def run_dae_lin_on_dataset(file_path, alpha, beta):
    try:
        data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
        X = torch.tensor(data, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.float32)
        n_total = len(X)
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
# Load datasets (subset)
# ------------------------------------------------------------
def get_dataset_files(data_dir, max_files=MAX_DATASETS):
    files = glob.glob(os.path.join(data_dir, "*.csv")) + glob.glob(os.path.join(data_dir, "*.xlsx"))
    return files[:max_files] if len(files) > max_files else files

dataset_files = get_dataset_files(DATA_DIR, MAX_DATASETS)
print(f"Using {len(dataset_files)} datasets: {[os.path.basename(f) for f in dataset_files]}")

# ------------------------------------------------------------
# Evaluate stability for a given (alpha, beta) combination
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
    
    # Cross-dataset Z-score ranking
    df_imp = pd.DataFrame(importance_dict).fillna(0)
    df_log = np.log1p(df_imp)
    df_z = (df_log - df_log.mean()) / df_log.std(ddof=0)
    df_z = df_z.fillna(0)
    avg_z = df_z.mean(axis=1)
    
    # Pairwise Jaccard among datasets' own top-k genes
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
    print(f"Running {len(param_combos)} parameter combinations sequentially on {len(dataset_files)} datasets...")
    results = []
    for a, b in tqdm(param_combos):
        jac = evaluate_stability(a, b, dataset_files, top_k=200)
        results.append(jac)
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
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt='.4f', cmap='viridis', cbar_kws={'label': 'Jaccard consistency'})
    plt.title('DAE-Lin Stability (Top-200)\nEffect of α and β')
    plt.xlabel('β (L1 weight)')
    plt.ylabel('α (classification loss weight)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_heatmap.png'), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_heatmap.pdf'))
    plt.show()

# ------------------------------------------------------------
# Log-transformation analysis
# ------------------------------------------------------------
def examine_log_transform():
    alpha, beta = 1.0, 1e-4
    for f in dataset_files[:1]:
        s = run_dae_lin_on_dataset(f, alpha, beta)
        if s is None:
            return
        raw = s.values
        log_vals = np.log1p(raw)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].hist(raw, bins=50, alpha=0.7, color='blue')
        axes[0].set_title('Raw importance scores')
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
    print("Starting sensitivity analysis (CPU, sequential)...")
    df = run_parameter_scan()
    df.to_csv(os.path.join(OUTPUT_DIR, 'sensitivity_results.csv'), index=False)
    plot_sensitivity(df)
    examine_log_transform()