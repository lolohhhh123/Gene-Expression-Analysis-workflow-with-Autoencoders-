#!/usr/bin/env python3
"""
Ablation experiments for DAE-Lin.

Compares:
1. Full model (alpha=1.0, beta=1e-4, linear decoder)
2. No classification loss (alpha=0)
3. No L1 sparsity (beta=0)
4. Non-linear decoder (replace linear with MLP)

For each variant:
- Train on each dataset in input_dir
- Compute cross-dataset gene importance ranking
- Evaluate cross-dataset consistency (Jaccard) and correlation with ADNI kTotal
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm
import argparse
from itertools import combinations
from scipy.stats import spearmanr

# Import base functions and model from DAE_v0.2.py
# Note: Rename your DAE_v0.2.py to DAE_v0_2.py or adjust the import name
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from DAE_v0_2 import load_and_preprocess, DAE_Lin
except ImportError:
    # Fallback for original filename (DAE_v0.2.py with dot)
    import importlib.util
    spec = importlib.util.spec_from_file_location("DAE_v0_2", "DAE_v0.2.py")
    dae_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dae_module)
    load_and_preprocess = dae_module.load_and_preprocess
    DAE_Lin = dae_module.DAE_Lin

# ============================================================================
# 1. Non‑linear decoder variant
# ============================================================================
class DAE_Lin_NonLinear(nn.Module):
    """DAE-Lin with non-linear decoder (MLP) instead of linear matrix."""
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128, 64], decoder_hidden=[64, 128], dropout=0.2):
        super().__init__()
        self.latent_dim = latent_dim
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # Non-linear decoder (MLP)
        dec_layers = []
        prev = latent_dim
        for h_dim in decoder_hidden:
            dec_layers.append(nn.Linear(prev, h_dim))
            dec_layers.append(nn.ReLU())
            prev = h_dim
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        self.classifier = nn.Linear(latent_dim, 1)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        logits = self.classifier(z)
        return recon, logits, z


# ============================================================================
# 2. Training and importance computation for a given variant
# ============================================================================
def train_variant(model, train_loader, val_loader, device, epochs, lr, alpha, beta, patience):
    """Train a model variant with given hyperparameters."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_loss = float('inf')
    best_state = None
    wait = 0
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            recon, logits, _ = model(bx)
            # L1 loss only if model has decoder_weight (linear decoder)
            if hasattr(model, 'decoder_weight'):
                l1_loss = torch.sum(torch.abs(model.decoder_weight))
            else:
                l1_loss = torch.tensor(0.0, device=device)
            recon_loss = nn.MSELoss(reduction='mean')(recon, bx)
            bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), by)
            total_loss = recon_loss + alpha * bce_loss + beta * l1_loss
            total_loss.backward()
            optimizer.step()
            train_loss += total_loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                recon, logits, _ = model(bx)
                if hasattr(model, 'decoder_weight'):
                    l1_loss = torch.sum(torch.abs(model.decoder_weight))
                else:
                    l1_loss = torch.tensor(0.0, device=device)
                recon_loss = nn.MSELoss(reduction='mean')(recon, bx)
                bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), by)
                loss = recon_loss + alpha * bce_loss + beta * l1_loss
                val_loss += loss.item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict().copy()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model

def train_and_importance_variant(model_class, model_kwargs, train_params, file_path, device='cpu', normalize=True):
    """Train a model on a single dataset and return gene importance scores."""
    data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
    X = torch.tensor(data, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    n_total = len(X)
    n_val = max(1, int(0.2 * n_total))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(TensorDataset(X, y), [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    input_dim = data.shape[1]
    model = model_class(**model_kwargs, input_dim=input_dim).to(device)
    model = train_variant(model, train_loader, val_loader, device,
                          epochs=train_params['epochs'],
                          lr=train_params['lr'],
                          alpha=train_params['alpha'],
                          beta=train_params['beta'],
                          patience=train_params['patience'])

    # Compute gene importance
    model.eval()
    with torch.no_grad():
        z_list = []
        loader = DataLoader(TensorDataset(X), batch_size=64, shuffle=False)
        for batch in loader:
            xb = batch[0].to(device)
            z = model.encode(xb)
            z_list.append(z.cpu().numpy())
        Z = np.vstack(z_list)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(Z, labels)
    latent_imp = rf.feature_importances_

    if hasattr(model, 'decoder_weight'):
        # Linear decoder: |W| * latent_imp
        W = model.decoder_weight.detach().cpu().numpy()
        gene_imp = np.sum(np.abs(W) * latent_imp, axis=1)
    else:
        # Non-linear decoder: use first linear layer weights as proxy
        first_linear = None
        for m in model.decoder.modules():
            if isinstance(m, nn.Linear):
                first_linear = m
                break
        if first_linear is not None:
            W_proxy = first_linear.weight.detach().cpu().numpy().T  # (input_dim, hidden)
            # Use average absolute weight across hidden units
            gene_imp = np.mean(np.abs(W_proxy), axis=1)
        else:
            # Fallback: uniform importance (should not happen)
            gene_imp = np.ones(input_dim)

    return gene_imp, gene_names


def process_variant(variant_name, model_class, model_kwargs, train_params, input_dir, output_dir, device='cpu'):
    """Run variant on all datasets, compute rankings."""
    out_dir = os.path.join(output_dir, variant_name)
    os.makedirs(out_dir, exist_ok=True)
    all_imp = {}
    files = glob.glob(os.path.join(input_dir, "*.csv")) + glob.glob(os.path.join(input_dir, "*.xlsx"))
    for f in tqdm(files, desc=f"Processing {variant_name}"):
        base = os.path.splitext(os.path.basename(f))[0]
        try:
            imp_vals, gene_names = train_and_importance_variant(
                model_class, model_kwargs, train_params, f, device=device, normalize=True
            )
            # Save per-dataset importance
            imp_df = pd.DataFrame({'gene': gene_names, 'importance': imp_vals})
            imp_df.to_csv(os.path.join(out_dir, f"{base}_importance.csv"), index=False)
            all_imp[base] = pd.Series(imp_vals, index=gene_names)
        except Exception as e:
            print(f"Error on {base}: {e}")
            continue

    if not all_imp:
        return None

    # Cross-dataset ranking
    imp_all = pd.DataFrame(all_imp).fillna(0)
    imp_log = np.log1p(imp_all)
    z_scores = (imp_log - imp_log.mean()) / imp_log.std(ddof=0)
    z_scores = z_scores.fillna(0)
    final_score = z_scores.mean(axis=1)
    final_rank = final_score.sort_values(ascending=False)
    rank_df = pd.DataFrame({
        'gene': final_rank.index,
        'mean_Z_score': final_rank.values,
        'rank': range(1, len(final_rank)+1)
    })
    rank_path = os.path.join(out_dir, "final_ranking.csv")
    rank_df.to_csv(rank_path, index=False)
    return rank_df


# ============================================================================
# 3. Evaluation metrics
# ============================================================================
def cross_dataset_consistency(variant_output_dir, top_k_list=[100, 200, 500, 1000]):
    """Compute mean Jaccard similarity across datasets for each top_k."""
    imp_files = glob.glob(os.path.join(variant_output_dir, "*_importance.csv"))
    if len(imp_files) < 2:
        return {}
    results = {}
    for top_k in top_k_list:
        top_gene_sets = []
        for f in imp_files:
            df = pd.read_csv(f)
            gene_col = df.columns[0]
            imp_col = df.columns[1]
            df_sorted = df.sort_values(by=imp_col, ascending=False)
            top_genes = set(df_sorted.head(top_k)[gene_col])
            top_gene_sets.append(top_genes)
        jaccards = []
        for i, j in combinations(range(len(top_gene_sets)), 2):
            inter = len(top_gene_sets[i] & top_gene_sets[j])
            union = len(top_gene_sets[i] | top_gene_sets[j])
            if union > 0:
                jaccards.append(inter / union)
        results[top_k] = np.mean(jaccards) if jaccards else 0.0
    return results

def correlation_with_kTotal(ranking_file, kTotal_file):
    """Compute Spearman correlation between mean_Z_score and kTotal."""
    rank_df = pd.read_csv(ranking_file)
    kt_df = pd.read_csv(kTotal_file)
    rank_df['gene'] = rank_df['gene'].str.upper()
    kt_df['Gene'] = kt_df['Gene'].str.upper()
    merged = pd.merge(rank_df, kt_df[['Gene', 'kTotal']], left_on='gene', right_on='Gene', how='inner')
    if len(merged) == 0:
        return np.nan, np.nan
    rho, p = spearmanr(merged['mean_Z_score'], merged['kTotal'])
    return rho, p

def evaluate_variant(variant_output_dir, kTotal_file, top_k_list=[100, 200, 500, 1000]):
    metrics = {}
    consistency = cross_dataset_consistency(variant_output_dir, top_k_list)
    for k, v in consistency.items():
        metrics[f'consistency_top{k}'] = v
    ranking_file = os.path.join(variant_output_dir, "final_ranking.csv")
    if os.path.exists(ranking_file) and kTotal_file is not None:
        rho, p = correlation_with_kTotal(ranking_file, kTotal_file)
        metrics['kTotal_spearman_rho'] = rho
        metrics['kTotal_pvalue'] = p
    return metrics


# ============================================================================
# 4. Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Directory with expression files (CSV/XLSX)")
    parser.add_argument("--output_dir", default="./ablation_results", help="Root output directory")
    parser.add_argument("--ktotal_file", help="Path to ADNI kTotal CSV file (optional)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[128,64])
    args = parser.parse_args()

    variants = {
        "Full": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": args.latent_dim, "hidden_dims": args.hidden_dims, "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 1e-4, "epochs": args.epochs, "lr": args.lr, "patience": args.patience}
        },
        "No_ClassLoss": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": args.latent_dim, "hidden_dims": args.hidden_dims, "dropout": 0.2},
            "train_params": {"alpha": 0.0, "beta": 1e-4, "epochs": args.epochs, "lr": args.lr, "patience": args.patience}
        },
        "No_L1": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": args.latent_dim, "hidden_dims": args.hidden_dims, "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 0.0, "epochs": args.epochs, "lr": args.lr, "patience": args.patience}
        },
        "NonLinearDecoder": {
            "model_class": DAE_Lin_NonLinear,
            "model_kwargs": {"latent_dim": args.latent_dim, "hidden_dims": args.hidden_dims,
                            "decoder_hidden": [64,128], "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 0.0, "epochs": args.epochs, "lr": args.lr, "patience": args.patience}
        }
    }

    all_metrics = []
    for name, cfg in variants.items():
        print(f"\n=== Running variant: {name} ===")
        rank_df = process_variant(
            variant_name=name,
            model_class=cfg["model_class"],
            model_kwargs=cfg["model_kwargs"],
            train_params=cfg["train_params"],
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            device=args.device
        )
        if rank_df is None:
            continue
        metrics = evaluate_variant(
            os.path.join(args.output_dir, name),
            args.ktotal_file,
            top_k_list=[100, 200, 500, 1000]
        )
        metrics['variant'] = name
        all_metrics.append(metrics)

    if all_metrics:
        summary_df = pd.DataFrame(all_metrics)
        summary_path = os.path.join(args.output_dir, "ablation_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print("\nAblation summary saved to", summary_path)
        print(summary_df)
    else:
        print("No variant completed successfully.")

if __name__ == "__main__":
    main()