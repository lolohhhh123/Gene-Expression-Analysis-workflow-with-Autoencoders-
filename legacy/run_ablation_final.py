#!/usr/bin/env python3
"""
Ablation experiments for DAE-Lin (fixed version).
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
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from tqdm import tqdm
import argparse
from itertools import combinations
from scipy.stats import spearmanr

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from DAE_v0_2 import load_and_preprocess, DAE_Lin


# ============================================================================
# Non-linear decoder variant
# ============================================================================
class DAE_Lin_NonLinear(nn.Module):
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
        # Non-linear decoder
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
# Training and importance for a single dataset
# ============================================================================
def train_and_importance_variant(model_class, model_kwargs, train_params, file_path, device='cpu', normalize=True):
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

    optimizer = torch.optim.Adam(model.parameters(), lr=train_params['lr'])
    best_val_loss = float('inf')
    best_state = None
    patience_cnt = 0

    for epoch in range(train_params['epochs']):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            recon, logits, _ = model(bx)
            recon_loss = nn.MSELoss(reduction='mean')(recon, bx)
            bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), by)
            if hasattr(model, 'decoder_weight'):
                l1_loss = torch.sum(torch.abs(model.decoder_weight))
            else:
                l1_loss = torch.tensor(0.0, device=device)
            loss = recon_loss + train_params['alpha'] * bce_loss + train_params['beta'] * l1_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                recon, logits, _ = model(bx)
                recon_loss = nn.MSELoss(reduction='mean')(recon, bx)
                bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), by)
                if hasattr(model, 'decoder_weight'):
                    l1_loss = torch.sum(torch.abs(model.decoder_weight))
                else:
                    l1_loss = torch.tensor(0.0, device=device)
                loss = recon_loss + train_params['alpha'] * bce_loss + train_params['beta'] * l1_loss
                val_loss += loss.item()
        val_loss /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict().copy()
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= train_params['patience']:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Extract latent features
    model.eval()
    with torch.no_grad():
        z_list = []
        loader = DataLoader(TensorDataset(X), batch_size=64, shuffle=False)
        for batch in loader:
            xb = batch[0].to(device)
            z = model.encode(xb)
            z_list.append(z.cpu().numpy())
        Z = np.vstack(z_list)  # (n_samples, latent_dim)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(Z, labels)
    latent_imp = rf.feature_importances_

    if hasattr(model, 'decoder_weight'):
        # Linear decoder: use weight matrix
        W = model.decoder_weight.detach().cpu().numpy()  # (input_dim, latent_dim)
        gene_imp = np.sum(np.abs(W) * latent_imp, axis=1)
    else:
        # Non-linear decoder: use linear regression from latent to each gene
        X_np = X.cpu().numpy()
        multi_lr = MultiOutputRegressor(LinearRegression(), n_jobs=-1)
        multi_lr.fit(Z, X_np)
        coefs = np.array([est.coef_ for est in multi_lr.estimators_])  # (n_genes, latent_dim)
        gene_imp = np.sum(np.abs(coefs), axis=1)

    return gene_imp, gene_names


# ============================================================================
# Process a variant across all datasets
# ============================================================================
def process_variant(variant_name, model_class, model_kwargs, train_params, input_dir, output_dir, device='cpu'):
    out_dir = os.path.join(output_dir, variant_name)
    os.makedirs(out_dir, exist_ok=True)

    all_imp = {}          # dataset_name -> Series (gene -> importance)
    all_gene_sets = []    # list of sets of gene names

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
            # Store Series
            s = pd.Series(imp_vals, index=gene_names)
            all_imp[base] = s
            all_gene_sets.append(set(gene_names))
        except Exception as e:
            print(f"Error on {base}: {e}")
            continue

    if not all_imp:
        return None

    # Build global gene set (union of all genes across datasets)
    global_genes = sorted(set.union(*all_gene_sets))
    # Convert each series to a full-length Series with index = global_genes, fill missing with 0
    imp_df_global = pd.DataFrame(index=global_genes)
    for ds, s in all_imp.items():
        imp_df_global[ds] = s.reindex(global_genes, fill_value=0)
    # Cross-dataset ranking (log + Z-score)
    imp_log = np.log1p(imp_df_global)
    z_scores = (imp_log - imp_log.mean()) / imp_log.std(ddof=0)
    z_scores = z_scores.fillna(0)
    final_score = z_scores.mean(axis=1)
    final_rank = final_score.sort_values(ascending=False)
    rank_df = pd.DataFrame({
        'gene': final_rank.index,
        'mean_Z_score': final_rank.values,
        'rank': range(1, len(final_rank)+1)
    })
    rank_df.to_csv(os.path.join(out_dir, "final_ranking.csv"), index=False)
    return rank_df


# ============================================================================
# Evaluation metrics
# ============================================================================
def cross_dataset_consistency(variant_output_dir, top_k_list=[100, 200, 500, 1000]):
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
        for (i, j) in combinations(range(len(top_gene_sets)), 2):
            inter = len(top_gene_sets[i] & top_gene_sets[j])
            union = len(top_gene_sets[i] | top_gene_sets[j])
            if union > 0:
                jaccards.append(inter / union)
        results[top_k] = np.mean(jaccards) if jaccards else 0.0
    return results


def correlation_with_kTotal(ranking_file, kTotal_file):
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
    if os.path.exists(ranking_file):
        rho, p = correlation_with_kTotal(ranking_file, kTotal_file)
        metrics['kTotal_spearman_rho'] = rho
        metrics['kTotal_pvalue'] = p
    return metrics


# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", default="./ablation_results")
    parser.add_argument("--ktotal_file", required=True)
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
            print(f"Variant {name} failed.")
            continue
        variant_dir = os.path.join(args.output_dir, name)
        metrics = evaluate_variant(variant_dir, args.ktotal_file, top_k_list=[100, 200, 500, 1000])
        metrics['variant'] = name
        all_metrics.append(metrics)

    if all_metrics:
        summary_df = pd.DataFrame(all_metrics)
        summary_path = os.path.join(args.output_dir, "ablation_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\nAblation summary saved to {summary_path}")
        print(summary_df)
    else:
        print("No metrics collected.")


if __name__ == "__main__":
    main()