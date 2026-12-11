#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_full_comparison.py

Trains both DAE-Lin (original) and FiLM-DAE-Lin (new) on all datasets in input_dir.
For each dataset, saves gene importance CSV.
For each model, computes cross-dataset ranking (log + Z-score).
Outputs a summary comparison table.

Usage:
python run_full_comparison.py --input_dir /path/to/data --output_dir ./full_results
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm
import argparse
from itertools import combinations

# ============================================================================
# 1. Data loading and preprocessing (shared, same as DAE_v0.5)
# ============================================================================
def load_and_preprocess(file_path, normalize=True):
    """Same as in DAE_v0.5: reads CSV/XLSX with first row labels, returns data, labels, gene_names."""
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, index_col=0)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path, index_col=0)
    else:
        raise ValueError("Unsupported file format")

    if df.shape[0] > df.shape[1] * 2:
        df = df.T
        print(f"Transposed: now {df.shape[0]} samples, {df.shape[1]} genes")
    else:
        print(f"Already samples as rows: {df.shape[0]} samples, {df.shape[1]} genes")

    df = df.dropna(axis=0, how='any')
    df = df.dropna(axis=1, how='any')
    df = df.fillna(0)
    df = df.loc[(df != 0).any(axis=1)]

    if df.empty or df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("Empty dataframe after preprocessing (no valid samples/genes)")

    if df.columns.duplicated().any():
        df = df.T.groupby(level=0).mean().T
        print(f"Duplicated gene names merged. New shape: {df.shape}")

    gene_names = df.columns.tolist()
    sample_names = df.index.tolist()

    labels = []
    for name in sample_names:
        name_low = name.lower()
        if 'control' in name_low:
            labels.append(0)
        elif 'ad' in name_low:
            labels.append(1)
        else:
            warnings.warn(f"Sample {name} has ambiguous label, assigning 0")
            labels.append(0)
    labels = np.array(labels, dtype=np.float32)

    if len(labels) == 0:
        raise ValueError("No valid labels extracted")
        
    data = df.values.astype(np.float32)

    if normalize:
        scaler = StandardScaler()
        data = scaler.fit_transform(data)

    print(f"Class distribution: Control={np.sum(labels==0)}, AD={np.sum(labels==1)}")
    return data, labels, gene_names


# ============================================================================
# 2. Model definitions: DAE_Lin (original) and FiLM_DAE_Lin (new)
# ============================================================================
class DAE_Lin(nn.Module):
    """Original DAE-Lin: nonlinear encoder, linear decoder, classifier, L1 sparsity."""
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128,64], dropout=0.2):
        super().__init__()
        self.latent_dim = latent_dim
        encoder_layers = []
        prev = input_dim
        for h in hidden_dims:
            encoder_layers.append(nn.Linear(prev, h))
            encoder_layers.append(nn.BatchNorm1d(h))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout))
            prev = h
        encoder_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder_weight = nn.Parameter(torch.Tensor(input_dim, latent_dim))
        nn.init.xavier_uniform_(self.decoder_weight)
        self.classifier = nn.Linear(latent_dim, 1)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return torch.mm(z, self.decoder_weight.T)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        logits = self.classifier(z)
        return recon, logits, z


# FiLM components (copied from DAE_v0.5)
class FiLMLayer(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, h, gamma, beta):
        return gamma * h + beta


class FiLMGenerator(nn.Module):
    def __init__(self, cond_dim, hidden_dim, hidden_dims_list):
        super().__init__()
        self.hidden_dims_list = hidden_dims_list
        total_output_dim = sum(hidden_dims_list) * 2
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, total_output_dim)
        )

    def forward(self, cond):
        params = self.net(cond)  # (batch, total_output_dim)
        batch = params.size(0)
        outputs = []
        start = 0
        for hdim in self.hidden_dims_list:
            gamma = params[:, start:start+hdim]
            beta  = params[:, start+hdim:start+2*hdim]
            outputs.append((gamma, beta))
            start += 2 * hdim
        return outputs


class FiLM_DAE_Lin(nn.Module):
    """FiLM-DAE-Lin: same as DAE_v0.5, with condition embedding and FiLM on encoder."""
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128,64],
                 cond_dim=2, film_hidden=32, dropout=0.2):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.cond_embedding = nn.Embedding(2, cond_dim)
        self.film_gen = FiLMGenerator(cond_dim, film_hidden, hidden_dims)
        self.encoder_blocks = nn.ModuleList()
        prev_dim = input_dim
        for h_dim in hidden_dims:
            block = nn.ModuleList([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                FiLMLayer(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            self.encoder_blocks.append(block)
            prev_dim = h_dim
        self.to_latent = nn.Linear(hidden_dims[-1], latent_dim)
        self.decoder_weight = nn.Parameter(torch.Tensor(input_dim, latent_dim))
        nn.init.xavier_uniform_(self.decoder_weight)
        self.classifier = nn.Linear(latent_dim, 1)

    def encode(self, x, cond):
        cond_emb = self.cond_embedding(cond.long())
        film_params = self.film_gen(cond_emb)
        h = x
        for i, block in enumerate(self.encoder_blocks):
            h = block[0](h)
            h = block[1](h)
            gamma, beta = film_params[i]
            h = block[2](h, gamma, beta)
            h = block[3](h)
            h = block[4](h)
        z = self.to_latent(h)
        return z

    def decode(self, z):
        return torch.mm(z, self.decoder_weight.T)

    def forward(self, x, cond):
        z = self.encode(x, cond)
        recon = self.decode(z)
        logits = self.classifier(z)
        return recon, logits, z


# ============================================================================
# 3. Shared training and importance functions
# ============================================================================
def loss_function(recon_x, x, logits, y, decoder_weight, alpha=1.0, beta=1e-4):
    recon_loss = nn.MSELoss(reduction='mean')(recon_x, x)
    bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), y)
    l1_loss = torch.sum(torch.abs(decoder_weight))
    total_loss = recon_loss + alpha * bce_loss + beta * l1_loss
    return total_loss, recon_loss, bce_loss, l1_loss


def train_model(model, train_loader, val_loader, device, epochs=200, lr=1e-3,
                alpha=1.0, beta=1e-4, patience=15, verbose=True):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_val_loss = float('inf')
    best_state = None
    wait = 0
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            if isinstance(batch, (list, tuple)):
                bx, by = batch[0], batch[1]
            else:
                bx, by = batch, batch  # fallback
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            if hasattr(model, 'cond_embedding'):  # FiLM model needs condition
                recon, logits, _ = model(bx, by)
            else:
                recon, logits, _ = model(bx)
            loss, _, _, _ = loss_function(recon, bx, logits, by,
                                          model.decoder_weight, alpha, beta)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                bx, by = batch[0], batch[1]
                bx, by = bx.to(device), by.to(device)
                if hasattr(model, 'cond_embedding'):
                    recon, logits, _ = model(bx, by)
                else:
                    recon, logits, _ = model(bx)
                loss, _, _, _ = loss_function(recon, bx, logits, by,
                                              model.decoder_weight, alpha, beta)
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
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def compute_gene_importance(model, data_tensor, labels, device, n_estimators=100):
    model.eval()
    with torch.no_grad():
        z_list = []
        loader = DataLoader(TensorDataset(data_tensor, labels), batch_size=64, shuffle=False)
        for batch in loader:
            bx, by = batch[0], batch[1]
            bx, by = bx.to(device), by.to(device)
            if hasattr(model, 'cond_embedding'):
                z = model.encode(bx, by)
            else:
                z = model.encode(bx)
            z_list.append(z.cpu().numpy())
        Z = np.vstack(z_list)
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(Z, labels.cpu().numpy().ravel())
    latent_imp = rf.feature_importances_
    W = model.decoder_weight.detach().cpu().numpy()
    gene_imp = np.sum(np.abs(W) * latent_imp, axis=1)
    return gene_imp, latent_imp, Z


def process_dataset_for_model(file_path, model_class, model_kwargs, train_params,
                              output_dir, device='cpu'):
    """Train a single model on one dataset and save importance."""
    try:
        data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None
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
    model = model_class(input_dim=input_dim, **model_kwargs).to(device)

    model = train_model(model, train_loader, val_loader, device,
                        epochs=train_params['epochs'], lr=train_params['lr'],
                        alpha=train_params['alpha'], beta=train_params['beta'],
                        patience=train_params['patience'], verbose=False)

    gene_imp, _, _ = compute_gene_importance(model, X, y, device)

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    os.makedirs(output_dir, exist_ok=True)
    imp_df = pd.DataFrame({'gene': gene_names, 'importance': gene_imp})
    imp_df = imp_df.sort_values('importance', ascending=False).reset_index(drop=True)
    out_path = os.path.join(output_dir, f"{base_name}_importance.csv")
    imp_df.to_csv(out_path, index=False)
    return out_path


# ============================================================================
# 4. Cross-dataset ranking
# ============================================================================
def compute_cross_dataset_ranking(importance_dir, output_rank_file):
    files = glob.glob(os.path.join(importance_dir, "*_importance.csv"))
    if not files:
        return None
    all_imp = {}
    for f in files:
        df = pd.read_csv(f)
        base = os.path.basename(f).replace('_importance.csv', '')
        all_imp[base] = df.set_index('gene')['importance']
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
    rank_df.to_csv(output_rank_file, index=False)
    return rank_df


# ============================================================================
# 5. Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Directory with data files")
    parser.add_argument("--output_dir", default="./full_comparison", help="Root output dir")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[128,64])
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Model configurations
    models = {
        "DAE_Lin": {
            "class": DAE_Lin,
            "kwargs": {"latent_dim": args.latent_dim, "hidden_dims": args.hidden_dims, "dropout": 0.2},
            "train_params": {"epochs": args.epochs, "lr": args.lr, "alpha": 1.0, "beta": 1e-4, "patience": args.patience}
        },
        "FiLM_DAE_Lin": {
            "class": FiLM_DAE_Lin,
            "kwargs": {"latent_dim": args.latent_dim, "hidden_dims": args.hidden_dims, "cond_dim": 2, "film_hidden": 32, "dropout": 0.2},
            "train_params": {"epochs": args.epochs, "lr": args.lr, "alpha": 1.0, "beta": 1e-4, "patience": args.patience}
        }
    }

    # Create output directories
    base_dir = args.output_dir
    os.makedirs(base_dir, exist_ok=True)

    # Process each dataset for each model
    files = glob.glob(os.path.join(args.input_dir, "*.csv")) + glob.glob(os.path.join(args.input_dir, "*.xlsx"))
    print(f"Found {len(files)} datasets.")

    for model_name, cfg in models.items():
        print(f"\n=== Processing all datasets with {model_name} ===")
        model_dir = os.path.join(base_dir, model_name, "importance")
        os.makedirs(model_dir, exist_ok=True)

        for f in tqdm(files, desc=f"Training {model_name}"):
            try:
                process_dataset_for_model(
                    f, cfg["class"], cfg["kwargs"], cfg["train_params"],
                    model_dir, device=device
                )
            except Exception as e:
                print(f"Error on {f}: {e}")
                continue

        # Compute cross-dataset ranking
        rank_file = os.path.join(base_dir, model_name, "final_ranking.csv")
        rank_df = compute_cross_dataset_ranking(model_dir, rank_file)
        if rank_df is not None:
            print(f"Saved ranking for {model_name} to {rank_file}")

    # Load both rankings for comparison
    dae_rank = pd.read_csv(os.path.join(base_dir, "DAE_Lin", "final_ranking.csv"))
    film_rank = pd.read_csv(os.path.join(base_dir, "FiLM_DAE_Lin", "final_ranking.csv"))

    # Compare top genes
    top_k = 100
    dae_top = set(dae_rank.head(top_k)['gene'])
    film_top = set(film_rank.head(top_k)['gene'])
    overlap = dae_top & film_top

    summary = {
        "Model": ["DAE_Lin", "FiLM_DAE_Lin"],
        "Top_100_genes": [dae_rank.head(100)['gene'].tolist(), film_rank.head(100)['gene'].tolist()],
        "Jaccard_Overlap": [len(overlap)/top_k, len(overlap)/top_k]  # same for both
    }
    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(base_dir, "comparison_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nComparison summary saved to {summary_path}")
    print(f"Jaccard overlap of top {top_k} genes: {len(overlap)/top_k:.3f}")

    # Additionally, save overlap gene list
    overlap_df = pd.DataFrame(list(overlap), columns=['gene'])
    overlap_df.to_csv(os.path.join(base_dir, "overlap_top100.csv"), index=False)

    print("\nDone. Results are organized as:")
    print(f"  {base_dir}/DAE_Lin/importance/         (per-dataset importance)")
    print(f"  {base_dir}/DAE_Lin/final_ranking.csv   (cross-dataset ranking)")
    print(f"  {base_dir}/FiLM_DAE_Lin/importance/")
    print(f"  {base_dir}/FiLM_DAE_Lin/final_ranking.csv")
    print(f"  {base_dir}/comparison_summary.csv")
    print(f"  {base_dir}/overlap_top100.csv")


if __name__ == "__main__":
    main()