#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SSAE: Sparse Supervised Autoencoder with Non‑linear Decoder
For interpretable gene importance learning (non-linear decoder + L1 sparsity + classification loss).

Usage:
    python run_SSAE_comparison.py --input_dir /path/to/original --output_dir ./SSAE_results \
        --ktotal_file /path/to/ADNI_kTotal.csv
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from itertools import combinations
from scipy.stats import spearmanr
from tqdm import tqdm

# ------------------------------------------------------------
# 1. Data loading and preprocessing (reused from DAE_v0.2.py)
# ------------------------------------------------------------
def load_and_preprocess(file_path, normalize=True):
    """Load expression data, orient correctly, extract labels, standardize."""
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, index_col=0)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path, index_col=0)
    else:
        raise ValueError("Unsupported file format")

    # Orientation: if many more rows than columns, transpose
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

    # Labels from index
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


# ------------------------------------------------------------
# 2. SSAE Model: Nonlinear decoder + L1 sparsity + classification loss
# ------------------------------------------------------------
class SSAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, encoder_hidden=[128, 64],
                 decoder_hidden=[64, 128], dropout=0.2):
        super(SSAE, self).__init__()
        self.latent_dim = latent_dim

        # Encoder: same as DAE-Lin
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in encoder_hidden:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder: non-linear MLP
        decoder_layers = []
        prev = latent_dim
        for h_dim in decoder_hidden:
            decoder_layers.append(nn.Linear(prev, h_dim))
            decoder_layers.append(nn.ReLU())
            prev = h_dim
        decoder_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

        # Classifier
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

    def get_decoder_first_linear_weight(self):
        """Get the weight matrix of the first linear layer of the decoder.
        Used as a proxy loading matrix for gene importance."""
        for module in self.decoder.modules():
            if isinstance(module, nn.Linear):
                return module.weight.detach().cpu().numpy()  # shape (out_dim, in_dim)
        return None


# ------------------------------------------------------------
# 3. Loss function (with L1 on decoder's first linear layer)
# ------------------------------------------------------------
def loss_function_ssae(recon_x, x, logits, y, model, alpha=1.0, beta=1e-4):
    recon_loss = nn.MSELoss(reduction='mean')(recon_x, x)
    bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), y)

    # L1 penalty on the first linear layer of the decoder
    first_linear = None
    for module in model.decoder.modules():
        if isinstance(module, nn.Linear):
            first_linear = module.weight
            break
    if first_linear is not None:
        l1_loss = torch.sum(torch.abs(first_linear))
    else:
        l1_loss = torch.tensor(0.0, device=x.device)

    total_loss = recon_loss + alpha * bce_loss + beta * l1_loss
    return total_loss, recon_loss, bce_loss, l1_loss


# ------------------------------------------------------------
# 4. Training function
# ------------------------------------------------------------
def train_ssae(model, train_loader, val_loader, device, epochs=200, lr=1e-3,
               alpha=1.0, beta=1e-4, patience=15, verbose=True):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_val_loss = float('inf')
    best_state = None
    wait = 0
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            recon, logits, _ = model(batch_x)
            loss, rl, cl, l1 = loss_function_ssae(recon, batch_x, logits, batch_y,
                                                  model, alpha, beta)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                recon, logits, _ = model(batch_x)
                loss, _, _, _ = loss_function_ssae(recon, batch_x, logits, batch_y,
                                                   model, alpha, beta)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        if verbose and (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict().copy()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ------------------------------------------------------------
# 5. Gene importance computation for SSAE
# ------------------------------------------------------------
def compute_ssae_importance(model, data_tensor, labels, device, n_estimators=100):
    """Extract latent features Z, train Random Forest, then use first linear layer
    weights of decoder as proxy loading matrix to compute gene importance."""
    model.eval()
    with torch.no_grad():
        z_list = []
        loader = DataLoader(TensorDataset(data_tensor), batch_size=64, shuffle=False)
        for batch in loader:
            x_batch = batch[0].to(device)
            z = model.encode(x_batch)
            z_list.append(z.cpu().numpy())
        Z = np.vstack(z_list)

    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(Z, labels.cpu().numpy().ravel())
    latent_importance = rf.feature_importances_

    # Get first linear layer weight matrix of decoder (shape: out_dim, in_dim)
    W_first = model.get_decoder_first_linear_weight()
    if W_first is None:
        # Fallback: treat decoder as black box, use random forest importance only
        gene_importance = np.ones(data_tensor.shape[1])
    else:
        n_genes = data_tensor.shape[1]
        n_latent = model.latent_dim
        model.eval()
        with torch.no_grad():
            Z = model.encode(data_tensor.to(device))  # (n_samples, latent_dim)
        jacobian = np.zeros((n_genes, n_latent))
        for j in range(n_latent):
            # Create a copy of Z that requires grad
            Z_var = Z.clone().detach().requires_grad_(True)
            recon = model.decode(Z_var)  # (n_samples, n_genes)
            grad_list = []
            for g in range(n_genes):
                # Gradient of recon[:, g] w.r.t Z_var
                grad_g = torch.autograd.grad(recon[:, g].sum(), Z_var, retain_graph=True, allow_unused=True)[0]
                if grad_g is not None:
                    # grad_g shape (n_samples, latent_dim), take mean over samples and absolute value for dimension j
                    grad_g_abs = grad_g[:, j].abs().mean().item()
                else:
                    grad_g_abs = 0.0
                grad_list.append(grad_g_abs)
            jacobian[:, j] = np.array(grad_list)
        # Now jacobian[gene, latent] gives approximate sensitivity.
        gene_importance = np.sum(jacobian * latent_importance, axis=1)
        return gene_importance

    # Fallback uniform
    return np.ones(data_tensor.shape[1])


# ------------------------------------------------------------
# 6. Process single dataset
# ------------------------------------------------------------
def process_ssae_dataset(file_path, output_dir, latent_dim=32, encoder_hidden=[128,64],
                         decoder_hidden=[64,128], epochs=200, lr=1e-3,
                         alpha=1.0, beta=1e-4, patience=15, device='cpu', normalize=True):
    print(f"\nProcessing: {os.path.basename(file_path)}")
    data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
    print(f"Data shape: {data.shape}, samples: {data.shape[0]}, genes: {data.shape[1]}")
    if data.shape[0] < 4:
        print("Skipping: too few samples")
        return None
    # Optionally downsample genes if too many
    max_genes = 20000
    if data.shape[1] > max_genes:
        idx = np.random.choice(data.shape[1], max_genes, replace=False)
        data = data[:, idx]
        gene_names = [gene_names[i] for i in idx]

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
    model = SSAE(input_dim, latent_dim=latent_dim, encoder_hidden=encoder_hidden,
                 decoder_hidden=decoder_hidden, dropout=0.2).to(device)

    model, history = train_ssae(model, train_loader, val_loader, device,
                                epochs=epochs, lr=lr, alpha=alpha, beta=beta,
                                patience=patience, verbose=True)

    # Compute gene importance
    gene_imp = compute_ssae_importance(model, X, y, device)

    # Save
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    imp_df = pd.DataFrame({'gene': gene_names, 'importance': gene_imp})
    imp_df = imp_df.sort_values('importance', ascending=False).reset_index(drop=True)
    out_path = os.path.join(output_dir, f"{base_name}_SSAE_importance.csv")
    imp_df.to_csv(out_path, index=False)
    print(f"Saved importance to {out_path}")
    return imp_df


# ------------------------------------------------------------
# 7. Batch processing and cross-dataset ranking
# ------------------------------------------------------------
def batch_process_ssae(input_dir, output_dir, **kwargs):
    files = glob.glob(os.path.join(input_dir, "*.csv")) + glob.glob(os.path.join(input_dir, "*.xlsx"))
    if not files:
        print(f"No data files found in {input_dir}")
        return
    all_imp = {}
    for f in tqdm(files, desc="Processing SSAE"):
        try:
            imp_df = process_ssae_dataset(f, output_dir, **kwargs)
            if imp_df is None:
                continue
            base = os.path.splitext(os.path.basename(f))[0]
            all_imp[base] = imp_df.set_index('gene')['importance']
        except Exception as e:
            print(f"Error processing {f}: {e}")
            continue

    if not all_imp:
        print("No datasets processed successfully.")
        return

    # Combine importance matrices
    imp_all = pd.DataFrame(all_imp).fillna(0)
    # Log transform + Z-score
    imp_log = np.log1p(imp_all)
    z_scores = (imp_log - imp_log.mean()) / imp_log.std(ddof=0)
    z_scores = z_scores.fillna(0)
    final_score = z_scores.mean(axis=1)
    final_rank = final_score.sort_values(ascending=False)

    final_df = pd.DataFrame({
        'gene': final_rank.index,
        'mean_Z_score': final_rank.values,
        'rank': range(1, len(final_rank)+1)
    })
    final_df.to_csv(os.path.join(output_dir, "final_cross_dataset_ranking_SSAE.csv"), index=False)
    print(f"Cross-dataset ranking saved to {os.path.join(output_dir, 'final_cross_dataset_ranking_SSAE.csv')}")
    return final_df


# ------------------------------------------------------------
# 8. Evaluation metrics (Jaccard consistency, Spearman with kTotal)
# ------------------------------------------------------------
def cross_dataset_consistency_ssae(imp_dir, top_k_list=[100,200,500,1000,2000]):
    imp_files = glob.glob(os.path.join(imp_dir, "*_SSAE_importance.csv"))
    if len(imp_files) < 2:
        return {}
    results = {}
    for top_k in top_k_list:
        top_sets = []
        for f in imp_files:
            df = pd.read_csv(f)
            gene_col = df.columns[0]
            imp_col = df.columns[1]
            df_sorted = df.sort_values(by=imp_col, ascending=False)
            top_genes = set(df_sorted.head(top_k)[gene_col].tolist())
            top_sets.append(top_genes)
        jaccards = []
        for (s1, s2) in combinations(top_sets, 2):
            inter = len(s1 & s2)
            union = len(s1 | s2)
            if union > 0:
                jaccards.append(inter / union)
        results[top_k] = np.mean(jaccards) if jaccards else 0.0
    return results


def correlation_with_ktotal(ranking_file, ktotal_file):
    rank_df = pd.read_csv(ranking_file)
    kt_df = pd.read_csv(ktotal_file)
    # Assume kTotal file has columns: Gene, kTotal
    rank_df['gene'] = rank_df['gene'].str.upper()
    kt_df['Gene'] = kt_df['Gene'].str.upper()
    merged = pd.merge(rank_df, kt_df[['Gene', 'kTotal']], left_on='gene', right_on='Gene', how='inner')
    if len(merged) == 0:
        return np.nan, np.nan
    rho, p = spearmanr(merged['mean_Z_score'], merged['kTotal'])
    return rho, p


def evaluate_ssae(output_dir, ktotal_file):
    print("\n=== Evaluating SSAE ===")
    consistency = cross_dataset_consistency_ssae(output_dir, top_k_list=[100,200,500,1000,2000,5000])
    print("Jaccard consistency:")
    for k, v in consistency.items():
        print(f"  Top-{k}: {v:.4f}")
    ranking_file = os.path.join(output_dir, "final_cross_dataset_ranking_SSAE.csv")
    if os.path.exists(ranking_file):
        rho, p = correlation_with_ktotal(ranking_file, ktotal_file)
        print(f"Spearman correlation with ADNI kTotal: ρ = {rho:.4f}, p = {p:.4e}")
    return consistency, (rho, p)


# ------------------------------------------------------------
# 9. Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="SSAE comparison script")
    parser.add_argument("--input_dir", required=True, help="Directory with expression files (CSV/XLSX)")
    parser.add_argument("--output_dir", default="./SSAE_results", help="Output directory for SSAE results")
    parser.add_argument("--ktotal_file", required=True, help="Path to ADNI kTotal CSV file")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--encoder_hidden", type=int, nargs='+', default=[128,64])
    parser.add_argument("--decoder_hidden", type=int, nargs='+', default=[64,128])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Train SSAE on all datasets and compute cross-dataset ranking
    batch_process_ssae(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        latent_dim=args.latent_dim,
        encoder_hidden=args.encoder_hidden,
        decoder_hidden=args.decoder_hidden,
        epochs=args.epochs,
        lr=args.lr,
        alpha=args.alpha,
        beta=args.beta,
        patience=args.patience,
        device=device,
        normalize=True
    )

    # Evaluate
    evaluate_ssae(args.output_dir, args.ktotal_file)


if __name__ == "__main__":
    main()