#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DAE-Lin: Condition-Driven Discriminative Autoencoder with Linear Decoder
and Feature-wise Linear Modulation (FiLM) on the encoder.

Input: Single CSV/XLSX file with genes as rows, samples as columns.
Output: CSV file with gene importance scores (ranked by Random Forest importance).
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm
import argparse
from sklearn.preprocessing import StandardScaler
# ------------------------------
# 1. Data loading and preprocessing
# ------------------------------
def load_and_preprocess(file_path, normalize=True):
    """
    Read data, automatically detect orientation, handle duplicate gene names,
    return (data, labels, gene_names).
    Supports two formats:
    1. First row contains sample labels (0/1), first column contains gene names.
    2. Conventional format: rows are samples, columns are genes.
    """
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, index_col=0)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path, index_col=0)
    else:
        raise ValueError("Unsupported file format")

    # Extract sample labels (first row of data)
    if df.shape[0] > 0:
        sample_labels_row = df.iloc[0, :].values
        df = df.iloc[1:, :]
    else:
        raise ValueError("Empty file")

    labels = []
    for col in df.columns:
        col_str = str(col).lower()
        if 'hed' in col_str or 'control' in col_str:
            labels.append(0.0)
        elif 'mod' in col_str or 'model' in col_str:
            labels.append(1.0)
        else:
            try:
                val = float(col)
                labels.append(1.0 if val == 1 else 0.0)
            except:
                print(f"Warning：Cannot determine column name from label '{col}' ，set Column name as 0")
                labels.append(0.0)
    labels = np.array(labels, dtype=np.float32)

    # Transpose: rows as samples, columns as genes
    df = df.T
    print(f"Samples as rows: {df.shape[0]} samples, {df.shape[1]} genes")

    # Clean: drop rows/columns that are all NaN, fill remaining NaN with 0
    df = df.dropna(axis=0, how='any')
    df = df.dropna(axis=1, how='any')
    df = df.fillna(0)

    # Handle duplicate gene names (column names)
    if df.columns.duplicated().any():
        df = df.T.groupby(level=0).mean().T
        print(f"Duplicated gene names merged. New shape: {df.shape}")

    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("Empty after preprocessing")

    gene_names = df.columns.tolist()
    data = df.values.astype(np.float32)

    if len(labels) != data.shape[0]:
        print(f"Warning：Number of Labels {len(labels)} != Number of samples {data.shape[0]}，try to extract from index")
        labels = []
        for idx in df.index:
            idx_str = str(idx).lower()
            if 'hed' in idx_str or 'control' in idx_str:
                labels.append(0.0)
            elif 'mod' in idx_str or 'model' in idx_str:
                labels.append(1.0)
            else:
                labels.append(0.0)
        labels = np.array(labels, dtype=np.float32)

    if normalize:
        scaler = StandardScaler()
        data = scaler.fit_transform(data)

    print(f"Class distribution: Hed={np.sum(labels==0)}, Mod={np.sum(labels==1)}")
    return data, labels, gene_names


# ------------------------------
# 2. FiLM Layer and FiLM Generator
# ------------------------------
class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation layer."""
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, h, gamma, beta):
        return gamma * h + beta


class FiLMGenerator(nn.Module):
    def __init__(self, cond_dim, hidden_dim, hidden_dims_list):
        super().__init__()
        self.hidden_dims_list = hidden_dims_list
        num_layers = len(hidden_dims_list)
        total_output_dim = sum(hidden_dims_list) * 2
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, total_output_dim)
        )

    def forward(self, cond):
        params = self.net(cond)
        batch = params.size(0)
        outputs = []
        start = 0
        for hdim in self.hidden_dims_list:
            gamma = params[:, start:start+hdim]
            beta  = params[:, start+hdim:start+2*hdim]
            outputs.append((gamma, beta))
            start += 2 * hdim
        return outputs


# ------------------------------
# 3. DAE-Lin Model
# ------------------------------
class DAE_Lin(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128, 64],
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


# ------------------------------
# 4. Loss function
# ------------------------------
def loss_function(recon_x, x, logits, y, decoder_weight, alpha=1.0, beta=1e-4):
    recon_loss = nn.MSELoss(reduction='mean')(recon_x, x)
    bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), y)
    l1_loss = torch.sum(torch.abs(decoder_weight))
    total_loss = recon_loss + alpha * bce_loss + beta * l1_loss
    return total_loss, recon_loss, bce_loss, l1_loss


# ------------------------------
# 5. Training function
# ------------------------------
def train_model(model, train_loader, val_loader, device, epochs=200, lr=1e-3,
                alpha=1.0, beta=1e-4, patience=15, verbose=True):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    #best_val_loss = float('inf')
    best_loss = float('inf')
    best_state = None
    wait = 0
    history = {'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            recon, logits, _ = model(batch_x, batch_y)
            loss, rl, cl, l1 = loss_function(recon, batch_x, logits, batch_y,
                                             model.decoder_weight, alpha, beta)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        #model.eval()
        val_loss = None
        if val_loss is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    recon, logits, _ = model(batch_x, batch_y)
                    loss, _, _, _ = loss_function(recon, batch_x, logits, batch_y,
                                                  model.decoder_weight, alpha, beta)
                    val_loss += loss.item()
            val_loss /= len(val_loader)           
            history['val_loss'].append(val_loss)
            current_loss = val_loss
        else:
            current_loss = train_loss
            history['val_loss'].append(np.nan)

        history['train_loss'].append(train_loss)

        if verbose and (epoch+1) % 20 == 0:
            val_info = f"Val Loss: {val_loss:.4f}" if val_loss is not None else ""
            print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f} | {val_info}")

        if current_loss < best_loss:
            best_loss = current_loss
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


# ------------------------------
# 6. Gene importance computation
# ------------------------------
def compute_gene_importance(model, data_tensor, labels, device, n_estimators=100):
    model.eval()
    with torch.no_grad():
        z_list = []
        loader = DataLoader(TensorDataset(data_tensor, labels), batch_size=64, shuffle=False)
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            z = model.encode(batch_x, batch_y)
            z_list.append(z.cpu().numpy())
        Z = np.vstack(z_list)

    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(Z, labels.cpu().numpy().ravel())
    latent_importance = rf.feature_importances_

    W = model.decoder_weight.detach().cpu().numpy()
    gene_importance = np.sum(np.abs(W) * latent_importance, axis=1)
    return gene_importance, latent_importance, Z


# ------------------------------
# 7. Single dataset processing
# ------------------------------
def process_dataset(file_path, output_dir, latent_dim=32, hidden_dims=[128,64],
                    epochs=200, lr=1e-3, alpha=1.0, beta=1e-4, patience=15,
                    device='cpu', normalize=True):
    print(f"\nProcessing: {os.path.basename(file_path)}")
    data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
    print(f"Data shape: {data.shape}, samples: {data.shape[0]}, genes: {data.shape[1]}")
    print(f"Class distribution: Hed={np.sum(labels==0)}, Mod={np.sum(labels==1)}")

    X = torch.tensor(data, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    #n_total = len(X)
    #n_val = max(1, int(0.2 * n_total))
    #n_train = n_total - n_val
    #train_ds, val_ds = random_split(TensorDataset(X, y), [n_train, n_val],
    #                                generator=torch.Generator().manual_seed(42))
    #train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    #val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    train_ds = TensorDataset(X, y)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = None    


    input_dim = data.shape[1]
    model = DAE_Lin(input_dim, latent_dim=latent_dim, hidden_dims=hidden_dims).to(device)

    model, history = train_model(model, train_loader, val_loader, device,
                                 epochs=epochs, lr=lr, alpha=alpha, beta=beta,
                                 patience=patience, verbose=True)

    gene_imp, latent_imp, Z = compute_gene_importance(model, X, y, device)

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    imp_df = pd.DataFrame({'gene': gene_names, 'importance': gene_imp})
    imp_df = imp_df.sort_values('importance', ascending=False).reset_index(drop=True)
    out_path = os.path.join(output_dir, f"{base_name}_DAE_Lin_importance.csv")
    imp_df.to_csv(out_path, index=False)
    print(f"Saved importance scores to {out_path}")

    hist_df = pd.DataFrame(history)
    hist_path = os.path.join(output_dir, f"{base_name}_training_history.csv")
    hist_df.to_csv(hist_path, index=False)

    return imp_df, hist_df


# ------------------------------
# 8. Main (single file mode)
# ------------------------------
def main():
    parser = argparse.ArgumentParser(description="DAE-Lin model for gene importance (single dataset)")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input CSV/XLSX file")
    parser.add_argument("--output_dir", type=str, default="./DAE_Lin_results", help="Output directory")
    parser.add_argument("--latent_dim", type=int, default=32, help="Latent dimension (k)")
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[128,64], help="Encoder hidden layers")
    parser.add_argument("--epochs", type=int, default=200, help="Max training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--alpha", type=float, default=1.0, help="Weight for classification loss")
    parser.add_argument("--beta", type=float, default=1e-4, help="Weight for L1 sparsity")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device")
    parser.add_argument("--no_normalize", action="store_true", help="Disable gene-wise normalization")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Process single file
    process_dataset(
        file_path=args.input_file,
        output_dir=args.output_dir,
        latent_dim=args.latent_dim,
        hidden_dims=args.hidden_dims,
        epochs=args.epochs,
        lr=args.lr,
        alpha=args.alpha,
        beta=args.beta,
        patience=args.patience,
        device=device,
        normalize=not args.no_normalize
    )


if __name__ == "__main__":
    main()