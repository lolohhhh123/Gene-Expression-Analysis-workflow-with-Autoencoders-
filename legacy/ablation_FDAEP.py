#!/usr/bin/env python3
"""
Parallelized ablation experiments for DAE-Lin (FiLM-based) and variants.
Uses multiprocessing to train multiple datasets concurrently.
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from itertools import combinations
from scipy.stats import spearmanr
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import warnings
import random
warnings.filterwarnings("ignore")

# ------------------------------
# Fixed random seed for reproducibility
# ------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ------------------------------
# Data loading (same as before)
# ------------------------------
def load_and_preprocess(file_path, normalize=True, max_genes=20000):
    """
    Read CSV/XLSX where:
      - First column: gene names (as index)
      - First row: sample labels (0/1)
    Returns (data, labels, gene_names)
    Optionally selects top max_genes by variance to speed up.
    """
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, header=None, index_col=0)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path, header=None, index_col=0)
    else:
        raise ValueError("Unsupported file format")

    if df.shape[0] == 0:
        raise ValueError("Empty file")

    # First row contains sample labels
    sample_labels = df.iloc[0, :].values.astype(np.float32)
    expr_df = df.iloc[1:, :].T
    expr_df.index = range(len(expr_df))
    expr_df.columns = df.index[1:].tolist()
    expr_df = expr_df.astype(np.float32)

    expr_df = expr_df.dropna(axis=0, how='any')
    expr_df = expr_df.dropna(axis=1, how='any')
    expr_df = expr_df.fillna(0)

    if expr_df.columns.duplicated().any():
        expr_df = expr_df.T.groupby(level=0).mean().T

    if expr_df.shape[0] == 0 or expr_df.shape[1] == 0:
        raise ValueError("Empty after preprocessing")

    # Optionally reduce number of genes by variance
    if max_genes is not None and expr_df.shape[1] > max_genes:
        variances = expr_df.var(axis=0)
        top_genes = variances.nlargest(max_genes).index
        expr_df = expr_df[top_genes]

    gene_names = expr_df.columns.tolist()
    labels = sample_labels[:expr_df.shape[0]]
    if len(labels) != expr_df.shape[0]:
        raise ValueError(f"Label count {len(labels)} != sample count {expr_df.shape[0]}")

    data = expr_df.values.astype(np.float32)
    if normalize:
        scaler = StandardScaler()
        data = scaler.fit_transform(data)

    return data, labels, gene_names

# ------------------------------
# FiLM-DAE-Lin model (from DAE_v0.4.py)
# ------------------------------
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
            nn.Linear(cond_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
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

class DAE_Lin(nn.Module):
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


# ------------------------------
# Non-linear decoder variant (without decoder_weight)
# ------------------------------
class DAE_Lin_NonLinear(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128,64],
                 decoder_hidden=[64,128], dropout=0.2):
        super().__init__()
        self.latent_dim = latent_dim
        # Encoder (same as FiLM encoder but without condition)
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


# ------------------------------
# Training function for a single dataset (wrapped for multiprocessing)
# ------------------------------
def train_single_dataset(args):
    """
    Wrapper to train a variant on one dataset and save importance CSV.
    Args: (file_path, output_dir, variant_name, model_class, model_kwargs, train_params, device)
    """
    file_path, out_dir, var_name, model_class, model_kwargs, train_params, device = args
    base = os.path.splitext(os.path.basename(file_path))[0]
    out_path = os.path.join(out_dir, f"{base}_importance.csv")
    if os.path.exists(out_path):
        return f"Skipped {base} (already exists)"

    # Train and compute importance
    try:
        data, labels, gene_names = load_and_preprocess(file_path, normalize=True, max_genes=20000)
        if data.shape[0] < 4:
            raise ValueError("Too few samples")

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

        has_linear_decoder = hasattr(model, 'decoder_weight')
        alpha = train_params.get('alpha', 1.0)
        beta = train_params.get('beta', 1e-4)
        lr = train_params.get('lr', 1e-3)
        epochs = train_params.get('epochs', 200)
        patience = train_params.get('patience', 15)

        optimizer = optim.Adam(model.parameters(), lr=lr)
        best_val_loss = float('inf')
        best_state = None
        wait = 0

        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                if has_linear_decoder:
                    recon, logits, _ = model(bx, by)
                else:
                    recon, logits, _ = model(bx)
                recon_loss = nn.MSELoss(reduction='mean')(recon, bx)
                bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), by)
                if has_linear_decoder and hasattr(model, 'decoder_weight'):
                    l1_loss = torch.sum(torch.abs(model.decoder_weight))
                else:
                    l1_loss = torch.tensor(0.0, device=device)
                loss = recon_loss + alpha * bce_loss + beta * l1_loss
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for bx, by in val_loader:
                    bx, by = bx.to(device), by.to(device)
                    if has_linear_decoder:
                        recon, logits, _ = model(bx, by)
                    else:
                        recon, logits, _ = model(bx)
                    recon_loss = nn.MSELoss(reduction='mean')(recon, bx)
                    bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), by)
                    if has_linear_decoder and hasattr(model, 'decoder_weight'):
                        l1_loss = torch.sum(torch.abs(model.decoder_weight))
                    else:
                        l1_loss = torch.tensor(0.0, device=device)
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

        if best_state is not None:
            model.load_state_dict(best_state)

        # Compute gene importance
        model.eval()
        Z_list = []
        for bx, by in DataLoader(TensorDataset(X, y), batch_size=64, shuffle=False):
            bx, by = bx.to(device), by.to(device)
            if has_linear_decoder:
                z = model.encode(bx, by)
            else:
                z = model.encode(bx)
            Z_list.append(z.detach().cpu().numpy())
        Z = np.vstack(Z_list)

        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)  # n_jobs=1 for stability
        rf.fit(Z, labels)
        latent_imp = rf.feature_importances_

        if has_linear_decoder:
            W = model.decoder_weight.detach().cpu().numpy()
            gene_imp = np.sum(np.abs(W) * latent_imp, axis=1)
        else:
            X_np = X.cpu().numpy()
            multi_lr = MultiOutputRegressor(LinearRegression(), n_jobs=1)
            multi_lr.fit(Z, X_np)
            coefs = np.array([est.coef_ for est in multi_lr.estimators_])
            gene_imp = np.sum(np.abs(coefs), axis=1)

        # Save
        pd.DataFrame({'gene': gene_names, 'importance': gene_imp}).to_csv(out_path, index=False)
        return f"Finished {base}"
    except Exception as e:
        return f"Error on {base}: {e}"


# ------------------------------
# Evaluation utilities
# ------------------------------
def cross_dataset_consistency(imp_dir, top_k_list=[100,200,500,1000,2000,5000]):
    files = glob.glob(os.path.join(imp_dir, "*_importance.csv"))
    if len(files) < 2:
        return {k: np.nan for k in top_k_list}
    results = {}
    for top_k in top_k_list:
        top_sets = []
        for f in files:
            df = pd.read_csv(f)
            gene_col = df.columns[0]
            imp_col = df.columns[1]
            df_sorted = df.sort_values(by=imp_col, ascending=False)
            top_sets.append(set(df_sorted.head(top_k)[gene_col].tolist()))
        jaccards = []
        for (s1, s2) in combinations(top_sets, 2):
            inter = len(s1 & s2)
            union = len(s1 | s2)
            if union > 0:
                jaccards.append(inter / union)
        results[top_k] = np.mean(jaccards) if jaccards else 0.0
    return results

def aggregate_rankings(imp_dir, method_name, output_dir):
    files = glob.glob(os.path.join(imp_dir, "*_importance.csv"))
    if len(files) < 2:
        return None
    all_imp = {}
    for f in files:
        df = pd.read_csv(f)
        gene_col = df.columns[0]
        imp_col = df.columns[1]
        base = os.path.splitext(os.path.basename(f))[0]
        all_imp[base] = df.set_index(gene_col)[imp_col]
    imp_df = pd.DataFrame(all_imp).fillna(0)
    imp_log = np.log1p(imp_df)
    z_scores = (imp_log - imp_log.mean()) / imp_log.std(ddof=0)
    z_scores = z_scores.fillna(0)
    final_score = z_scores.mean(axis=1)
    final_rank = final_score.sort_values(ascending=False)
    rank_df = pd.DataFrame({
        'gene': final_rank.index,
        'mean_Z_score': final_rank.values,
        'rank': range(1, len(final_rank)+1)
    })
    out_path = os.path.join(output_dir, f"final_ranking_{method_name}.csv")
    rank_df.to_csv(out_path, index=False)
    return out_path

def correlation_with_ktotal(ranking_csv, ktotal_file):
    if ranking_csv is None or not os.path.exists(ranking_csv):
        return np.nan, np.nan
    rank_df = pd.read_csv(ranking_csv)
    kt_df = pd.read_csv(ktotal_file)
    rank_df['gene'] = rank_df['gene'].str.upper()
    kt_df['Gene'] = kt_df['Gene'].str.upper()
    merged = pd.merge(rank_df, kt_df[['Gene', 'kTotal']], left_on='gene', right_on='Gene', how='inner')
    if len(merged) == 0:
        return np.nan, np.nan
    rho, p = spearmanr(merged['mean_Z_score'], merged['kTotal'])
    return rho, p


# ------------------------------
# Main ablation runner (parallelized)
# ------------------------------
def run_ablation(input_dir, output_dir, device, ktotal_file, latent_dim=32, hidden_dims=[128,64], n_workers=None):
    if n_workers is None:
        n_workers = min(cpu_count(), 8)  # Limit to 8 to avoid memory overload

    variants = {
        "Full": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": latent_dim, "hidden_dims": hidden_dims, "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 1e-4, "epochs": 200, "lr": 1e-3, "patience": 15}
        },
        "No_ClassLoss": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": latent_dim, "hidden_dims": hidden_dims, "dropout": 0.2},
            "train_params": {"alpha": 0.0, "beta": 1e-4, "epochs": 200, "lr": 1e-3, "patience": 15}
        },
        "No_L1": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": latent_dim, "hidden_dims": hidden_dims, "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 0.0, "epochs": 200, "lr": 1e-3, "patience": 15}
        },
        "NonLinearDecoder": {
            "model_class": DAE_Lin_NonLinear,
            "model_kwargs": {"latent_dim": latent_dim, "hidden_dims": hidden_dims, "decoder_hidden": [64,128], "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 0.0, "epochs": 200, "lr": 1e-3, "patience": 15}
        }
    }

    all_metrics = []
    files = glob.glob(os.path.join(input_dir, "*.csv")) + glob.glob(os.path.join(input_dir, "*.xlsx"))
    print(f"Found {len(files)} datasets. Using {n_workers} workers.")

    for name, cfg in variants.items():
        print(f"\n=== Running variant: {name} ===")
        out_dir = os.path.join(output_dir, name)
        os.makedirs(out_dir, exist_ok=True)

        # Prepare arguments for each dataset
        args_list = []
        for f in files:
            args_list.append((f, out_dir, name, cfg["model_class"], cfg["model_kwargs"], cfg["train_params"], device))

        # Parallel processing
        with Pool(processes=n_workers) as pool:
            results = list(tqdm(pool.imap(train_single_dataset, args_list), total=len(files), desc=f"Training {name}"))
        for msg in results:
            if "Error" in msg:
                print(msg)

        # Evaluate
        jaccard = cross_dataset_consistency(out_dir)  # function from original script
        rank_path = aggregate_rankings(out_dir, name, output_dir)  # from original
        rho, _ = correlation_with_ktotal(rank_path, ktotal_file)  # from original

        row = {"variant": name}
        for k, v in jaccard.items():
            row[f"Jaccard_top{k}"] = v
        row["Spearman_rho"] = rho
        all_metrics.append(row)

    summary_df = pd.DataFrame(all_metrics)
    summary_df.to_csv(os.path.join(output_dir, "ablation_summary.csv"), index=False)
    print("\nAblation summary:")
    print(summary_df)
    return summary_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", default="./ablation_results")
    parser.add_argument("--ktotal_file", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[128,64])
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel processes")
    args = parser.parse_args()

    run_ablation(args.input_dir, args.output_dir, args.device, args.ktotal_file,
                 latent_dim=args.latent_dim, hidden_dims=args.hidden_dims,
                 n_workers=args.workers)

if __name__ == "__main__":
    main()