#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Integrated analysis for DAE-Lin (FiLM-DAE-Lin) model:
- Ablation experiments (Full, No_ClassLoss, No_L1, NonLinearDecoder)
- Baseline comparisons (Sparse PCA, LASSO, Elastic Net, PCA+Logistic)
- Stability analysis (Exact LODO)

Fixed: NonLinearDecoder now works without decoder_weight attribute.
"""

import os
import sys
import glob
import argparse
import warnings
import shutil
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
from sklearn.decomposition import SparsePCA, PCA
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from itertools import combinations
from scipy.stats import spearmanr
from tqdm import tqdm
from functools import partial
from multiprocessing import Pool, cpu_count

warnings.filterwarnings("ignore")

# ============================================================================
# 1. Data loading and preprocessing
# ============================================================================
def load_and_preprocess(file_path, normalize=True):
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
        print(f"Samples as rows: {df.shape[0]} samples, {df.shape[1]} genes")

    df = df.dropna(axis=0, how='any')
    df = df.dropna(axis=1, how='any')
    df = df.fillna(0)

    if df.columns.duplicated().any():
        df = df.T.groupby(level=0).mean().T
        print(f"Duplicated gene names merged. New shape: {df.shape}")

    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("Empty after preprocessing")

    gene_names = df.columns.tolist()

    # Label extraction
    labels = []
    for name in df.index:
        name_str = str(name).strip()
        if name_str in ('0', '1'):
            labels.append(int(name_str))
        else:
            name_low = name_str.lower()
            if any(k in name_low for k in ('control', 'ctrl', 'young')):
                labels.append(0)
            elif any(k in name_low for k in ('ad', 'alzheimer', 'old')):
                labels.append(1)
            else:
                labels.append(0)
    labels = np.array(labels, dtype=np.float32)
    data = df.values.astype(np.float32)
    if normalize:
        scaler = StandardScaler()
        data = scaler.fit_transform(data)

    return data, labels, gene_names


# ============================================================================
# 2. DAE-Lin model (FiLM_DAE_Lin)
# ============================================================================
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


# ============================================================================
# 3. Non-linear decoder variant (ablation) - forward signature matches
# ============================================================================
class DAE_Lin_NonLinear(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128, 64],
                 decoder_hidden=[64, 128], dropout=0.2):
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

    def encode(self, x, cond=None):
        return self.encoder(x)
    def decode(self, z):
        return self.decoder(z)
    def forward(self, x, cond=None):
        z = self.encode(x, cond)
        recon = self.decode(z)
        logits = self.classifier(z)
        return recon, logits, z


# ============================================================================
# 4. Training utilities
# ============================================================================
def train_model(model, train_loader, val_loader, device, epochs=200, lr=1e-3,
                alpha=1.0, beta=1e-4, patience=15, has_decoder_weight=True):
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
            recon, logits, _ = model(bx, by)
            recon_loss = nn.MSELoss(reduction='mean')(recon, bx)
            bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), by)
            if has_decoder_weight and hasattr(model, 'decoder_weight'):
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
                recon, logits, _ = model(bx, by)
                recon_loss = nn.MSELoss(reduction='mean')(recon, bx)
                bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), by)
                if has_decoder_weight and hasattr(model, 'decoder_weight'):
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
    return model

def compute_gene_importance(model, data_tensor, labels, device, has_decoder_weight=True):
    model.eval()
    with torch.no_grad():
        z_list = []
        loader = DataLoader(TensorDataset(data_tensor, labels), batch_size=64, shuffle=False)
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            # Different models may have different encode signatures
            if hasattr(model, 'encode') and callable(model.encode):
                # Check number of arguments (quick hack: assume with cond if second arg accepted)
                try:
                    z = model.encode(bx, by)
                except TypeError:
                    z = model.encode(bx)
            else:
                z = model.encode(bx)
            z_list.append(z.cpu().numpy())
        Z = np.vstack(z_list)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(Z, labels.cpu().numpy().ravel())
    latent_imp = rf.feature_importances_

    if has_decoder_weight and hasattr(model, 'decoder_weight'):
        W = model.decoder_weight.detach().cpu().numpy()
        gene_imp = np.sum(np.abs(W) * latent_imp, axis=1)
    else:
        # For non-linear decoder: use linear regression from Z to each gene
        X_np = data_tensor.cpu().numpy()
        multi_lr = MultiOutputRegressor(LinearRegression(), n_jobs=-1)
        multi_lr.fit(Z, X_np)
        coefs = np.array([est.coef_ for est in multi_lr.estimators_])  # (n_genes, latent_dim)
        gene_imp = np.sum(np.abs(coefs), axis=1)
    return gene_imp, latent_imp, Z

def train_and_importance(model_class, model_kwargs, train_params, file_path, device='cpu'):
    data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
    if data.shape[0] < 4:
        raise ValueError("Too few samples")
    if data.shape[1] > 20000:
        idx = np.random.choice(data.shape[1], 20000, replace=False)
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
    model = model_class(**model_kwargs, input_dim=input_dim).to(device)
    has_decoder_weight = hasattr(model, 'decoder_weight')
    model = train_model(model, train_loader, val_loader, device,
                        epochs=train_params['epochs'], lr=train_params['lr'],
                        alpha=train_params.get('alpha', 1.0),
                        beta=train_params.get('beta', 1e-4),
                        patience=train_params['patience'],
                        has_decoder_weight=has_decoder_weight)
    gene_imp, _, _ = compute_gene_importance(model, X, y, device,
                                             has_decoder_weight=has_decoder_weight)
    return gene_imp, gene_names


# ============================================================================
# 5. Baseline methods (global, picklable)
# ============================================================================
def sparse_pca_importance(file_path, n_components=32):
    data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
    n_samples, n_features = data.shape
    max_comp = min(n_samples, n_features, 50)
    n_components = min(n_components, max_comp)
    if n_components < 1: n_components = 1
    spca = SparsePCA(n_components=n_components, alpha=0.1, ridge_alpha=0.01,
                     max_iter=100, tol=1e-2, random_state=42)
    spca.fit(data)
    X_trans = spca.transform(data)
    var_ratio = np.var(X_trans, axis=0, ddof=1)
    var_ratio = var_ratio / (np.sum(var_ratio) + 1e-8)
    importance = np.sum(np.abs(spca.components_.T) * var_ratio, axis=1)
    return importance, gene_names

def lasso_importance(file_path):
    data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
    n_samples = data.shape[0]
    cv = min(5, n_samples) if n_samples >= 3 else 2
    lr = LogisticRegressionCV(Cs=10, penalty='l1', solver='liblinear',
                              cv=cv, n_jobs=1, random_state=42, max_iter=500)
    lr.fit(data, labels)
    importance = np.abs(lr.coef_.ravel())
    return importance, gene_names

def elasticnet_importance(file_path):
    data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
    n_samples = data.shape[0]
    cv = min(5, n_samples) if n_samples >= 3 else 2
    lr = LogisticRegressionCV(Cs=10, penalty='elasticnet', solver='saga',
                              l1_ratios=[.1, .5, .7, .9, .95, .99, 1],
                              cv=cv, n_jobs=1, random_state=42, max_iter=500)
    lr.fit(data, labels)
    importance = np.abs(lr.coef_.ravel())
    return importance, gene_names

def pca_logit_importance(file_path, n_components=32):
    data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
    n_samples, n_features = data.shape
    max_comp = min(n_samples, n_features)
    n_components = min(n_components, max_comp)
    if n_components < 1: n_components = 1
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(data)
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_pca, labels)
    coef = lr.coef_.ravel()
    importance = np.sum(np.abs(pca.components_.T) * np.abs(coef), axis=1)
    return importance, gene_names


# ============================================================================
# 6. Utility functions for evaluation
# ============================================================================
def cross_dataset_jaccard(imp_dir, top_k_list=[100,200,500,1000,2000,5000]):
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


# ============================================================================
# 7. Baseline multiprocessing worker (global)
# ============================================================================
def _baseline_worker(args):
    file_path, out_dir, method_func = args
    base = os.path.splitext(os.path.basename(file_path))[0]
    out_path = os.path.join(out_dir, f"{base}_importance.csv")
    if os.path.exists(out_path):
        return
    try:
        imp, genes = method_func(file_path)
        pd.DataFrame({'gene': genes, 'importance': imp}).to_csv(out_path, index=False)
    except Exception as e:
        print(f"Error on {base}: {e}")


# ============================================================================
# 8. Ablation experiments
# ============================================================================
def run_ablation(input_dir, output_dir, device, ktotal_file):
    variants = {
        "Full": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": 32, "hidden_dims": [128,64], "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 1e-4, "epochs": 200, "lr": 1e-3, "patience": 15}
        },
        "No_ClassLoss": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": 32, "hidden_dims": [128,64], "dropout": 0.2},
            "train_params": {"alpha": 0.0, "beta": 1e-4, "epochs": 200, "lr": 1e-3, "patience": 15}
        },
        "No_L1": {
            "model_class": DAE_Lin,
            "model_kwargs": {"latent_dim": 32, "hidden_dims": [128,64], "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 0.0, "epochs": 200, "lr": 1e-3, "patience": 15}
        },
        "NonLinearDecoder": {
            "model_class": DAE_Lin_NonLinear,
            "model_kwargs": {"latent_dim": 32, "hidden_dims": [128,64], "decoder_hidden": [64,128], "dropout": 0.2},
            "train_params": {"alpha": 1.0, "beta": 0.0, "epochs": 200, "lr": 1e-3, "patience": 15}
        }
    }

    results = []
    files = glob.glob(os.path.join(input_dir, "*.csv")) + glob.glob(os.path.join(input_dir, "*.xlsx"))
    for name, cfg in variants.items():
        print(f"\n=== Ablation: {name} ===")
        out_dir = os.path.join(output_dir, "ablation", name)
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        for f in tqdm(files, desc=f"Training {name}"):
            base = os.path.splitext(os.path.basename(f))[0]
            out_path = os.path.join(out_dir, f"{base}_importance.csv")
            if os.path.exists(out_path):
                continue
            try:
                imp, genes = train_and_importance(
                    cfg["model_class"], cfg["model_kwargs"], cfg["train_params"], f, device=device
                )
                pd.DataFrame({'gene': genes, 'importance': imp}).to_csv(out_path, index=False)
            except Exception as e:
                print(f"Error on {base}: {e}")

        jaccard = cross_dataset_jaccard(out_dir)
        rank_path = aggregate_rankings(out_dir, f"ablation_{name}", output_dir)
        rho, _ = correlation_with_ktotal(rank_path, ktotal_file)
        for k, v in jaccard.items():
            results.append({"variant": name, "metric": f"Jaccard_top{k}", "value": v})
        results.append({"variant": name, "metric": "Spearman_rho", "value": rho})
    pd.DataFrame(results).to_csv(os.path.join(output_dir, "ablation_summary.csv"), index=False)


# ============================================================================
# 9. Baseline methods
# ============================================================================
def run_baselines(input_dir, output_dir, ktotal_file, n_jobs=8):
    baseline_methods = {
        'sparse_pca': sparse_pca_importance,
        'lasso': lasso_importance,
        'elastic_net': elasticnet_importance,
        'pca_logit': partial(pca_logit_importance, n_components=32)
    }
    all_results = []
    files = glob.glob(os.path.join(input_dir, "*.csv")) + glob.glob(os.path.join(input_dir, "*.xlsx"))
    for name, func in baseline_methods.items():
        print(f"\n=== Baseline: {name} ===")
        out_dir = os.path.join(output_dir, "baselines", name)
        os.makedirs(out_dir, exist_ok=True)
        args_list = [(f, out_dir, func) for f in files]
        with Pool(processes=n_jobs) as pool:
            list(tqdm(pool.imap(_baseline_worker, args_list), total=len(files), desc=name))
        jaccard = cross_dataset_jaccard(out_dir)
        rank_path = aggregate_rankings(out_dir, f"baseline_{name}", output_dir)
        rho, _ = correlation_with_ktotal(rank_path, ktotal_file)
        for k, v in jaccard.items():
            all_results.append({"method": name, "metric": f"Jaccard_top{k}", "value": v})
        all_results.append({"method": name, "metric": "Spearman_rho", "value": rho})
    pd.DataFrame(all_results).to_csv(os.path.join(output_dir, "baseline_summary.csv"), index=False)


# ============================================================================
# 10. Stability analysis (Exact LODO)
# ============================================================================
def compute_top_genes_from_imp_dict(imp_dict, top_k):
    df_imp = pd.DataFrame(imp_dict).fillna(0)
    df_log = np.log1p(df_imp)
    df_z = (df_log - df_log.mean()) / df_log.std(ddof=0)
    df_z = df_z.fillna(0)
    avg_z = df_z.mean(axis=1)
    return set(avg_z.sort_values(ascending=False).head(top_k).index)

def exact_lodo_worker(args):
    left, all_keys, imp_dict, top_k = args
    full_top = compute_top_genes_from_imp_dict({k: imp_dict[k] for k in all_keys}, top_k)
    reduced_keys = [k for k in all_keys if k != left]
    reduced_top = compute_top_genes_from_imp_dict({k: imp_dict[k] for k in reduced_keys}, top_k)
    inter = len(full_top & reduced_top)
    union = len(full_top | reduced_top)
    return inter / union if union > 0 else 0.0

def exact_lodo_stability(imp_dir, top_k_list=[100,200,500,1000,2000,5000], n_jobs=8):
    imp_files = glob.glob(os.path.join(imp_dir, "*_importance.csv"))
    if len(imp_files) < 2:
        return {}
    imp_dict = {}
    for f in imp_files:
        df = pd.read_csv(f)
        base = os.path.splitext(os.path.basename(f))[0]
        imp_dict[base] = df.set_index(df.columns[0])[df.columns[1]]
    all_keys = list(imp_dict.keys())
    results = {}
    for top_k in top_k_list:
        args_list = [(k, all_keys, imp_dict, top_k) for k in all_keys]
        with Pool(processes=n_jobs) as pool:
            jaccs = list(tqdm(pool.imap(exact_lodo_worker, args_list), total=len(all_keys), desc=f"LODO {top_k}"))
        results[top_k] = np.mean(jaccs)
    return results

def run_stability(input_dir, output_dir):
    print("\n=== Stability analysis (LODO) ===")
    full_dir = os.path.join(output_dir, "ablation", "Full")
    if not os.path.exists(full_dir):
        print("Full model results not found. Run ablation first.")
        return
    lodo_results = exact_lodo_stability(full_dir)
    df = pd.DataFrame([{"top_k": k, "exact_lodo_jaccard": v} for k, v in lodo_results.items()])
    df.to_csv(os.path.join(output_dir, "stability_lodo_summary.csv"), index=False)
    print(df)


# ============================================================================
# 11. Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", default="./integrated_analysis")
    parser.add_argument("--ktotal_file", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--skip_ablation", action="store_true")
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--skip_stability", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not args.skip_ablation:
        run_ablation(args.input_dir, args.output_dir, args.device, args.ktotal_file)
    if not args.skip_baselines:
        run_baselines(args.input_dir, args.output_dir, args.ktotal_file)
    if not args.skip_stability:
        run_stability(args.input_dir, args.output_dir)

    print("\nAll analyses completed. Results saved in:", args.output_dir)


if __name__ == "__main__":
    main()