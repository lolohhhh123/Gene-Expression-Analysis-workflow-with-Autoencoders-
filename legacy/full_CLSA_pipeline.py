#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
full_CLSA_pipeline.py

一体化脚本：
1. 对每个数据集训练 FiLM-DAE-Lin 模型
2. 保存 W, Z, X, y, genes 供 CLSA 分析
3. 自动执行 CLSA 验证（相关性、置换检验、跨数据集一致性、GO/KEGG）

Usage:
python full_CLSA_pipeline.py --input_dir /path/to/raw_data --processed_dir ./processed_data --output_dir ./CLSA_results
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
from sklearn.utils import shuffle
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import argparse
warnings.filterwarnings('ignore')

# Try to import gseapy for enrichment
try:
    import gseapy as gp
except ImportError:
    gp = None
    print("gseapy not installed. Enrichment analysis will be skipped.")
    print("Install with: pip install gseapy")

# ============================================================================
# 1. 模型定义 (FiLM-DAE-Lin)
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
            beta = params[:, start+hdim:start+2*hdim]
            outputs.append((gamma, beta))
            start += 2 * hdim
        return outputs


class FiLM_DAE_Lin(nn.Module):
    """FiLM-DAE-Lin: 非线性 FiLM 编码器 + 线性解码器 + L1 稀疏性"""
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128, 64],
                 cond_dim=2, film_hidden=32, dropout=0.2):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        
        # 条件嵌入
        self.cond_embedding = nn.Embedding(2, cond_dim)
        self.film_gen = FiLMGenerator(cond_dim, film_hidden, hidden_dims)
        
        # 编码器模块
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
        
        # 线性解码器（关键！）
        self.decoder_weight = nn.Parameter(torch.Tensor(input_dim, latent_dim))
        nn.init.xavier_uniform_(self.decoder_weight)
        
        # 分类器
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
# 2. 数据加载与预处理
# ============================================================================

def load_and_preprocess(file_path, normalize=True):
    """读取 CSV/XLSX，返回 data, labels, gene_names（鲁棒处理空行）"""
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, index_col=0)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path, index_col=0)
    else:
        raise ValueError("Unsupported file format")

    # 将空字符串替换为 NaN
    df = df.replace(r'^\s*$', np.nan, regex=True)

    # 确保 samples 为行
    if df.shape[0] > df.shape[1] * 2:
        df = df.T
        print(f"  Transposed: {df.shape[0]} samples, {df.shape[1]} genes")

    # 删除全空的行和列
    df = df.dropna(axis=0, how='all')
    df = df.dropna(axis=1, how='all')

    # 填充剩余的 NaN 为 0
    df = df.fillna(0)

    # 删除全零的行和列
    df = df.loc[(df != 0).any(axis=1)]
    df = df.loc[:, (df != 0).any(axis=0)]

    if df.empty:
        raise ValueError(f"Empty dataframe after preprocessing. File: {file_path}.")

    # 合并重复基因名
    if df.columns.duplicated().any():
        df = df.T.groupby(level=0).mean().T

    gene_names = df.columns.tolist()
    sample_names = df.index.tolist()

    # 提取标签
    labels = []
    for name in sample_names:
        name_low = name.lower()
        if any(kw in name_low for kw in ['control', 'ctrl', 'wt', 'wild', 'normal', 'healthy', 'young']):
            labels.append(0)
        elif any(kw in name_low for kw in ['ad', 'alzheimer', 'tg', '3xtg', 'app', 'ps1', 'mutant', 'disease', 'old']):
            labels.append(1)
        else:
            warnings.warn(f"Sample {name} has ambiguous label, assigning 0")
            labels.append(0)
    labels = np.array(labels, dtype=np.float32)

    if len(labels) == 0:
        raise ValueError("No valid labels extracted")

    if np.sum(labels == 0) == 0 or np.sum(labels == 1) == 0:
        raise ValueError(f"Only one class present: Control={np.sum(labels==0)}, AD={np.sum(labels==1)}")

    data = df.values.astype(np.float32)

    if normalize:
        scaler = StandardScaler()
        data = scaler.fit_transform(data)
        data = np.nan_to_num(data, nan=0.0)

    print(f"  Classes: Control={np.sum(labels==0)}, AD={np.sum(labels==1)}")
    return data, labels, gene_names


# ============================================================================
# 3. 训练函数
# ============================================================================

def loss_function(recon_x, x, logits, y, decoder_weight, alpha=1.0, beta=1e-4):
    recon_loss = nn.MSELoss(reduction='mean')(recon_x, x)
    bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), y)
    l1_loss = torch.sum(torch.abs(decoder_weight))
    total_loss = recon_loss + alpha * bce_loss + beta * l1_loss
    return total_loss, recon_loss, bce_loss, l1_loss


def train_model(model, train_loader, val_loader, device, epochs=200, lr=1e-3,
                alpha=1.0, beta=1e-4, patience=15, verbose=False):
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
            loss, _, _, _ = loss_function(recon, bx, logits, by,
                                          model.decoder_weight, alpha, beta)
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


# ============================================================================
# 4. 保存训练产物
# ============================================================================

def save_dataset_artifacts(data, labels, gene_names, W, Z, output_dir, dataset_name):
    """保存所有 CLSA 所需文件"""
    os.makedirs(output_dir, exist_ok=True)
    subdir = os.path.join(output_dir, dataset_name)
    os.makedirs(subdir, exist_ok=True)
    
    np.save(os.path.join(subdir, 'X.npy'), data)
    np.save(os.path.join(subdir, 'y.npy'), labels)
    np.save(os.path.join(subdir, 'W.npy'), W)
    np.save(os.path.join(subdir, 'Z.npy'), Z)
    
    with open(os.path.join(subdir, 'genes.txt'), 'w') as f:
        for g in gene_names:
            f.write(g + '\n')
    
    print(f"  Saved artifacts to: {subdir}")


# ============================================================================
# 5. CLSA 验证函数（已修复所有 NaN 问题）
# ============================================================================

def compute_cls(W, Z, y):
    """计算 Conditional Latent Shift"""
    z0 = Z[y == 0].mean(axis=0)
    z1 = Z[y == 1].mean(axis=0)
    delta_z = z1 - z0
    cls = np.dot(W, delta_z)
    return cls, delta_z


def compute_log2fc(X, y, pseudocount=1e-8):
    """计算 log2 Fold Change（鲁棒处理全零基因）"""
    mean0 = X[y == 0].mean(axis=0)
    mean1 = X[y == 1].mean(axis=0)
    
    log2fc = np.zeros_like(mean0)
    for i in range(len(mean0)):
        if mean0[i] == 0 and mean1[i] == 0:
            log2fc[i] = 0.0
        else:
            log2fc[i] = np.log2((mean1[i] + pseudocount) / (mean0[i] + pseudocount))
    
    log2fc = np.nan_to_num(log2fc, nan=0.0, posinf=0.0, neginf=0.0)
    return log2fc


def safe_correlation(x, y):
    """
    安全计算 Spearman 和 Pearson 相关系数
    返回: (rho, p_rho, r, p_r) 全部为 4 个值
    """
    # 检查是否有 NaN
    if np.isnan(x).any() or np.isnan(y).any():
        return np.nan, np.nan, np.nan, np.nan
    
    # 检查是否常数（方差为0）
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan, np.nan
    
    try:
        rho, p_rho = spearmanr(x, y)
        r, p_r = pearsonr(x, y)
        
        # 处理可能出现的 NaN
        if np.isnan(rho) or np.isnan(p_rho):
            rho, p_rho = np.nan, np.nan
        if np.isnan(r) or np.isnan(p_r):
            r, p_r = np.nan, np.nan
            
        return rho, p_rho, r, p_r
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


def plot_cls_vs_log2fc(cls, log2fc, genes, output_dir, dataset_name, top_n=30):
    """CLS vs log2FC 散点图"""
    rho, p_rho, r, p_r = safe_correlation(cls, log2fc)
    
    # 如果相关性为 NaN，跳过绘图并返回默认值
    if np.isnan(rho):
        print(f"  Warning: Correlation is NaN for {dataset_name}. Skipping plot.")
        return {'rho': np.nan, 'p_rho': np.nan, 'pearson_r': np.nan, 'p_r': np.nan}
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(cls, log2fc, alpha=0.5, s=10, color='steelblue')
    
    # 标注 Top CLS 基因
    top_idx = np.argsort(np.abs(cls))[-top_n:]
    for idx in top_idx:
        ax.annotate(genes[idx], (cls[idx], log2fc[idx]), fontsize=8, alpha=0.7)
    
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Conditional Latent Shift (CLS)', fontsize=12)
    ax.set_ylabel('Observed log2 Fold Change', fontsize=12)
    ax.set_title(f'{dataset_name}\nSpearman ρ = {rho:.3f} (p={p_rho:.3e})', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{dataset_name}_CLS_vs_FC.png'), dpi=300)
    plt.close()
    
    return {'rho': rho, 'p_rho': p_rho, 'pearson_r': r, 'p_r': p_r}


def permutation_test_cls(X, y, W, Z, genes, output_dir, dataset_name, n_perm=1000):
    """置换检验（修复 NaN 问题）"""
    observed_cls, _ = compute_cls(W, Z, y)
    observed_magnitude = np.mean(np.abs(observed_cls))
    observed_log2fc = compute_log2fc(X, y)
    
    # 安全计算观察到的相关性
    observed_rho, _, _, _ = safe_correlation(observed_cls, observed_log2fc)
    if np.isnan(observed_rho):
        print(f"  Warning: Observed correlation is NaN for {dataset_name}. Setting to 0.")
        observed_rho = 0.0
    
    perm_magnitudes = []
    perm_rhos = []
    
    for _ in tqdm(range(n_perm), desc=f"  Permutation ({dataset_name})"):
        y_shuffled = shuffle(y)
        cls_shuff, _ = compute_cls(W, Z, y_shuffled)
        perm_magnitudes.append(np.mean(np.abs(cls_shuff)))
        rho, _, _, _ = safe_correlation(cls_shuff, observed_log2fc)
        if np.isnan(rho):
            rho = 0.0
        perm_rhos.append(rho)
    
    # 计算 p 值
    p_mag = np.mean(np.array(perm_magnitudes) >= observed_magnitude)
    p_rho = np.mean(np.array(perm_rhos) >= observed_rho)
    
    # 检查 perm_rhos 是否有效
    if len(set(perm_rhos)) <= 1:
        print(f"  Warning: All permutation correlations are identical for {dataset_name}. "
              f"Setting p_correlation to 1.0")
        p_rho = 1.0
    
    # 绘图（仅在数据有效时）
    if len(set(perm_magnitudes)) > 1 and len(set(perm_rhos)) > 1:
        try:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            axes[0].hist(perm_magnitudes, bins=min(50, len(set(perm_magnitudes))), 
                         color='lightgray', edgecolor='black')
            axes[0].axvline(observed_magnitude, color='red', linestyle='--', linewidth=2)
            axes[0].set_xlabel('Mean |CLS| (permuted)')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title(f'p = {p_mag:.4f}')
            
            axes[1].hist(perm_rhos, bins=min(50, len(set(perm_rhos))), 
                         color='lightgray', edgecolor='black')
            axes[1].axvline(observed_rho, color='red', linestyle='--', linewidth=2)
            axes[1].set_xlabel('Spearman ρ (permuted)')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title(f'p = {p_rho:.4f}')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{dataset_name}_permutation_test.png'), dpi=300)
            plt.close()
        except Exception as e:
            print(f"  Warning: Could not plot permutation results: {e}")
    else:
        print(f"  Warning: Not enough variation in permutation results for {dataset_name}. "
              f"Skipping permutation plot.")
    
    return {'p_magnitude': p_mag, 'p_correlation': p_rho}


def cross_dataset_cls_consistency(cls_dict, output_dir):
    """跨数据集 CLS 一致性热图"""
    if len(cls_dict) < 2:
        print("  Less than 2 datasets, skipping cross-dataset consistency.")
        return {'mean_cross_corr': np.nan}
    
    common_genes = None
    for name, cls_series in cls_dict.items():
        genes_set = set(cls_series.index)
        if common_genes is None:
            common_genes = genes_set
        else:
            common_genes = common_genes.intersection(genes_set)
    
    if len(common_genes) < 10:
        print(f"  Warning: Only {len(common_genes)} common genes found. Skipping cross-dataset consistency.")
        return {'mean_cross_corr': np.nan}
    
    common_genes = sorted(list(common_genes))
    
    aligned = {}
    for name, cls_series in cls_dict.items():
        aligned[name] = cls_series.loc[common_genes].values
    
    names = list(aligned.keys())
    n = len(names)
    corr_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i == j:
                corr_matrix[i, j] = 1.0
            else:
                rho, _, _, _ = safe_correlation(aligned[names[i]], aligned[names[j]])
                if np.isnan(rho):
                    rho = 0.0
                corr_matrix[i, j] = rho
    
    triu_indices = np.triu_indices(n, k=1)
    valid_corrs = corr_matrix[triu_indices]
    valid_corrs = valid_corrs[~np.isnan(valid_corrs)]
    mean_corr = np.mean(valid_corrs) if len(valid_corrs) > 0 else np.nan
    
    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, xticklabels=names, yticklabels=names,
                    annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, ax=ax)
        ax.set_title('Cross-dataset CLS Consistency (Spearman ρ)')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'cross_dataset_CLS_consistency.png'), dpi=300)
        plt.close()
    except Exception as e:
        print(f"  Warning: Could not plot cross-dataset consistency: {e}")
    
    return {'mean_cross_corr': mean_corr}


def run_enrichment(cls_series, genes, output_dir, dataset_name, top_k=500):
    """GO/KEGG 富集分析"""
    if gp is None:
        return None
    
    sorted_df = pd.DataFrame({'gene': genes, 'cls': cls_series}).sort_values('cls', ascending=False)
    
    # 同时取 top 和 bottom 基因（上调 + 下调）
    top_genes = sorted_df.head(top_k // 2)['gene'].tolist()
    bottom_genes = sorted_df.tail(top_k // 2)['gene'].tolist()
    combined_genes = top_genes + bottom_genes
    
    if len(combined_genes) < 5:
        print(f"  Too few genes for enrichment ({len(combined_genes)})")
        return None
    
    try:
        enrich_res = gp.enrichr(
            gene_list=combined_genes,
            gene_sets=['KEGG_2021_Human', 'GO_Biological_Process_2021'],
            organism='human',
            outdir=None,
            cutoff=0.05
        )
        for gs in ['KEGG_2021_Human', 'GO_Biological_Process_2021']:
            if gs in enrich_res.results:
                enrich_res.results[gs].to_csv(
                    os.path.join(output_dir, f'{dataset_name}_ORA_{gs}.csv'), index=False
                )
        print(f"  Enrichment results saved.")
        return enrich_res.results
    except Exception as e:
        print(f"  Enrichment error: {e}")
        return None


# ============================================================================
# 6. 导出基因列表供 STRING 使用
# ============================================================================

def export_string_list(cls_series, genes, output_dir, dataset_name, top_k=300):
    """导出 Top CLS 基因供 STRING 使用"""
    sorted_df = pd.DataFrame({'gene': genes, 'cls': cls_series}).sort_values('cls', ascending=False)
    
    top_genes = sorted_df.head(top_k)['gene'].tolist()
    bottom_genes = sorted_df.tail(top_k)['gene'].tolist()
    abs_sorted = sorted_df.assign(abs_cls=np.abs(sorted_df['cls'])).sort_values('abs_cls', ascending=False)
    top_abs = abs_sorted.head(top_k)['gene'].tolist()
    
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame({'gene': top_genes}).to_csv(
        os.path.join(output_dir, f'{dataset_name}_top_{top_k}_CLS_genes.csv'), index=False
    )
    pd.DataFrame({'gene': bottom_genes}).to_csv(
        os.path.join(output_dir, f'{dataset_name}_bottom_{top_k}_CLS_genes.csv'), index=False
    )
    pd.DataFrame({'gene': top_abs}).to_csv(
        os.path.join(output_dir, f'{dataset_name}_top_{top_k}_abs_CLS_genes.csv'), index=False
    )
    return top_abs


# ============================================================================
# 7. 主流程
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Full CLSA Pipeline: Train + Validate')
    parser.add_argument("--input_dir", required=True, help="Directory with raw data files (CSV/XLSX)")
    parser.add_argument("--processed_dir", default="./processed_data", help="Where to save W, Z, X, y, genes")
    parser.add_argument("--output_dir", default="./CLSA_results", help="Where to save CLSA validation figures")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[128, 64])
    parser.add_argument("--n_perm", type=int, default=1000)
    parser.add_argument("--top_k", type=int, default=500)
    parser.add_argument("--datasets", nargs='+', help="Specific dataset names (optional)")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.processed_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    # 查找输入文件
    files = glob.glob(os.path.join(args.input_dir, "*.csv")) + \
            glob.glob(os.path.join(args.input_dir, "*.xlsx"))
    print(f"Found {len(files)} raw data files.")

    if args.datasets:
        files = [f for f in files if any(d in os.path.basename(f) for d in args.datasets)]

    cls_dict = {}
    summary_stats = []

    # ===== 阶段 1: 训练 + 保存 =====
    print("\n" + "="*70)
    print("PHASE 1: Training FiLM-DAE-Lin and saving artifacts")
    print("="*70)

    for file_path in tqdm(files, desc="Training models"):
        dataset_name = os.path.splitext(os.path.basename(file_path))[0]
        print(f"\n--- {dataset_name} ---")

        try:
            data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
            
            X = torch.tensor(data, dtype=torch.float32)
            y = torch.tensor(labels, dtype=torch.float32)
            n_total = len(X)
            n_val = max(1, int(0.2 * n_total))
            n_train = n_total - n_val
            train_ds, val_ds = random_split(
                TensorDataset(X, y), [n_train, n_val],
                generator=torch.Generator().manual_seed(42)
            )
            train_loader = DataLoader(train_ds, batch_size=min(32, len(train_ds)), shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=min(32, len(val_ds)), shuffle=False)

            latent_dim = min(args.latent_dim, data.shape[1] - 1, n_total - 1)
            if latent_dim < 1:
                raise ValueError(f"Latent dimension too small: {latent_dim}")
            print(f"  Latent dimension: {latent_dim}")
            
            model = FiLM_DAE_Lin(
                input_dim=data.shape[1],
                latent_dim=latent_dim,
                hidden_dims=args.hidden_dims,
                cond_dim=2,
                film_hidden=32,
                dropout=0.2
            ).to(device)

            model = train_model(
                model, train_loader, val_loader, device,
                epochs=args.epochs, lr=args.lr,
                alpha=1.0, beta=1e-4,
                patience=args.patience, verbose=False
            )

            W = model.decoder_weight.detach().cpu().numpy()
            
            model.eval()
            Z_list = []
            with torch.no_grad():
                for bx, by in DataLoader(TensorDataset(X, y), batch_size=64, shuffle=False):
                    bx, by = bx.to(device), by.to(device)
                    z = model.encode(bx, by)
                    Z_list.append(z.cpu().numpy())
            Z = np.vstack(Z_list)

            save_dataset_artifacts(data, labels, gene_names, W, Z,
                                   args.processed_dir, dataset_name)

            model_path = os.path.join(args.processed_dir, dataset_name, 'model.pth')
            torch.save(model.state_dict(), model_path)

        except Exception as e:
            print(f"ERROR on {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # ===== 阶段 2: CLSA 验证 =====
    print("\n" + "="*70)
    print("PHASE 2: CLSA Validation")
    print("="*70)

    for dataset_name in os.listdir(args.processed_dir):
        subdir = os.path.join(args.processed_dir, dataset_name)
        if not os.path.isdir(subdir):
            continue
        required_files = ['X.npy', 'y.npy', 'W.npy', 'Z.npy', 'genes.txt']
        if not all(os.path.exists(os.path.join(subdir, f)) for f in required_files):
            print(f"Skipping {dataset_name}: missing files")
            continue

        print(f"\n--- {dataset_name} ---")
        X = np.load(os.path.join(subdir, 'X.npy'))
        y = np.load(os.path.join(subdir, 'y.npy'))
        W = np.load(os.path.join(subdir, 'W.npy'))
        Z = np.load(os.path.join(subdir, 'Z.npy'))
        with open(os.path.join(subdir, 'genes.txt')) as f:
            genes = [line.strip() for line in f]

        # 检查数据有效性
        if np.isnan(X).any() or np.isnan(W).any() or np.isnan(Z).any():
            print(f"  Warning: NaN found in data. Skipping {dataset_name}")
            continue

        cls, delta_z = compute_cls(W, Z, y)
        log2fc = compute_log2fc(X, y)

        if np.isnan(cls).any():
            print(f"  Warning: NaN in CLS. Skipping {dataset_name}")
            continue

        cls_dict[dataset_name] = pd.Series(cls, index=genes)

        corr = plot_cls_vs_log2fc(cls, log2fc, genes, args.output_dir, dataset_name)
        if np.isnan(corr['rho']):
            print(f"  Spearman ρ = NaN (skipping)")
        else:
            print(f"  Spearman ρ = {corr['rho']:.3f} (p={corr['p_rho']:.3e})")

        perm = permutation_test_cls(X, y, W, Z, genes, args.output_dir, dataset_name, args.n_perm)
        print(f"  Permutation p (magnitude) = {perm['p_magnitude']:.4f}")
        print(f"  Permutation p (correlation) = {perm['p_correlation']:.4f}")

        run_enrichment(cls, genes, args.output_dir, dataset_name, args.top_k)
        export_string_list(pd.Series(cls, index=genes), genes, args.output_dir, dataset_name, top_k=300)

        summary_stats.append({
            'dataset': dataset_name,
            'n_samples': len(X),
            'n_genes': len(genes),
            'spearman_rho': corr['rho'] if not np.isnan(corr['rho']) else 0.0,
            'spearman_p': corr['p_rho'] if not np.isnan(corr['p_rho']) else 1.0,
            'perm_p_mag': perm['p_magnitude'],
            'perm_p_corr': perm['p_correlation']
        })

    # 跨数据集 CLS 一致性
    if len(cls_dict) >= 2:
        print("\n" + "="*70)
        cross = cross_dataset_cls_consistency(cls_dict, args.output_dir)
        if not np.isnan(cross['mean_cross_corr']):
            print(f"Cross-dataset mean Spearman ρ = {cross['mean_cross_corr']:.3f}")

    # 保存汇总统计
    summary_df = pd.DataFrame(summary_stats)
    summary_df.to_csv(os.path.join(args.output_dir, 'CLSA_summary_stats.csv'), index=False)

    print("\n" + "="*70)
    print("CLSA PIPELINE COMPLETE!")
    print("="*70)
    print(f"Artifacts saved in: {args.processed_dir}")
    print(f"CLSA results saved in: {args.output_dir}")


if __name__ == "__main__":
    main()