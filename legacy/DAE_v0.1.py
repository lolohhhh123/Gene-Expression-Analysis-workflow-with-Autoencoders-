#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DAE-Lin: Discriminative Autoencoder with Linear Decoder
for interpretable gene importance learning.

Input: CSV/XLSX file with genes as rows, samples as columns.
       Column names must contain 'Control' or 'AD' (case-insensitive).
Output: CSV file with gene IDs as index and 'importance' as second column.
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
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import argparse

# ------------------------------
# 1. 数据加载与预处理
# ------------------------------
def load_and_preprocess(file_path, normalize=True):
    """
    读取数据，自动识别方向（如果行数远大于列数则转置）。
    返回：data (n_samples, n_genes), labels (n_samples,), gene_names (list)
    """
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path, index_col=0)
    elif file_path.endswith(('.xlsx', '.xls')):
        df = pd.read_excel(file_path, index_col=0)
    else:
        raise ValueError("Unsupported file format")

    # 自动转置：使行为样本，列为基因
    if df.shape[0] < df.shape[1]:
        df = df.T
        print(f"Transposed: {df.shape[0]} samples, {df.shape[1]} genes")

    # 去除全NaN行/列，填充剩余NaN为0
    df = df.dropna(axis=0, how='any')
    df = df.dropna(axis=1, how='any')
    df = df.fillna(0)

    # 提取标签：从列名中识别 Control/AD
    labels = []
    sample_names = df.index.tolist()
    for name in sample_names:
        name_low = name.lower()
        if 'control' in name_low or 'ctrl' in name_low:
            labels.append(0)
        elif 'ad' in name_low or 'alzheimer' in name_low:
            labels.append(1)
        else:
            warnings.warn(f"Sample {name}: ambiguous label, assigned 0")
            labels.append(0)
    labels = np.array(labels, dtype=np.float32)

    # 处理重复基因名：若基因名重复，取均值（可根据需要改为求和或保留第一个）
    if df.columns.duplicated().any():
        df = df.T.groupby(level=0).mean().T
        print(f"Duplicated gene names merged by mean. New shape: {df.shape}")

    gene_names = df.columns.tolist()
    data = df.values.astype(np.float32)

    # 标准化（每列即每个基因）
    if normalize:
        scaler = StandardScaler()
        data = scaler.fit_transform(data)
    return data, labels, gene_names


# ------------------------------
# 2. DAE-Lin 模型定义
# ------------------------------
class DAE_Lin(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128, 64], dropout=0.2):
        """
        input_dim: number of genes
        latent_dim: dimension of latent space (k)
        hidden_dims: list of hidden layer sizes for encoder
        """
        super(DAE_Lin, self).__init__()
        self.latent_dim = latent_dim

        # 编码器（非线性）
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

        # 线性解码器：权重矩阵 W (input_dim x latent_dim)
        # 注意：解码器没有偏置，输出 = z * W^T
        self.decoder_weight = nn.Parameter(torch.Tensor(input_dim, latent_dim))
        nn.init.xavier_uniform_(self.decoder_weight)

        # 分类头：从 latent 到二分类
        self.classifier = nn.Linear(latent_dim, 1)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        # z: (batch, latent_dim)
        # 输出: (batch, input_dim) = z @ W^T
        return torch.mm(z, self.decoder_weight.T)

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        logits = self.classifier(z)
        return recon, logits, z


# ------------------------------
# 3. 损失函数
# ------------------------------
def loss_function(model,recon_x, x, logits, y, alpha=1.0, beta=1e-4, w_decay=0):
    """
    recon_x: reconstructed expression
    x: original expression
    logits: classifier output (before sigmoid)
    y: labels (0/1)
    alpha: weight for classification loss
    beta: weight for L1 sparsity on decoder weights
    w_decay: weight decay for L2 (optional, not used in original)
    """
    # MSE reconstruction loss
    recon_loss = nn.MSELoss(reduction='mean')(recon_x, x)

    # Binary cross-entropy classification loss
    bce_loss = nn.BCEWithLogitsLoss(reduction='mean')(logits.view(-1), y)

    # L1 sparsity on decoder weight matrix (loading matrix)
    l1_loss = torch.sum(torch.abs(model.decoder_weight))

    total_loss = recon_loss + alpha * bce_loss + beta * l1_loss
    return total_loss, recon_loss, bce_loss, l1_loss


# ------------------------------
# 4. 训练函数
# ------------------------------
def train_model(model, train_loader, val_loader, device, epochs=200, lr=1e-3,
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
            loss, rl, cl, l1 = loss_function(model,recon, batch_x, logits, batch_y, alpha, beta)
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
                loss, _, _, _ = loss_function(model,recon, batch_x, logits, batch_y, alpha, beta)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        if verbose and (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Early stopping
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


# ------------------------------
# 5. 提取基因重要性（基于线性解码器权重 + 随机森林加权）
# ------------------------------
def compute_gene_importance(model, data_tensor, labels, device, n_estimators=100):
    """
    使用训练好的模型，计算每个基因的重要性：
    1. 提取线性解码器权重矩阵 W (p x k)
    2. 用随机森林评估每个潜在维度的重要性
    3. 对基因：重要性 = sum_{j} |W_{g,j}| * RF_importance_j
    """
    model.eval()
    with torch.no_grad():
        # 提取所有样本的 latent 表示
        z_list = []
        loader = DataLoader(TensorDataset(data_tensor), batch_size=64, shuffle=False)
        for batch in loader:
            x_batch = batch[0].to(device)
            z = model.encode(x_batch)
            z_list.append(z.cpu().numpy())
        Z = np.vstack(z_list)  # (n_samples, latent_dim)

    # 训练随机森林评估潜在维度重要性
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(Z, labels.cpu().numpy().ravel())
    latent_importance = rf.feature_importances_  # shape (latent_dim,)

    # 获取解码器权重矩阵
    W = model.decoder_weight.detach().cpu().numpy()  # shape (p, latent_dim)
    # 基因重要性 = sum_j |W_{g,j}| * latent_importance_j
    gene_importance = np.sum(np.abs(W) * latent_importance, axis=1)
    return gene_importance, latent_importance, Z


# ------------------------------
# 6. 主流程：处理单个数据集
# ------------------------------
def process_dataset(file_path, output_dir, latent_dim=32, hidden_dims=[128,64],
                    epochs=200, lr=1e-3, alpha=1.0, beta=1e-4, patience=15,
                    device='cpu', normalize=True):
    """
    对单个数据集执行：
    - 加载数据
    - 训练 DAE-Lin
    - 计算基因重要性
    - 保存重要性到 CSV
    返回：基因重要性 DataFrame, 训练历史
    """
    print(f"\nProcessing: {os.path.basename(file_path)}")
    # 加载数据
    data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
    print(f"Data shape: {data.shape}, samples: {data.shape[0]}, genes: {data.shape[1]}")
    print(f"Class distribution: Control={np.sum(labels==0)}, AD={np.sum(labels==1)}")

    # 转换为 PyTorch 张量
    X = torch.tensor(data, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)

    # 划分训练/验证集 (80/20)
    n_total = len(X)
    n_val = int(0.2 * n_total)
    n_train = n_total - n_val
    train_ds, val_ds = random_split(TensorDataset(X, y), [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    # 创建模型
    input_dim = data.shape[1]
    model = DAE_Lin(input_dim, latent_dim=latent_dim, hidden_dims=hidden_dims).to(device)

    # 训练
    model, history = train_model(model, train_loader, val_loader, device,
                                 epochs=epochs, lr=lr, alpha=alpha, beta=beta,
                                 patience=patience, verbose=True)

    # 计算基因重要性
    gene_imp, latent_imp, Z = compute_gene_importance(model, X, y, device)

    # 创建输出 DataFrame
    imp_df = pd.DataFrame({'gene': gene_names, 'importance': gene_imp})
    # 按重要性降序排列（可选）
    imp_df = imp_df.sort_values('importance', ascending=False).reset_index(drop=True)

    # 保存到 CSV
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    out_path = os.path.join(output_dir, f"{base_name}_DAE_Lin_importance.csv")
    imp_df.to_csv(out_path, index=False)
    print(f"Saved importance scores to {out_path}")

    # 可选：保存训练历史
    hist_df = pd.DataFrame(history)
    hist_path = os.path.join(output_dir, f"{base_name}_training_history.csv")
    hist_df.to_csv(hist_path, index=False)

    return imp_df, hist_df


# ------------------------------
# 7. 批量处理与跨数据集 Z-score 排名（与原 pipeline 兼容）
# ------------------------------
def batch_process_and_rank(input_dir, output_dir, **kwargs):
    """
    扫描 input_dir 下的所有 CSV/XLSX 文件，逐个运行 process_dataset，
    收集所有重要性得分，然后进行跨数据集的 Z-score 标准化并计算最终排名。
    """
    files = glob.glob(os.path.join(input_dir, "*.csv")) + glob.glob(os.path.join(input_dir, "*.xlsx"))
    if not files:
        print(f"No data files found in {input_dir}")
        return

    # 存储每个数据集的基因重要性（原始得分）
    all_imp = {}  # {file_basename: DataFrame with 'gene' and 'importance'}

    for f in tqdm(files, desc="Processing datasets"):
        imp_df, _ = process_dataset(f, output_dir, **kwargs)
        # 将重要性列重命名为数据集名
        base = os.path.splitext(os.path.basename(f))[0]
        all_imp[base] = imp_df.set_index('gene')['importance']

    # 合并所有数据集的重要性为宽表
    imp_all = pd.DataFrame(all_imp).fillna(0)

    # 对数变换 + Z-score 标准化（每个数据集内）
    # 先对数变换（处理右偏）
    imp_log = np.log1p(imp_all)  # log(1+x) 避免负值
    # 对每列（每个数据集）进行 Z-score
    z_scores = (imp_log - imp_log.mean()) / imp_log.std(ddof=0)
    z_scores = z_scores.fillna(0)

    # 最终排名：按平均 Z-score 降序排列
    final_score = z_scores.mean(axis=1)
    final_rank = final_score.sort_values(ascending=False)

    # 保存结果
    final_df = pd.DataFrame({
        'gene': final_rank.index,
        'mean_Z_score': final_rank.values,
        'rank': range(1, len(final_rank)+1)
    })
    final_df.to_csv(os.path.join(output_dir, "final_cross_dataset_ranking.csv"), index=False)
    print(f"Cross-dataset ranking saved to {os.path.join(output_dir, 'final_cross_dataset_ranking.csv')}")
    return final_df


# ------------------------------
# 8. 主函数入口
# ------------------------------
def main():
    parser = argparse.ArgumentParser(description="DAE-Lin model for gene importance learning")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing CSV/XLSX files")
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

    # 批量处理并计算跨数据集排名
    final_ranking = batch_process_and_rank(
        input_dir=args.input_dir,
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