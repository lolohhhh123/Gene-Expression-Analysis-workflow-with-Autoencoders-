#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run LDVAE (LinearSCVI) on all datasets, compute gene importance,
perform cross-dataset ranking, and evaluate consistency.
"""
import tqdm
tqdm.auto = tqdm

import os
import glob
import numpy as np
import pandas as pd
import torch
import anndata as ad
import scvi
from sklearn.ensemble import RandomForestClassifier
from tqdm import tqdm
import argparse
from utils import load_and_preprocess, cross_dataset_consistency, correlation_with_ktotal, aggregate_rankings

def run_ldvae_on_dataset(file_path, output_dir, latent_dim=32, max_epochs=200, device='cpu'):
    """训练 LDVAE，提取基因重要性，返回 Series"""
    print(f"\nProcessing {os.path.basename(file_path)}")
    # LDVAE 需要非负整数计数数据，不进行标准化
    data, labels, gene_names = load_and_preprocess(file_path, normalize=False)
    if data.shape[0] < 6 or data.shape[1] < 100:
        print(f"Skipping: too few samples ({data.shape[0]}) or genes ({data.shape[1]})")
        return None

    # 限制基因数量以加速
    max_genes = 50000
    if data.shape[1] > max_genes:
        idx = np.random.choice(data.shape[1], max_genes, replace=False)
        data = data[:, idx]
        gene_names = [gene_names[i] for i in idx]

    # 构建 AnnData 对象
    adata = ad.AnnData(X=data)
    adata.var_names = gene_names
    adata.obs['condition'] = labels.astype(int)
    # 构建 AnnData 对象后，在 adata.obs 里设置 batch 和 label 信息
    adata.obs['batch'] = 'single_batch'  # 所有样本共用一个批次名，效果等同于 None
    adata.obs['cell_type'] = ['Control' if l == 0 else 'AD' for l in labels]  # 示例标签
    # 设置模型
    scvi.model.LinearSCVI.setup_anndata(adata,batch_key='batch',labels_key='cell_type',layer=None)
    model = scvi.model.LinearSCVI(adata, n_latent=latent_dim)
    # 训练
    try:
        model.train(max_epochs=max_epochs, plan_kwargs={"lr": 1e-3}, use_gpu=(device == 'cuda'))
    except Exception as e:
        print(f"Training failed: {e}")
        return None

    # 获取载荷矩阵 (基因 × 隐变量)
    loadings = model.get_loadings()  # shape (n_genes, n_latent)
    Z = model.get_latent_representation()  # shape (n_samples, n_latent)

    # 随机森林对隐变量重要性评分
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(Z, labels)
    latent_importance = rf.feature_importances_

    # 基因重要性 = Σ_j |W_ij| * importance_j
    gene_importance = np.sum(np.abs(loadings) * latent_importance, axis=1)

    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    imp_df = pd.DataFrame({'gene': gene_names, 'importance': gene_importance})
    imp_df = imp_df.sort_values('importance', ascending=False).reset_index(drop=True)
    out_path = os.path.join(output_dir, f"{base_name}_LDVAE_importance.csv")
    imp_df.to_csv(out_path, index=False)
    print(f"Saved to {out_path}")
    return imp_df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", default="./LDVAE_results")
    parser.add_argument("--ktotal_file", required=True)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--max_epochs", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # 设置随机种子
    scvi.settings.seed = 42
    torch.manual_seed(42)
    np.random.seed(42)

    # 处理所有数据集
    files = glob.glob(os.path.join(args.input_dir, "*.csv")) + \
            glob.glob(os.path.join(args.input_dir, "*.xlsx"))
    for f in tqdm(files):
        try:
            run_ldvae_on_dataset(f, args.output_dir,
                                 latent_dim=args.latent_dim,
                                 max_epochs=args.max_epochs,
                                 device=args.device)
        except Exception as e:
            print(f"Error on {os.path.basename(f)}: {e}")

    # 跨数据集排名
    aggregate_rankings(args.output_dir, args.output_dir,
                       pattern="*_LDVAE_importance.csv",
                       method_name="LDVAE")

    # 评估
    consistency = cross_dataset_consistency(args.output_dir, pattern="*_LDVAE_importance.csv")
    ranking_file = os.path.join(args.output_dir, "final_cross_dataset_ranking_LDVAE.csv")
    if os.path.exists(ranking_file):
        rho, p = correlation_with_ktotal(ranking_file, args.ktotal_file)
        print("\n=== LDVAE Evaluation ===")
        print(f"Jaccard consistency: {consistency}")
        print(f"Spearman ρ vs ADNI kTotal: {rho:.4f}, p={p:.4e}")

if __name__ == "__main__":
    main()