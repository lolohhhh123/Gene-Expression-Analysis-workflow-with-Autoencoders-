#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sensitivity analysis of DAE-Lin hyperparameters α and β.
Uses only datasets that preprocess successfully.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
import sys
from sklearn.ensemble import RandomForestClassifier
# Force CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''
DEVICE = 'cpu'

# Add current directory to path
sys.path.append(os.path.dirname(__file__))

# Import preprocessing and model (assuming DAE_v0_2.py is in the same directory)
# We'll copy the needed functions to avoid import issues if needed.
from DAE_v0_2 import load_and_preprocess, DAE_Lin, train_model, compute_gene_importance
import matplotlib.pyplot as plt
from scipy.stats import skew, probplot
import seaborn as sns
def compute_gene_importance_with_z_transform(model, data_tensor, labels, device,
                                             apply_log=True, save_dir=None, dataset_name=""):
    """
    提取潜在特征 Z，可选对其进行 log1p 变换，然后训练随机森林，
    计算基因重要性。同时保存 Z 变换前后的分布图和数据。
    
    参数:
        model: 训练好的 DAE_Lin 模型
        data_tensor: 输入数据张量 (n_samples, n_features)
        labels: 标签张量 (n_samples,)
        device: torch 设备
        apply_log: 是否对 Z 做 log1p 变换（需要 Z 全部非负，否则自动平移）
        save_dir: 保存分布图和数据的目录，None 则不保存
        dataset_name: 数据集名称，用于文件名
    
    返回:
        gene_importance: 基因重要性数组 (n_genes,)
        latent_importance: 潜在特征重要性数组 (latent_dim,)
        Z_transformed: 用于随机森林的 Z（如果 apply_log=True，则为变换后的 Z）
    """
    model.eval()
    with torch.no_grad():
        z_list = []
        loader = DataLoader(TensorDataset(data_tensor), batch_size=64, shuffle=False)
        for batch in loader:
            x_batch = batch[0].to(device)
            z = model.encode(x_batch)          # shape (batch, latent_dim)
            z_list.append(z.cpu().numpy())
        Z = np.vstack(z_list)                  # (n_samples, latent_dim)

    # 保存原始 Z 的分布信息（如果指定目录）
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        # 保存原始 Z 数据
        np.savetxt(os.path.join(save_dir, f"{dataset_name}_Z_original.csv"), Z, delimiter=',')
        # 绘制原始 Z 各维度的分布（选取前 8 个维度展示）
        n_dims = min(Z.shape[1], 8)
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        for i in range(n_dims):
            ax = axes[i]
            ax.hist(Z[:, i], bins=50, alpha=0.7, color='steelblue')
            ax.set_title(f'Z_dim_{i} (skew={skew(Z[:, i]):.2f})')
        for j in range(n_dims, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle(f'{dataset_name} - Original Z distribution (first {n_dims} dims)')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{dataset_name}_Z_original_hist.png"), dpi=300)
        plt.close()

    # 对 Z 进行变换（如果需要）
    if apply_log:
        # 检查 Z 的最小值，若为负则平移至正数（加一个常数使 min = 1e-6）
        min_z = Z.min()
        if min_z < 0:
            shift = -min_z + 1e-6
            Z_trans = np.log1p(Z + shift)
            print(f"   Z 含有负值，已平移 {shift:.4f} 后取 log1p")
        else:
            Z_trans = np.log1p(Z)
        # 保存变换后的分布图
        if save_dir is not None:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes = axes.flatten()
            for i in range(n_dims):
                ax = axes[i]
                ax.hist(Z_trans[:, i], bins=50, alpha=0.7, color='darkorange')
                ax.set_title(f'transformed Z_dim_{i} (skew={skew(Z_trans[:, i]):.2f})')
            for j in range(n_dims, len(axes)):
                axes[j].set_visible(False)
            plt.suptitle(f'{dataset_name} - Transformed Z (log1p) distribution')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{dataset_name}_Z_transformed_hist.png"), dpi=300)
            plt.close()
            # 保存变换后的 Z 数据
            np.savetxt(os.path.join(save_dir, f"{dataset_name}_Z_transformed.csv"), Z_trans, delimiter=',')
    else:
        Z_trans = Z

    # 随机森林训练（使用 Z_trans）
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(Z_trans, labels.cpu().numpy().ravel())
    latent_importance = rf.feature_importances_

    # 计算基因重要性
    W = model.decoder_weight.detach().cpu().numpy()  # (p, latent_dim)
    gene_importance = np.sum(np.abs(W) * latent_importance, axis=1)

    return gene_importance, latent_importance, Z_trans
# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
DATA_DIR = "/home/hong/GAN/original"
# Manually specify datasets that are known to work (based on earlier runs)
# Use datasets that have been successfully processed before (e.g., from your previous baseline runs)
# Let's filter files that are not problematic: GSE4227, GSE4226, GSE15222, GDS2601, etc.
def get_valid_datasets(data_dir):
    all_files = glob.glob(os.path.join(data_dir, "*.csv")) + glob.glob(os.path.join(data_dir, "*.xlsx"))
    # List of problematic ones (based on error messages)
    problematic = ['GSE37264.csv', 'GSE193391.csv', 'GSE122063.csv', 'GSE117585.csv', 'GSE29378.csv', 'GSE93885.csv','GSE13214.csv']
    valid = [f for f in all_files if os.path.basename(f) not in problematic]
    # Also filter out files that are too large (e.g., > 500,000 genes)
    valid = [f for f in valid if os.path.getsize(f) < 500 * 1024 * 1024]  # < 500MB
    return valid  # Use up to 5 datasets

dataset_files = get_valid_datasets(DATA_DIR)
print(f"Using {len(dataset_files)} datasets: {[os.path.basename(f) for f in dataset_files]}")

ALPHA_VALS = [0.1, 0.5, 1.0, 2.0, 5.0]
BETA_VALS = [1e-5, 1e-4, 1e-3, 1e-2]
LATENT_DIM = 32
EPOCHS = 100  # reduced for speed
PATIENCE = 10
BATCH_SIZE = 32
OUTPUT_DIR = "./sensitivity_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Modified run function with robust error handling
# ------------------------------------------------------------
def run_dae_lin_on_dataset(file_path, alpha, beta, use_z_log=False, save_z_dir=None):
    try:
        data, labels, gene_names = load_and_preprocess(file_path, normalize=True)
        if data.shape[0] == 0 or data.shape[1] == 0:
            print(f"Skipping {os.path.basename(file_path)}: empty after preprocessing")
            return None
        # 可选降采样
        max_genes = 20000
        if data.shape[1] > max_genes:
            idx = np.random.choice(data.shape[1], max_genes, replace=False)
            data = data[:, idx]
            gene_names = [gene_names[i] for i in idx]

        X = torch.tensor(data, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.float32)
        n_total = len(X)
        if n_total < 4:
            print(f"Skipping {os.path.basename(file_path)}: too few samples ({n_total})")
            return None
        n_val = max(1, int(0.2 * n_total))
        n_train = n_total - n_val
        train_ds, val_ds = random_split(TensorDataset(X, y), [n_train, n_val],
                                        generator=torch.Generator().manual_seed(42))
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        input_dim = data.shape[1]
        model = DAE_Lin(input_dim, latent_dim=LATENT_DIM).to(DEVICE)
        model, _ = train_model(model, train_loader, val_loader, DEVICE,
                               epochs=EPOCHS, alpha=alpha, beta=beta,
                               patience=PATIENCE, verbose=False)

        dataset_name = os.path.splitext(os.path.basename(file_path))[0]
        # 调用新函数
        imp, _, _ = compute_gene_importance_with_z_transform(
            model, X, y, DEVICE, apply_log=use_z_log,
            save_dir=save_z_dir, dataset_name=dataset_name
        )
        return pd.Series(imp, index=gene_names)
    except Exception as e:
        print(f"Error on {os.path.basename(file_path)} (α={alpha}, β={beta}): {e}")
        return None
def integrated_analysis_with_z_log(alpha=1.0, beta=1e-4, output_dir="./z_log_analysis"):
    """
    对每个数据集：
      1. 训练 DAE-Lin (固定 alpha, beta)
      2. 提取潜在特征 Z，并保存原始/变换后分布
      3. 使用变换后的 Z 计算基因重要性
      4. 汇总所有数据集的基因重要性，进行跨数据集排名
    """
    os.makedirs(output_dir, exist_ok=True)
    all_imp = {}   # key: dataset_name, value: Series(gene -> importance)

    for f in dataset_files:
        print(f"\nProcessing {os.path.basename(f)} ...")
        # 第二个参数为 use_z_log=True，并指定保存目录
        imp_series = run_dae_lin_on_dataset(
            f, alpha, beta,
            use_z_log=True,
            save_z_dir=os.path.join(output_dir, "z_distributions")
        )
        if imp_series is None:
            continue
        dataset_name = os.path.splitext(os.path.basename(f))[0]
        all_imp[dataset_name] = imp_series

    if len(all_imp) < 2:
        print("不足两个数据集，无法进行跨数据集排名")
        return

    # 合并重要性矩阵
    imp_df = pd.DataFrame(all_imp).fillna(0)
    # 对数变换 + Z-score (对重要性本身再次标准化，便于跨数据集比较)
    imp_log = np.log1p(imp_df)
    z_scores = (imp_log - imp_log.mean()) / imp_log.std(ddof=0)
    z_scores = z_scores.fillna(0)
    final_score = z_scores.mean(axis=1)
    final_rank = final_score.sort_values(ascending=False)

    final_df = pd.DataFrame({
        'gene': final_rank.index,
        'mean_Z_score': final_rank.values,
        'rank': range(1, len(final_rank)+1)
    })
    final_df.to_csv(os.path.join(output_dir, "final_cross_dataset_ranking.csv"), index=False)
    print(f"\n跨数据集排名已保存至 {os.path.join(output_dir, 'final_cross_dataset_ranking.csv')}")
    return final_df
# ------------------------------------------------------------
# Evaluate stability for a given (alpha, beta)
# ------------------------------------------------------------
def evaluate_stability(alpha, beta, dataset_files, top_k=500):
    importance_dict = {}
    for f in dataset_files:
        s = run_dae_lin_on_dataset(f, alpha, beta)
        if s is None:
            return np.nan
        base = os.path.splitext(os.path.basename(f))[0]
        importance_dict[base] = s
    if len(importance_dict) < 2:
        return np.nan
    # Cross-dataset Z-score aggregation
    df_imp = pd.DataFrame(importance_dict).fillna(0)
    df_log = np.log1p(df_imp)
    df_z = (df_log - df_log.mean()) / df_log.std(ddof=0)
    df_z = df_z.fillna(0)
    # Pairwise Jaccard among datasets' own top-k genes (for stability)
    all_sets = []
    for col in importance_dict:
        top_genes = importance_dict[col].sort_values(ascending=False).head(top_k).index
        all_sets.append(set(top_genes))
    jaccards = []
    for (s1, s2) in combinations(all_sets, 2):
        inter = len(s1 & s2)
        union = len(s1 | s2)
        if union > 0:
            jaccards.append(inter / union)
    return np.mean(jaccards) if jaccards else 0.0

# ------------------------------------------------------------
# Parameter scan (sequential)
# ------------------------------------------------------------
def run_parameter_scan():
    param_combos = [(a, b) for a in ALPHA_VALS for b in BETA_VALS]
    print(f"Running {len(param_combos)} parameter combinations on {len(dataset_files)} datasets...")
    results = []
    for a, b in tqdm(param_combos):
        jac = evaluate_stability(a, b, dataset_files, top_k=500)
        results.append(jac)
        print(f"α={a}, β={b} -> Jaccard = {jac}")
    df = pd.DataFrame(param_combos, columns=['alpha', 'beta'])
    df['jaccard'] = results
    return df

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
def plot_sensitivity(df):
    df_clean = df.dropna()
    if df_clean.empty:
        print("No valid results to plot.")
        return
    pivot = df_clean.pivot(index='alpha', columns='beta', values='jaccard')
    # Ensure correct dtype
    pivot = pivot.astype(float)
    # Plot heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt='.4f', cmap='viridis', cbar_kws={'label': 'Jaccard'})
    plt.title('DAE-Lin Stability (Top-500 cross-dataset)')
    plt.xlabel('β (L1 penalty)')
    plt.ylabel('α (classification loss)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_heatmap.png'), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_heatmap.pdf'))
    plt.show()
    # Line plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for b in BETA_VALS:
        sub = df_clean[df_clean['beta'] == b]
        axes[0].plot(sub['alpha'], sub['jaccard'], marker='o', label=f'β={b}')
    axes[0].set_xlabel('α')
    axes[0].set_ylabel('Jaccard')
    axes[0].set_title('Varying α')
    axes[0].legend()
    axes[0].set_xscale('log')
    for a in ALPHA_VALS:
        sub = df_clean[df_clean['alpha'] == a]
        axes[1].plot(sub['beta'], sub['jaccard'], marker='s', label=f'α={a}')
    axes[1].set_xlabel('β')
    axes[1].set_ylabel('Jaccard')
    axes[1].set_title('Varying β')
    axes[1].legend()
    axes[1].set_xscale('log')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_lines.png'), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, 'alpha_beta_lines.pdf'))
    plt.show()

# ------------------------------------------------------------
# Log-transformation analysis
# ------------------------------------------------------------
def examine_log_transforma():
    alpha, beta = 1.0, 1e-4
    for f in dataset_files[:1]:
        s = run_dae_lin_on_dataset(f, alpha, beta)
        if s is None:
            print("Could not run log-transform analysis")
            return
        raw = s.values
        log_vals = np.log1p(raw)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].hist(raw, bins=50, alpha=0.7, color='blue')
        axes[0].set_title('Raw importance')
        axes[1].hist(log_vals, bins=50, alpha=0.7, color='green')
        axes[1].set_title('log1p(importance)')
        from scipy import stats
        sample = log_vals[~np.isnan(log_vals)][:5000]
        if len(sample) > 0:
            stats.probplot(sample, dist="norm", plot=axes[2])
            axes[2].set_title('Q-Q plot (log1p)')
        plt.suptitle('Effect of log-transformation')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'log_transform_effect.png'), dpi=300)
        plt.show()
        from scipy.stats import skew
        print(f"Raw skewness: {skew(raw):.2f} | Log1p skewness: {skew(log_vals):.2f}")

def examine_log_transform():
    """
    对所有数据集进行 log1p 变换效果分析。
    输出：
      1. 每个数据集的统计摘要（数值范围、偏度变化）
      2. 整合对比图：原始 vs log1p 的分布（箱线图 + 直方图网格）
      3. 偏度变化条形图
    """
    from scipy.stats import skew
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import os

    alpha, beta = 1.0, 1e-4       # 固定超参数
    output_dir = "./sensitivity_results"
    os.makedirs(output_dir, exist_ok=True)

    all_raw = []          # 存储每个数据集的原始重要性（list of arrays）
    all_log = []          # 存储每个数据集的 log1p 重要性
    dataset_names = []    # 存储数据集名称
    skew_raw_list = []
    skew_log_list = []
    min_raw_list = []
    max_raw_list = []

    for f in dataset_files:
        s = run_dae_lin_on_dataset(f, alpha, beta)
        if s is None:
            print(f"跳过数据集 {os.path.basename(f)} (处理失败)")
            continue
        raw = s.values
        log_vals = np.log1p(raw)
        name = os.path.splitext(os.path.basename(f))[0]
        dataset_names.append(name)
        all_raw.append(raw)
        all_log.append(log_vals)
        skew_raw_list.append(skew(raw))
        skew_log_list.append(skew(log_vals))
        min_raw_list.append(np.min(raw))
        max_raw_list.append(np.max(raw))

        # 打印每个数据集的诊断信息
        print(f"\n【{name}】")
        print(f"  Raw  → min={np.min(raw):.4e}, max={np.max(raw):.4e}, skew={skew(raw):.4f}")
        print(f"  Log1p→ min={np.min(log_vals):.4e}, max={np.max(log_vals):.4e}, skew={skew(log_vals):.4f}")
        if np.max(raw) < 0.01:
            print("  ⚠️ 警告：原始重要性最大值 < 0.01，log1p(x) ≈ x，变换将无效果。")
        elif skew(raw) > 1.5:
            print("  ✓ 高度右偏，log1p 应能改善正态性。")

    if not all_raw:
        print("没有成功处理的数据集，无法绘制图形。")
        return

    # ---------- 1. 箱线图对比（原始 vs log1p）----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # 原始重要性箱线图
    axes[0].boxplot(all_raw, tick_labels=dataset_names)  # 使用 tick_labels
    axes[0].set_title("Raw Importance (across datasets)")
    axes[0].set_ylabel("Importance")
    # 旋转 x 轴标签
    for ax in axes:
        ax.set_xticklabels(dataset_names, rotation=45, ha='right')

    # log1p 箱线图
    axes[1].boxplot(all_log, tick_labels=dataset_names)
    axes[1].set_title("log1p(Importance)")
    axes[1].set_ylabel("log1p(Importance)")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "log_transform_boxplot.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, "log_transform_boxplot.pdf"))
    plt.show()

    # ---------- 2. 偏度变化条形图 ----------
    x = np.arange(len(dataset_names))
    width = 0.35
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    ax2.bar(x - width/2, skew_raw_list, width, label='Raw', color='steelblue')
    ax2.bar(x + width/2, skew_log_list, width, label='log1p', color='darkorange')
    ax2.set_xticks(x)
    ax2.set_xticklabels(dataset_names, rotation=45)
    ax2.set_ylabel("Skewness")
    ax2.set_title("Skewness reduction after log1p transformation")
    ax2.legend()
    ax2.axhline(0, color='gray', linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "log_transform_skewness.png"), dpi=300)
    plt.show()

    # ---------- 3. 叠加直方图（每个数据集单独子图，最多 4x4）---------
    n_datasets = len(dataset_names)
    cols = min(3, n_datasets)
    rows = (n_datasets + cols - 1) // cols
    fig3, axes3 = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    # 确保 axes3 是一维数组
    if n_datasets == 1:
        axes3 = [axes3]
    else:
        axes3 = axes3.flatten()
    for i, (name, raw, logv) in enumerate(zip(dataset_names, all_raw, all_log)):
        ax = axes3[i]
        ax.hist(raw, bins=50, alpha=0.6, label='Raw', color='blue', density=True)
        ax.hist(logv, bins=50, alpha=0.6, label='log1p', color='orange', density=True)
        ax.set_title(f"{name}\nskew: raw={skew(raw):.2f}, log={skew(logv):.2f}")
        ax.legend()
    # 隐藏多余的子图
    for j in range(i+1, len(axes3)):
        axes3[j].set_visible(False)
    plt.suptitle("Distribution of gene importance: Raw vs log1p", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "log_transform_histograms.png"), dpi=300)
    plt.show()

    # ---------- 4. 保存完整统计表 ----------
    stats_df = pd.DataFrame({
        'Dataset': dataset_names,
        'Raw_min': min_raw_list,
        'Raw_max': max_raw_list,
        'Raw_skew': skew_raw_list,
        'log1p_skew': skew_log_list,
        'Skew_reduction': np.array(skew_raw_list) - np.array(skew_log_list)
    })
    stats_df.to_csv(os.path.join(output_dir, "log_transform_stats.csv"), index=False)
    print("\n统计表已保存至:", os.path.join(output_dir, "log_transform_stats.csv"))
    print(stats_df.to_string())

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
#if __name__ == "__main__":
#    if len(dataset_files) == 0:
#        print("No valid datasets found. Exiting.")
#        sys.exit(1)
#    print("Starting sensitivity analysis (CPU, sequential)...")
#    df = run_parameter_scan()
#    df.to_csv(os.path.join(OUTPUT_DIR, 'sensitivity_results.csv'), index=False)
#    plot_sensitivity(df)
#    examine_log_transform()
if __name__ == "__main__":
    if len(dataset_files) == 0:
        print("No valid datasets found. Exiting.")
        sys.exit(1)

    # 运行基于 Z log 变换的跨数据集排名（固定超参数 alpha=1.0, beta=1e-4）
    integrated_analysis_with_z_log(alpha=1.0, beta=1e-4, output_dir="./z_log_top500_analysis_results")