#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conditional Latent Shift Analysis (CLSA) for FiLM-DAE-Lin models.
Computes causal effect estimates for each gene across datasets.

Usage:
python compute_clsa.py --model_dir /path/to/models --data_dir /path/to/original_data --output_dir ./clsa_results

Assumptions:
- Model files are named as {dataset_base}_model.pth
- Data files are named as {dataset_base}.csv or .xlsx
- Model architecture matches FiLM_DAE_Lin (latent_dim, hidden_dims, etc.)
- Preprocessing is the same as used in training: load_and_preprocess function.
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import argparse
from tqdm import tqdm

# Reuse the model and preprocessing from DAE_v0.5
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from DAE_v0_5 import load_and_preprocess, FiLM_DAE_Lin
except ImportError:
    from DAE_v0.5 import load_and_preprocess, FiLM_DAE_Lin


def compute_clsa(model, data_tensor, labels, device):
    """
    Compute conditional latent shift and gene-level causal effects.
    Returns delta_x, z_ctrl, z_ad.
    """
    model.eval()
    z_list = []
    cond_list = []
    with torch.no_grad():
        loader = DataLoader(TensorDataset(data_tensor, labels), batch_size=64, shuffle=False)
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            z = model.encode(batch_x, batch_y)  # needs condition labels
            z_list.append(z.cpu().numpy())
            cond_list.append(batch_y.cpu().numpy())
    Z = np.vstack(z_list)          # (n_samples, latent_dim)
    Conds = np.concatenate(cond_list)  # (n_samples,)
    
    # Condition means
    z_ctrl = Z[Conds == 0].mean(axis=0)
    z_ad = Z[Conds == 1].mean(axis=0)
    delta_z = z_ad - z_ctrl        # (latent_dim,)
    
    # Decoder weight matrix
    W = model.decoder_weight.detach().cpu().numpy()  # (n_genes, latent_dim)
    delta_x = delta_z @ W.T        # (n_genes,)
    
    return delta_x, z_ctrl, z_ad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True, help="Directory containing .pth model files")
    parser.add_argument("--data_dir", required=True, help="Directory containing original data files (CSV/XLSX)")
    parser.add_argument("--output_dir", default="./clsa_results", help="Output directory for CLSA results")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--latent_dim", type=int, default=32, help="Model latent dimension (must match training)")
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[128,64], help="Model hidden dims (must match training)")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    # Find all model files
    model_files = glob.glob(os.path.join(args.model_dir, "*_model.pth"))
    if not model_files:
        print("No model files found in", args.model_dir)
        return
    
    for model_path in tqdm(model_files, desc="Processing"):
        base = os.path.splitext(os.path.basename(model_path))[0].replace("_model", "")
        data_path_candidates = [
            os.path.join(args.data_dir, base + ".csv"),
            os.path.join(args.data_dir, base + ".xlsx")
        ]
        data_path = None
        for p in data_path_candidates:
            if os.path.exists(p):
                data_path = p
                break
        if data_path is None:
            print(f"Warning: No data file found for {base}, skipping.")
            continue
        
        # Load and preprocess data (same as training)
        try:
            data, labels, gene_names = load_and_preprocess(data_path, normalize=True)
        except Exception as e:
            print(f"Error preprocessing {data_path}: {e}, skipping.")
            continue
        
        X = torch.tensor(data, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.float32)
        
        # Build model architecture
        input_dim = data.shape[1]
        model = FiLM_DAE_Lin(input_dim, latent_dim=args.latent_dim, hidden_dims=args.hidden_dims).to(device)
        # Load weights
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        
        # Compute CLSA
        delta_x, z_ctrl, z_ad = compute_clsa(model, X, y, device)
        
        # Save results
        out_df = pd.DataFrame({
            'gene': gene_names,
            'causal_effect': delta_x,
            'z_ctrl_mean': z_ctrl,
            'z_ad_mean': z_ad,
            'delta_z': z_ad - z_ctrl
        })
        out_path = os.path.join(args.output_dir, f"{base}_clsa.csv")
        out_df.to_csv(out_path, index=False)
        print(f"Saved CLSA for {base} to {out_path}")

if __name__ == "__main__":
    main()