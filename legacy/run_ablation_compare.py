#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare Full DAE-Lin (alpha=1.0) vs No_ClassLoss (alpha=0.0) across three groups:
- AD_only: human Alzheimer's disease datasets
- Aging_only: human aging datasets
- Combined: AD + Aging

All raw input files are first converted to official gene symbols (human).
Then the same DAE-Lin pipeline is applied to each group.
Output: cross-dataset Jaccard (top100/200/500/1000) and Spearman correlation with ADNI kTotal.
"""

import os
import sys
import glob
import re
import argparse
import numpy as np
import pandas as pd
import torch
import mygene
from itertools import combinations
from scipy.stats import spearmanr
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.ensemble import RandomForestClassifier

# Import DAE-Lin components from your existing DAE_v0.3.py
from DAE_v0_3 import DAE_Lin, train_model, compute_gene_importance, load_and_preprocess

# ----------------------------------------------------------------------
# 1. Gene symbol conversion (official human gene symbols)
# ----------------------------------------------------------------------
mg = mygene.MyGeneInfo()

# Types of genes to skip (non-coding, pseudogenes, etc.)
SKIP_TYPES = {
    'pseudogene', 'miRNA', 'snRNA', 'snoRNA', 'rRNA', 'lncRNA',
    'scRNA', 'sRP_RNA', 'telomerase_RNA', 'vault_RNA', 'Y_RNA',
    'misc_RNA', 'Mt_rRNA', 'Mt_tRNA', 'Mt_tRNA_pseudogene'
}

def is_official_symbol(s):
    """Heuristic: official symbols are usually uppercase letters, digits, hyphens."""
    return bool(re.match(r'^[A-Z0-9\-]+$', str(s))) and not str(s).startswith('ENS')

def clean_affy_probe(probe):
    """Remove '_at' suffix from Affymetrix probes."""
    return probe[:-3] if probe.endswith('_at') else probe

def convert_to_official_symbol(raw_ids_list):
    """
    Convert a list of raw gene identifiers (probes, ensembl, symbols, etc.)
    to official human gene symbols. Returns dict {raw_id: symbol or None}.
    """
    result = {}
    to_query = []
    # Keep already-official symbols as is
    for rid in raw_ids_list:
        rid_str = str(rid).strip()
        if is_official_symbol(rid_str):
            result[rid_str] = rid_str
        else:
            to_query.append(rid_str)

    if not to_query:
        return result

    # Clean Affy probes
    cleaned_map = {}
    cleaned_set = set()
    for rid in to_query:
        cleaned = clean_affy_probe(rid)
        cleaned_map[rid] = cleaned
        cleaned_set.add(cleaned)

    try:
        query_results = mg.querymany(
            list(cleaned_set),
            scopes='ensembl.gene,refseq,symbol,alias,affy.probeset,entrezgene,accession.uniprot,mirbase',
            fields='symbol,type_of_gene',
            species='human',
            returnall=True,
            verbose=False
        )
    except Exception as e:
        print(f"Batch query failed: {e}")
        return result

    cleaned_to_symbol = {}
    for hit in query_results.get('out', []):
        q = hit.get('query')
        sym = hit.get('symbol')
        gtype = hit.get('type_of_gene', 'unknown')
        if q and sym and gtype not in SKIP_TYPES:
            cleaned_to_symbol[q] = sym

    for rid in to_query:
        cleaned = cleaned_map[rid]
        result[rid] = cleaned_to_symbol.get(cleaned)  # None if not found
    return result

def convert_file_to_symbols(file_path, output_dir, normalize=False):
    """
    Load a raw expression file, convert gene identifiers to official symbols,
    merge duplicate symbols by mean, and save as CSV (samples as rows, genes as columns).
    Returns output file path.
    """
    # Load using your existing function (without normalization)
    data, labels, gene_names = load_and_preprocess(file_path, normalize=normalize)
    # data: (n_samples, n_genes)

    # Convert gene names to symbols
    mapping = convert_to_official_symbol(gene_names)
    new_gene_names = []
    new_data_cols = []
    for i, orig in enumerate(gene_names):
        sym = mapping.get(orig)
        if sym is not None and sym != '':
            new_gene_names.append(sym)
            new_data_cols.append(data[:, i])

    if not new_gene_names:
        raise ValueError(f"No genes could be mapped for {file_path}")

    # Create DataFrame, merge duplicate symbols by mean
    df = pd.DataFrame(np.column_stack(new_data_cols), columns=new_gene_names)
    if df.columns.duplicated().any():
        df = df.T.groupby(level=0).mean().T

    # Use original sample names as index
    df.index = labels  # labels are sample names from load_and_preprocess
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, os.path.basename(file_path).replace('.xlsx', '.csv').replace('.xls', '.csv'))
    df.to_csv(out_path)
    print(f"Converted {os.path.basename(file_path)} -> {out_path}: {df.shape[1]} genes, {df.shape[0]} samples")
    return out_path

# ----------------------------------------------------------------------
# 2. Training and evaluation functions (adapted for groups)
# ----------------------------------------------------------------------
def train_on_filelist(file_paths, output_dir, alpha, beta=1e-4, device='cpu'):
    """Train DAE-Lin (Full or No_ClassLoss) on each file in list, save importance CSV."""
    os.makedirs(output_dir, exist_ok=True)
    for f in tqdm(file_paths, desc=f"Training alpha={alpha}"):
        base = os.path.splitext(os.path.basename(f))[0]
        out_file = os.path.join(output_dir, f"{base}_importance.csv")
        if os.path.exists(out_file):
            continue
        try:
            # Load and normalize (StandardScaler per gene)
            data, labels, gene_names = load_and_preprocess(f, normalize=True)
            if data.shape[0] < 4:
                print(f"Skipping {base}: too few samples")
                continue
            # Limit genes for speed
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
            model = DAE_Lin(input_dim, latent_dim=32).to(device)
            model, _ = train_model(model, train_loader, val_loader, device,
                                   epochs=200, alpha=alpha, beta=beta,
                                   patience=15, verbose=False)
            gene_imp, _, _ = compute_gene_importance(model, X, y, device)
            imp_df = pd.DataFrame({'gene': gene_names, 'importance': gene_imp})
            imp_df = imp_df.sort_values('importance', ascending=False).reset_index(drop=True)
            imp_df.to_csv(out_file, index=False)
        except Exception as e:
            print(f"Error on {base}: {e}")

def cross_dataset_jaccard(imp_dir, top_k_list=[100,200,500,1000,2000]):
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

def aggregate_ranking(imp_dir, output_csv):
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
    final_df = pd.DataFrame({
        'gene': final_rank.index,
        'mean_Z_score': final_rank.values,
        'rank': range(1, len(final_rank)+1)
    })
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    final_df.to_csv(output_csv, index=False)
    return final_df

def correlation_with_ktotal(ranking_csv, ktotal_file):
    rank_df = pd.read_csv(ranking_csv)
    kt_df = pd.read_csv(ktotal_file)
    rank_df['gene'] = rank_df['gene'].str.upper()
    kt_df['Gene'] = kt_df['Gene'].str.upper()
    merged = pd.merge(rank_df, kt_df[['Gene', 'kTotal']],
                      left_on='gene', right_on='Gene', how='inner')
    if len(merged) == 0:
        return np.nan, np.nan
    rho, p = spearmanr(merged['mean_Z_score'], merged['kTotal'])
    return rho, p

# ----------------------------------------------------------------------
# 3. Main workflow
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ad_raw_dir", required=True, help="Raw AD expression files (before conversion)")
    parser.add_argument("--aging_raw_dir", required=True, help="Raw aging expression files")
    parser.add_argument("--ktotal_file", required=True, help="ADNI kTotal CSV (columns: Gene, kTotal)")
    parser.add_argument("--output_base", default="./classloss_comparison", help="Output directory")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--skip_conversion", action="store_true", help="Use already converted files")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Step 1: Convert raw files to official gene symbols
    # ------------------------------------------------------------------
    converted_dir = os.path.join(args.output_base, "converted_symbol")
    if not args.skip_conversion:
        print("Converting AD raw files...")
        ad_files_converted = []
        ad_raw = glob.glob(os.path.join(args.ad_raw_dir, "*.csv")) + glob.glob(os.path.join(args.ad_raw_dir, "*.xlsx"))
        for f in tqdm(ad_raw):
            try:
                out = convert_file_to_symbols(f, os.path.join(converted_dir, "AD"))
                ad_files_converted.append(out)
            except Exception as e:
                print(f"Failed to convert {f}: {e}")

        print("Converting Aging raw files...")
        aging_files_converted = []
        aging_raw = glob.glob(os.path.join(args.aging_raw_dir, "*.csv")) + glob.glob(os.path.join(args.aging_raw_dir, "*.xlsx"))
        for f in tqdm(aging_raw):
            try:
                out = convert_file_to_symbols(f, os.path.join(converted_dir, "Aging"))
                aging_files_converted.append(out)
            except Exception as e:
                print(f"Failed to convert {f}: {e}")
    else:
        ad_files_converted = glob.glob(os.path.join(converted_dir, "AD", "*.csv"))
        aging_files_converted = glob.glob(os.path.join(converted_dir, "Aging", "*.csv"))

    print(f"AD converted files: {len(ad_files_converted)}")
    print(f"Aging converted files: {len(aging_files_converted)}")
    if len(ad_files_converted) < 2 or len(aging_files_converted) < 2:
        print("Need at least 2 datasets per group for cross-dataset analysis.")
        sys.exit(1)

    combined_files = ad_files_converted + aging_files_converted

    groups = {
        "AD_only": ad_files_converted,
        "Aging_only": aging_files_converted,
        "Combined": combined_files
    }

    # ------------------------------------------------------------------
    # Step 2: Train Full (alpha=1.0) and No_ClassLoss (alpha=0.0) for each group
    # ------------------------------------------------------------------
    models = {"Full": 1.0, "No_ClassLoss": 0.0}
    results_rows = []

    for group_name, file_list in groups.items():
        print(f"\n=== Processing {group_name} ({len(file_list)} datasets) ===")
        for model_name, alpha in models.items():
            out_dir = os.path.join(args.output_base, model_name, group_name)
            train_on_filelist(file_list, out_dir, alpha=alpha, beta=1e-4, device=args.device)

            jaccard = cross_dataset_jaccard(out_dir)
            ranking_csv = os.path.join(out_dir, "final_ranking.csv")
            aggregate_ranking(out_dir, ranking_csv)
            rho, p = correlation_with_ktotal(ranking_csv, args.ktotal_file)

            row = {
                "Group": group_name,
                "Model": model_name,
                "Top100_Jaccard": jaccard.get(100, np.nan),
                "Top200_Jaccard": jaccard.get(200, np.nan),
                "Top500_Jaccard": jaccard.get(500, np.nan),
                "Top1000_Jaccard": jaccard.get(1000, np.nan),
                "Spearman_rho": rho,
                "Spearman_p": p
            }
            results_rows.append(row)
            print(f"  {model_name}: Jaccard@200={row['Top200_Jaccard']:.4f}, ρ={rho:.3f}")

    # ------------------------------------------------------------------
    # Step 3: Save results
    # ------------------------------------------------------------------
    summary_df = pd.DataFrame(results_rows)
    summary_csv = os.path.join(args.output_base, "results_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSummary saved to {summary_csv}")
    print(summary_df.to_string())

if __name__ == "__main__":
    main()