#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_gene.py - Extract expression data for a given gene from multiple CSV files
and compute differential statistics (AD vs Control).

Case-insensitive gene matching, handles negative fold change gracefully.

Usage:
    python extract_gene.py GENE_SYMBOL [--path DIRECTORY]

Example:
    python extract_gene.py TP53
    python extract_gene.py EGFR --path ./data
"""

import os
import glob
import argparse
import pandas as pd
import numpy as np
from scipy.stats import ttest_ind


def safe_log2_fold_change(fc):
    """
    Compute log2 fold change, handling negative values by preserving sign:
        if fc > 0: log2(fc)
        if fc < 0: -log2(abs(fc))
        if fc == 0 or NaN: NaN
    """
    if pd.isna(fc) or fc == 0:
        return np.nan
    elif fc > 0:
        return np.log2(fc)
    else:  # fc < 0
        return -np.log2(abs(fc))


def process_files(gene_name, path='.'):
    """
    Process all CSV files in the given directory.

    Parameters:
        gene_name (str): Gene symbol to search for (case-insensitive).
        path (str): Directory path containing CSV files.
    """
    csv_files = glob.glob(os.path.join(path, '*.csv'))
    if not csv_files:
        print(f"No CSV files found in '{path}'.")
        return

    summary_records = []
    out_gene = gene_name.strip()

    for file in csv_files:
        try:
            df = pd.read_csv(file)

            gene_col = df.columns[0]
            sample_cols = df.columns[1:]

            # Case-insensitive matching
            gene_series = df[gene_col].astype(str).str.strip().str.upper()
            gene_upper = gene_name.strip().upper()
            gene_row = df[gene_series == gene_upper]

            if gene_row.empty:
                print(f"Gene '{gene_name}' not found in '{os.path.basename(file)}', skipping.")
                continue

            expr = gene_row.iloc[0, 1:]

            # Identify AD and Control columns (column names start with "AD" or "Control")
            ad_cols = [col for col in sample_cols if col.startswith('AD')]
            control_cols = [col for col in sample_cols if col.startswith('Control')]

            if not ad_cols or not control_cols:
                print(f"File '{os.path.basename(file)}' missing AD/Control columns, skipping.")
                continue

            ad_vals = pd.to_numeric(expr[ad_cols], errors='coerce').dropna().values
            control_vals = pd.to_numeric(expr[control_cols], errors='coerce').dropna().values

            if len(ad_vals) == 0 or len(control_vals) == 0:
                print(f"No valid values for gene '{gene_name}' in AD or Control group in '{os.path.basename(file)}', skipping.")
                continue

            mean_ad = np.mean(ad_vals)
            mean_control = np.mean(control_vals)

            # Compute fold change (handle zero denominator)
            if mean_control == 0:
                fold_change = np.nan
            else:
                fold_change = mean_ad / mean_control

            # Compute log2 fold change with sign‑preserving method
            log2_fold_change = safe_log2_fold_change(fold_change)

            # Welch t-test
            try:
                _, p_val = ttest_ind(ad_vals, control_vals, equal_var=False)
            except Exception as e:
                print(f"t-test failed for '{os.path.basename(file)}': {e}")
                p_val = np.nan

            # Save extracted gene row to new CSV
            base, ext = os.path.splitext(file)
            output_file = f"{base}_{out_gene}{ext}"
            gene_row.to_csv(output_file, index=False)
            print(f"Saved: {output_file}")

            summary_records.append({
                'file': os.path.basename(file),
                'mean_AD': mean_ad,
                'mean_Control': mean_control,
                'fold_change': fold_change,
                'log2_fold_change': log2_fold_change,
                'p_value': p_val
            })

        except Exception as e:
            print(f"Error processing file '{file}': {e}")
            continue

    if summary_records:
        summary_df = pd.DataFrame(summary_records)
        summary_df.to_csv('summary.csv', index=False)
        print("\nSummary results saved to 'summary.csv'")
        print(summary_df)
    else:
        print(f"\nGene '{gene_name}' not found in any file. No summary generated.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Extract gene expression data and compute AD vs Control statistics.'
    )
    parser.add_argument('gene', help='Gene symbol (case-insensitive, e.g., TP53)')
    parser.add_argument('--path', default='.', help='Directory containing CSV files (default: current)')
    args = parser.parse_args()
    process_files(args.gene, args.path)