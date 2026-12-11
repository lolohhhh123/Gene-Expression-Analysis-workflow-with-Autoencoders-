#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_labels.py — 检查每个表达矩阵的“病例/对照”标签是否与已知 AD 转录特征一致。

支持三种常见格式（自动识别）：
  A. 样本为行、标签在行索引里（索引值为 0/1）        <- symbol/AD 这种
  B. 样本为行、另有 label/group/y 列
  C. 样本为列、列名含 AD/Control 等关键词           <- data/*.csv 这种

判读
----
    canonical_score = (AD 上调标志基因中 Δ>0 的比例 + AD 下调标志基因中 Δ<0 的比例)/2
        ≈1.0 标签正常且数据有 AD 信号
        ≈0.5 标签随机、或该数据本身没有 AD 信号
        ≈0.0 方向整体相反（AD 当成 control，或组织不适用）

用法
----
    python3 audit_labels.py path/to/matrices --out audit_AD.csv
    python3 audit_labels.py DIR1 DIR2 DIR3 --out audit_all.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

UP = ['GFAP', 'CD44', 'SERPINA3', 'VIM', 'C3', 'TYROBP', 'AIF1', 'CD68', 'SPP1', 'CHI3L1']
DOWN = ['SYN1', 'SNAP25', 'GRIN1', 'SLC17A7', 'CAMK2A', 'NRGN', 'GAP43', 'SYN2', 'SYT1', 'GRIA1']
CTRL_KW = ['control', 'ctrl', 'wt', 'wild', 'normal', 'healthy', 'young',
           'non-demented', 'nondemented', 'nci']
CASE_KW = ['ad', 'alzheimer', 'tg', '3xtg', 'app', 'ps1', 'mutant', 'disease', 'old', 'patient']
LABEL_COLS = ['label', 'labels', 'group', 'y', 'class', 'condition', 'diagnosis', 'status']


def parse_label(name):
    s = str(name).lower()
    for kw in CTRL_KW:
        if kw in s:
            return 0
    for kw in CASE_KW:
        if kw in s:
            return 1
    return None


def looks_like_gene(x):
    s = str(x)
    return s.isupper() and any(c.isalpha() for c in s) and len(s) <= 20


def load_matrix(path):
    """返回 (num: samples x genes DataFrame, y: np.array or None, fmt: str)"""
    if path.lower().endswith(('.xlsx', '.xls')):
        df = pd.read_excel(path, index_col=0)
    else:
        df = pd.read_csv(path, index_col=0)
    df = df.replace(r'^\s*$', np.nan, regex=True)

    # --- B: 显式 label 列
    for c in df.columns:
        if str(c).strip().lower() in LABEL_COLS:
            y = pd.to_numeric(df[c], errors='coerce')
            if y.notna().mean() > 0.9 and set(np.unique(y.dropna())) <= {0, 1}:
                return df.drop(columns=[c]), y.fillna(0).astype(int).values, 'label_col'

    # --- A: 索引就是 0/1 标签
    idx_num = pd.to_numeric(pd.Series(df.index.astype(str)), errors='coerce')
    if idx_num.notna().mean() > 0.95 and set(np.unique(idx_num.dropna())) <= {0, 1}:
        return df, idx_num.astype(int).values, 'label_in_index'

    # --- C/D: 判断方向
    gene_like_rows = np.mean([looks_like_gene(i) for i in df.index[:200]])
    gene_like_cols = np.mean([looks_like_gene(i) for i in df.columns[:200]])
    if gene_like_rows > 0.6 and gene_like_cols < 0.6:
        df = df.T                     # 行是基因 -> 转成 samples x genes
        names = [str(s) for s in df.index]
        return df, None, 'samples_rows_' + ('named' if any(parse_label(n) is not None for n in names) else 'numeric')
    names = [str(s) for s in df.index]
    return df, None, 'samples_rows'


def audit(path, verbose=True):
    df, y, fmt = load_matrix(path)
    samples = [str(s) for s in df.index]
    if y is None:
        labels = [parse_label(s) for s in samples]
        n_unknown = sum(1 for l in labels if l is None)
        y = np.array([l if l is not None else 0 for l in labels])
        name_examples = ' | '.join([s for s, l in zip(samples, labels) if l is None][:6])
    else:
        n_unknown = 0
        name_examples = ''

    n_case = int((y == 1).sum())
    n_ctrl = int((y == 0).sum())
    out = dict(file=os.path.basename(path), fmt=fmt, n_samples=len(y), n_genes=df.shape[1],
               n_case=n_case, n_ctrl=n_ctrl, n_unparsed=n_unknown,
               unparsed_examples=name_examples,
               canonical_score=np.nan, n_markers=0, s_up=np.nan, s_dn=np.nan)

    if n_case >= 3 and n_ctrl >= 3:
        cols = {str(c).upper(): c for c in df.columns}
        ups = [cols[g] for g in UP if g in cols]
        dns = [cols[g] for g in DOWN if g in cols]
        if len(ups) + len(dns) >= 4:
            num = df.apply(pd.to_numeric, errors='coerce')

            def delta(genes):
                if not genes:
                    return np.array([])
                v = num[genes].to_numpy(dtype=float)
                return v[y == 1].mean(0) - v[y == 0].mean(0)

            du, dd = delta(ups), delta(dns)
            s_up = float(np.mean(du > 0)) if du.size else np.nan
            s_dn = float(np.mean(dd < 0)) if dd.size else np.nan
            parts = [x for x in (s_up, s_dn) if not np.isnan(x)]
            out.update(canonical_score=float(np.mean(parts)) if parts else np.nan,
                       n_markers=len(ups) + len(dns), s_up=s_up, s_dn=s_dn)

    if verbose:
        sc = ('%.2f' % out['canonical_score']) if not np.isnan(out['canonical_score']) else 'NA'
        print('%-24s %-18s n=%-5d case=%-4d ctrl=%-4d mk=%-3d score=%-5s up=%-5s dn=%-5s'
              % (out['file'], fmt, out['n_samples'], n_case, n_ctrl, out['n_markers'], sc,
                 ('%.2f' % out['s_up']) if not np.isnan(out['s_up']) else 'NA',
                 ('%.2f' % out['s_dn']) if not np.isnan(out['s_dn']) else 'NA'))
        if name_examples and n_unknown:
            print('      未解析样本名: %s' % name_examples)
    return out


def main():
    ap = argparse.ArgumentParser(description='Audit case/control labels of expression matrices.')
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', default='audit_labels.csv')
    ap.add_argument('--ext', default='.csv,.xlsx')
    args = ap.parse_args()
    exts = tuple(e.strip().lower() for e in args.ext.split(','))
    rows = []
    for d in args.dirs:
        files = [d] if os.path.isfile(d) else sorted(
            os.path.join(d, f) for f in os.listdir(d)
            if f.lower().endswith(exts) and not f.startswith('.'))
        if not files:
            continue
        print('\n### %s  (%d files)' % (d, len(files)))
        for f in files:
            try:
                rows.append(audit(f))
            except Exception as e:
                print('  ERROR %-40s %s' % (os.path.basename(f), e))
    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(args.out, index=False)
        sc = out['canonical_score']
        print('\nwrote %s (%d rows)' % (args.out, len(out)))
        print('得分分布: >=0.75 有用 %d ; 0.5-0.75 弱 %d ; <0.5 可疑/反向 %d ; 无法评估 %d'
              % (int((sc >= 0.75).sum()), int(((sc >= 0.5) & (sc < 0.75)).sum()),
                 int((sc < 0.5).sum()), int(sc.isna().sum())))
    return 0


if __name__ == '__main__':
    sys.exit(main())
