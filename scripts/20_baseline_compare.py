#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
20_baseline_compare.py — DAE-Lin/RRA 排序 vs 传统差异表达元分析排序

回答 R2-10：审稿人要求补"传统对照（协变量校正 DE + 聚合）"，以判断 DAE-Lin 的排序
相对常规方法是否有独立信息。

做法
----
  1. 从原始（已归一）表达矩阵出发，对每个数据集做 Welch t 检验；
  2. 用 Stouffer 合并成跨数据集的 Z（这是标准的 DE 元分析，不涉及任何模型）；
  3. 与 RRA 排序比较：Spearman、top-K Jaccard、重叠基因数；
  4. 可选：把两个排序都送进 GWAS / ADNI 外部验证，做头对头比较。

用法
----
    python3 20_baseline_compare.py \
        --rra results/09_rra/rra_ranking.csv \
        --input normalized_symbols \
        --out results/20_baseline \
        --gwas data/gwas-association-downloaded_2026-08-27-MONDO_0004975.tsv \
        --adni path/to/adni_connectivity.csv
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

ND = NormalDist()
CTRL_KW = ['control', 'ctrl', 'wt', 'wild', 'normal', 'healthy', 'young',
           'non-demented', 'nondemented', 'nci']
CASE_KW = ['ad', 'alzheimer', 'tg', '3xtg', 'app', 'ps1', 'mutant', 'disease', 'old', 'patient']
LABEL_COLS = ['label', 'labels', 'group', 'y', 'class', 'condition', 'diagnosis', 'status']


def _label(name):
    s = str(name).lower()
    if any(k in s for k in CTRL_KW):
        return 0
    if any(k in s for k in CASE_KW):
        return 1
    return None


def load_matrix(path):
    df = pd.read_excel(path, index_col=0) if path.lower().endswith(('.xlsx', '.xls')) \
        else pd.read_csv(path, index_col=0)
    df = df.replace(r'^\s*$', np.nan, regex=True)
    y = None
    for c in list(df.columns):
        if str(c).strip().lower() in LABEL_COLS:
            v = pd.to_numeric(df[c], errors='coerce')
            if v.notna().mean() > 0.9 and set(np.unique(v.dropna())) <= {0, 1}:
                y = v.fillna(0).astype(int).to_numpy()
                df = df.drop(columns=[c])
                break
    if y is None:
        idx = pd.to_numeric(pd.Series(df.index.astype(str)), errors='coerce')
        if idx.notna().mean() > 0.95 and set(np.unique(idx.dropna())) <= {0, 1}:
            y = idx.astype(int).to_numpy()
    if df.shape[0] > df.shape[1] * 2:
        df = df.T
    if y is None:
        names = [str(s) for s in df.index]
        lab = [_label(s) for s in names]
        y = np.array([v if v is not None else 0 for v in lab])
    df = df.loc[:, ~df.columns.duplicated()]
    genes = [str(c).upper() for c in df.columns]
    X = df.apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy(dtype=np.float32)
    return X, y.astype(int), genes


def preprocess(X):
    X = np.asarray(X, dtype=np.float32)
    if X.max() > 100:
        mn = X.min()
        if mn < 0:
            X = X - mn
        X = np.log2(X + 1.0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    return (X - X.mean(0)) / sd


def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 300, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = FPMIN if abs(d) < FPMIN else d
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1.0 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = FPMIN if abs(d) < FPMIN else d
        c = 1.0 + aa / c
        c = FPMIN if abs(c) < FPMIN else c
        d = 1.0 / d
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < EPS:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lb + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_p(t, df):
    if df <= 0 or not np.isfinite(t):
        return 1.0
    return min(1.0, betainc(df / 2.0, 0.5, df / (df + t * t)))


def welch(X, y):
    a, b = X[y == 1], X[y == 0]
    n1, n0 = len(a), len(b)
    v1, v0 = a.var(0, ddof=1), b.var(0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        se = np.sqrt(v1 / n1 + v0 / n0)
        df = (v1 / n1 + v0 / n0) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    bad = (~np.isfinite(se)) | (se <= 0) | (~np.isfinite(df))
    se = np.where(bad, np.nan, se)
    t = (a.mean(0) - b.mean(0)) / se
    df = np.maximum(np.where(np.isfinite(df), df, 1.0), 1.0)
    return t, df


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * n / (rank + 1))
        q[i] = prev
    return q


def spearman(a, b):
    ra = np.asarray(pd.Series(a).rank().to_numpy(), dtype=float)
    rb = np.asarray(pd.Series(b).rank().to_numpy(), dtype=float)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = math.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den else np.nan


def de_meta(input_dirs, min_datasets=5, weight='sqrt_n'):
    """常规 DE 元分析：逐数据集 Welch t -> Stouffer Z -> p -> BH"""
    files, seen = [], set()
    for root in input_dirs:
        if not os.path.isdir(root):
            continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen or '_htr2c' in f:
                continue
            seen.add(ds)
            files.append((ds, f))

    Z, n_of = {}, {}
    for ds, f in files:
        try:
            X, y, genes = load_matrix(f)
        except Exception:
            continue
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if n1 < 3 or n0 < 3 or len(genes) < 500:
            continue
        Xz = preprocess(X)
        t, df = welch(Xz, y)
        pv = np.clip(np.array([t_p(float(a), float(b)) for a, b in zip(t, df)]), 1e-300, 1.0)
        z = np.array([np.sign(ti) * (-ND.inv_cdf(max(1e-300, pi / 2.0))) for ti, pi in zip(t, pv)])
        Z[ds] = dict(zip(genes, z))
        n_of[ds] = len(y)
    if len(Z) < 2:
        raise SystemExit('DE 元分析可用数据集不足')

    names = sorted(Z)
    gi = {}
    for d in Z.values():
        for g in d:
            gi.setdefault(g, len(gi))
    G, D = len(gi), len(names)
    M = np.full((G, D), np.nan)
    for j, ds in enumerate(names):
        M[np.array([gi[g] for g in Z[ds]]), j] = np.array(list(Z[ds].values()))
    w = np.array([math.sqrt(n_of[ds]) if weight == 'sqrt_n' else 1.0 for ds in names])
    W = np.where(np.isfinite(M), w, 0.0)
    Zg = np.nansum(M * W, axis=1) / np.sqrt((W ** 2).sum(axis=1))
    n_ds = np.isfinite(M).sum(axis=1)
    pg = np.array([2.0 * (1.0 - ND.cdf(abs(z))) if np.isfinite(z) else 1.0 for z in Zg])
    qg = bh(pg)
    valid = n_ds >= min_datasets
    pg[~valid] = 1.0
    qg[~valid] = 1.0
    return pd.DataFrame({'gene': list(gi.keys()), 'n_ds': n_ds, 'Z': Zg, 'p': pg, 'q_bh': qg}), names


def jaccard(a, b, k):
    A, B = set(a[:k]), set(b[:k])
    return len(A & B) / max(1, len(A | B))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rra', required=True)
    ap.add_argument('--input', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--topk', nargs='+', type=int, default=[100, 200, 500, 1000])
    ap.add_argument('--min_datasets', type=int, default=5)
    ap.add_argument('--gwas', default='')
    ap.add_argument('--adni', default='')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rra = pd.read_csv(args.rra)
    rra['gene'] = rra['gene'].astype(str).str.upper()
    # RRA：beta 越小越好
    rra = rra.sort_values(['beta', 'k'], ascending=[True, False]).reset_index(drop=True)
    rra_list = rra['gene'].tolist()
    print('RRA 排序: %d 个基因 (q<0.05: %d)' % (len(rra), int((rra['q_bh'] < 0.05).sum())))

    de, names = de_meta(args.input, args.min_datasets)
    de = de.sort_values(['p', 'n_ds'], ascending=[True, False]).reset_index(drop=True)
    de_list = de['gene'].tolist()
    print('DE 元分析: %d 个基因（%d 个数据集）; q<0.05: %d'
          % (len(de), len(names), int((de['q_bh'] < 0.05).sum())))

    common = [g for g in rra_list if g in set(de_list)]
    rho = spearman([rra_list.index(g) for g in common],
                   [de_list.index(g) for g in common]) if len(common) > 100 else np.nan

    rows = []
    for k in args.topk:
        rows.append(dict(topk=k, jaccard=jaccard(rra_list, de_list, k),
                         overlap=len(set(rra_list[:k]) & set(de_list[:k])),
                         rra_only=len(set(rra_list[:k]) - set(de_list[:k])),
                         de_only=len(set(de_list[:k]) - set(rra_list[:k]))))
    C = pd.DataFrame(rows)
    C['spearman_overall'] = rho
    C.to_csv(os.path.join(args.out, 'ranking_overlap.csv'), index=False)

    print('\n=== RRA vs 传统 DE 元分析 ===')
    print(C.round(4).to_string(index=False))
    print('整体 Spearman = %.3f ; 共同基因 %d' % (rho, len(common)))

    summary = dict(n_rra=len(rra), n_de=len(de), n_common=len(common), spearman=rho,
                   rra_q05=int((rra['q_bh'] < 0.05).sum()),
                   de_q05=int((de['q_bh'] < 0.05).sum()),
                   overlap_table=rows,
                   de_datasets=names)

    # ---- 可选：外部验证头对头
    try:
        from scipy.stats import fisher_exact
        HAS_SCIPY = True
    except Exception:
        HAS_SCIPY = False

    if args.gwas and os.path.exists(args.gwas):
        gw = set()
        sep = '\t' if args.gwas.lower().endswith(('.tsv', '.txt')) else ','
        gdf = pd.read_csv(args.gwas, sep=sep, low_memory=False)
        cols = {c.upper(): c for c in gdf.columns}
        if 'P-VALUE' in cols:
            gdf = gdf[pd.to_numeric(gdf[cols['P-VALUE']], errors='coerce') < 5e-8]
        for key in ('MAPPED_GENE', 'REPORTED GENE(S)'):
            if key in cols:
                for v in gdf[cols[key]].dropna().astype(str):
                    for g in re.split(r'\s*(?:,|;|\|| - )\s*', v):
                        g = g.strip().upper()
                        if g and g not in ('-', 'NA', 'NAN'):
                            gw.add(g)
        rows2 = []
        for label, lst in (('DAE-Lin (RRA)', rra_list), ('DE meta-analysis', de_list)):
            bg = set(lst)
            ref = gw & bg
            for k in args.topk:
                top = lst[:k]
                o = len(set(top) & ref)
                exp = len(top) * len(ref) / max(1, len(bg))
                p = fisher_exact([[o, len(top) - o], [len(ref) - o, len(bg) - len(top) - (len(ref) - o)]],
                                 alternative='greater')[1] if HAS_SCIPY else np.nan
                rows2.append(dict(method=label, topk=k, observed=o, expected=round(exp, 2),
                                  fold=round(o / exp, 3) if exp else np.nan, p_fisher=p))
        G2 = pd.DataFrame(rows2)
        G2.to_csv(os.path.join(args.out, 'gwas_headtohead.csv'), index=False)
        print('\n=== GWAS 头对头 ===')
        print(G2.round(4).to_string(index=False))
        summary['gwas_headtohead'] = rows2

    if args.adni and os.path.exists(args.adni):
        a = pd.read_csv(args.adni, low_memory=False)
        gcol = 'Gene' if 'Gene' in a.columns else a.columns[0]
        kcol = 'kTotal' if 'kTotal' in a.columns else None
        amap = dict(zip(a[gcol].astype(str).str.upper(), a[kcol].astype(float)))
        rows3 = []
        for label, lst in (('DAE-Lin (RRA)', rra_list), ('DE meta-analysis', de_list)):
            for k in args.topk:
                top = [amap[g] for g in lst[:k] if g in amap]
                rest = [amap[g] for g in lst[k:] if g in amap]
                if len(top) < 5 or len(rest) < 5:
                    continue
                rows3.append(dict(method=label, topk=k, n_found=len(top),
                                  top_median=round(float(np.median(top)), 4),
                                  rest_median=round(float(np.median(rest)), 4)))
        A2 = pd.DataFrame(rows3)
        A2.to_csv(os.path.join(args.out, 'adni_headtohead.csv'), index=False)
        print('\n=== ADNI 头对头 ===')
        print(A2.to_string(index=False))
        summary['adni_headtohead'] = rows3

    with open(os.path.join(args.out, 'baseline_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
