#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
14_meta_stouffer.py — 逐数据集 t 检验的 Stouffer 元分析（利用效应量，功效远高于符号检验）

为什么不用符号检验
------------------
符号检验只看方向、丢弃效应量，在覆盖率低（每个基因只有 3–15 个数据集）时最小 p 只有
1e-4 量级，永远过不了 2 万基因的多重校正。而观测组间差有**有效的标准误**（Welch t），
可以做标准的固定效应元分析：

    每个数据集：Welch t_gd, df_gd -> 双尾 p_gd -> z_gd = sign(t)·Φ⁻¹(1 − p_gd/2)
    合并：      Z_g = Σ_d w_d z_gd / sqrt(Σ_d w_d²),   w_d = sqrt(n_d)
    检验：      p_g = 2(1 − Φ(|Z_g|))，BH 校正

说明：w_d 用 sqrt(n) 是 Stouffer 的标准做法；变换后的 z 近似服从 N(0,1)。
      各数据集来自不同研究，近似独立（同一研究家族的重复数据集要用 --one_per_family 去掉）。

用法
----
    python3 14_meta_stouffer.py --input normalized_symbols \
        --out results/14_stouffer --min_datasets 5 \
        --family configs/families.txt --one_per_family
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
MITO = re.compile(r'^(NDUF|COX[0-9]|COX4|ATP5|ATP6|SDH[A-D]|UQCR|CYC1|TOMM|TIMM|MT-|SLC25A)')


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
    m1, m0 = a.mean(0), b.mean(0)
    v1, v0 = a.var(0, ddof=1), b.var(0, ddof=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        se = np.sqrt(v1 / n1 + v0 / n0)
        df = (v1 / n1 + v0 / n0) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    # 两组方差都为 0 的基因：无法检验，置为缺失（后续 nan 会被跳过）
    bad = (~np.isfinite(se)) | (se <= 0) | (~np.isfinite(df))
    se = np.where(bad, np.nan, se)
    t = (m1 - m0) / se
    df = np.where(np.isfinite(df), df, 1.0)
    df = np.maximum(df, 1.0)
    return t, df, m1 - m0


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', default='')
    ap.add_argument('--exclude', default='')
    ap.add_argument('--family', default='')
    ap.add_argument('--one_per_family', action='store_true')
    ap.add_argument('--min_datasets', type=int, default=5)
    ap.add_argument('--min_class', type=int, default=3)
    ap.add_argument('--min_genes', type=int, default=500)
    ap.add_argument('--exclude_regex', default='_htr2c')
    ap.add_argument('--topk', type=int, default=500)
    ap.add_argument('--weight', default='sqrt_n', choices=['sqrt_n', 'equal'])
    ap.add_argument('--n_perm', type=int, default=0,
                    help='>0 时用标签置换建立 Z 的经验零分布（推荐 100–200）')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    names = [s.strip() for s in args.datasets.split(',') if s.strip()]
    excl = {s.strip() for s in args.exclude.split(',') if s.strip()}
    files, seen = [], set()
    for root in args.input:
        if not os.path.isdir(root):
            continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen or ds in excl or (names and ds not in names):
                continue
            if args.exclude_regex and re.search(args.exclude_regex, f):
                continue
            seen.add(ds)
            files.append((ds, f))

    fam = {}
    if args.family and os.path.exists(args.family):
        for line in open(args.family, encoding='utf-8-sig'):
            part = re.split(r'[\t, ]+', line.strip())
            if len(part) >= 2:
                fam[part[0]] = part[1]

    Z, deps, RAW = {}, {}, {}
    for ds, f in files:
        try:
            X, y, genes = load_matrix(f)
        except Exception as e:
            print('skip %-14s %s' % (ds, e)); continue
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if len(genes) < args.min_genes or n1 < args.min_class or n0 < args.min_class:
            print('skip %-14s n=%d (%d/%d) genes=%d' % (ds, len(y), n1, n0, len(genes))); continue
        Xz = preprocess(X)
        t, df, delta = welch(Xz, y)
        # 用下尾 p/2 求 z，避免 1-p/2 在浮点下舍入为 1
        pv = np.array([t_p(float(a), float(b)) for a, b in zip(t, df)])
        pv = np.clip(pv, 1e-300, 1.0)
        z = np.array([np.sign(ti) * (-ND.inv_cdf(max(1e-300, pi / 2.0)))
                      for ti, pi in zip(t, pv)])
        Z[ds] = dict(zip(genes, z))
        RAW[ds] = dict(X=Xz, y=y)
        deps[ds] = dict(n=len(y), n_case=n1, n_ctrl=n0, n_genes=len(genes))
        print('  %-14s n=%-4d (%d/%d) genes=%d' % (ds, len(y), n1, n0, len(genes)))

    if args.one_per_family and fam:
        keep = {}
        for ds in Z:
            g = fam.get(ds, ds)
            if g not in keep or deps[ds]['n'] > deps[keep[g]]['n']:
                keep[g] = ds
        drop = [d for d in Z if d not in keep.values()]
        for d in drop:
            print('  [family] 去掉 %s' % d)
        Z = {d: v for d, v in Z.items() if d in keep.values()}

    if len(Z) < 2:
        raise SystemExit('可用数据集少于 2 个')
    print('\n参与元分析: %d 个数据集' % len(Z))

    ds_names = sorted(Z)
    gi = {}
    for d in Z.values():
        for g in d:
            gi.setdefault(g, len(gi))
    G, D = len(gi), len(ds_names)
    M = np.full((G, D), np.nan)
    for j, ds in enumerate(ds_names):
        M[np.array([gi[g] for g in Z[ds]]), j] = np.array(list(Z[ds].values()))

    w = np.array([math.sqrt(deps[ds]['n']) if args.weight == 'sqrt_n' else 1.0 for ds in ds_names])
    W = np.where(np.isfinite(M), w, 0.0)
    num = np.nansum(M * W, axis=1)
    den = np.sqrt((W ** 2).sum(axis=1))
    with np.errstate(invalid='ignore', divide='ignore'):
        Zg = num / den
    n_ds = np.isfinite(M).sum(axis=1)

    pg = np.array([2.0 * (1.0 - ND.cdf(abs(z))) if np.isfinite(z) else 1.0 for z in Zg])
    qg = bh(pg)
    valid = n_ds >= args.min_datasets
    pg[~valid] = 1.0
    qg[~valid] = 1.0

    # ---- 置换校准：在数据集内部打乱标签，重建整条 Stouffer 链
    emp = {}
    if args.n_perm > 0:
        print('\n置换 %d 次建立经验零分布...' % args.n_perm)
        rng = np.random.default_rng(2026)
        null_abs = []
        for b in range(args.n_perm):
            Mp = np.full((G, D), np.nan)
            for j, ds in enumerate(ds_names):
                Xd = RAW[ds]['X']
                yp = rng.permutation(RAW[ds]['y'])
                t2, df2, _ = welch(Xd, yp)
                pv2 = np.array([t_p(float(a), float(c)) for a, c in zip(t2, df2)])
                pv2 = np.clip(pv2, 1e-300, 1.0)
                z2 = np.array([np.sign(ti) * (-ND.inv_cdf(max(1e-300, pi / 2.0)))
                               for ti, pi in zip(t2, pv2)])
                Mp[np.array([gi[g] for g in Z[ds]]), j] = z2
            W2 = np.where(np.isfinite(Mp), w, 0.0)
            num2 = np.nansum(Mp * W2, axis=1)
            den2 = np.sqrt((W2 ** 2).sum(axis=1))
            with np.errstate(invalid='ignore', divide='ignore'):
                Z2 = num2 / den2
            null_abs.append(np.abs(Z2[np.isfinite(Z2)]))
            if (b + 1) % 25 == 0:
                print('  %d/%d' % (b + 1, args.n_perm))
        null_abs = np.sort(np.concatenate(null_abs))
        print('  经验零分布 |Z| 的 95%% 分位 %.3f ; 99.9%% 分位 %.3f ; 最大 %.3f'
              % (np.percentile(null_abs, 95), np.percentile(null_abs, 99.9), null_abs.max()))
        # 经验 p：零分布中 |Z| >= 观测值的比例
        idx = np.searchsorted(null_abs, np.abs(Zg[np.isfinite(Zg)]), side='left')
        p_emp = np.ones(G)
        p_emp[np.isfinite(Zg)] = (1.0 + (len(null_abs) - idx)) / (1.0 + len(null_abs))
        q_emp = bh(p_emp)
        p_emp[~valid] = 1.0
        q_emp[~valid] = 1.0
        emp = dict(p_emp=p_emp, q_emp=q_emp,
                   null_q95=float(np.percentile(null_abs, 95)),
                   null_q999=float(np.percentile(null_abs, 99.9)))
        print('  经验校准后 q<0.05: %d ; q<0.01: %d'
              % (int((q_emp < 0.05).sum()), int((q_emp < 0.01).sum())))

    T = pd.DataFrame({'gene': list(gi.keys()), 'n_ds': n_ds.astype(int), 'Z': Zg,
                      'p': pg, 'q_bh': qg,
                      'p_emp': emp.get('p_emp', np.ones(G)),
                      'q_emp': emp.get('q_emp', np.ones(G)),
                      'mean_z': np.nanmean(M, axis=1),
                      'mean_abs_z': np.nanmean(np.abs(M), axis=1)})
    T = T.sort_values(['p', 'mean_abs_z'], ascending=[True, False])
    T.to_csv(os.path.join(args.out, 'stouffer.csv'), index=False)
    top = T.head(args.topk)
    top.to_csv(os.path.join(args.out, 'stouffer_top%d.csv' % args.topk), index=False)

    n_q05 = int((qg < 0.05).sum())
    n_q01 = int((qg < 0.01).sum())
    print('\n基因数 %d ; 覆盖>=%d 的 %d' % (G, args.min_datasets, int(valid.sum())))
    print('q<0.05: %d ; q<0.01: %d ; |Z|>5: %d' % (n_q05, n_q01, int((np.abs(Zg) > 5).sum())))
    print('覆盖度: 中位 %d, 最大 %d' % (int(np.median(n_ds)), int(n_ds.max())))

    mito_top = float(np.mean([bool(MITO.match(g)) for g in top['gene']]))
    mito_all = float(np.mean([bool(MITO.match(g)) for g in T['gene']]))
    print('\n线粒体/氧化磷酸化基因占比: top-%d %.1f%% vs 全体 %.1f%%'
          % (args.topk, 100 * mito_top, 100 * mito_all))

    summary = dict(n_datasets=len(Z), datasets=ds_names, n_genes=int(G),
                   n_valid=int(valid.sum()), min_datasets=args.min_datasets,
                   weight=args.weight, n_q05=n_q05, n_q01=n_q01,
                   coverage_median=int(np.median(n_ds)), coverage_max=int(n_ds.max()),
                   mito_top=mito_top, mito_all=mito_all, topk=args.topk,
                   n_perm=args.n_perm,
                   n_q_emp05=int((emp['q_emp'] < 0.05).sum()) if emp else None,
                   null_q95=emp.get('null_q95') if emp else None,
                   datasets_detail=deps)
    with open(os.path.join(args.out, 'stouffer_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print('\n前 20:')
    cols = ['gene', 'n_ds', 'Z', 'p', 'q_bh'] + (['p_emp', 'q_emp'] if args.n_perm > 0 else [])
    print(top.head(20)[cols].round(4).to_string(index=False))
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
