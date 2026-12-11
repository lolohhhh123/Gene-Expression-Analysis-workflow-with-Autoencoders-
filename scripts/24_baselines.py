#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
24_baselines.py — 在同一批归一数据集上重跑传统基线，使跨方法比较与主分析同源

为什么需要
----------
论文里的跨方法比较（sparse PCA / LASSO / elastic net / PCA+logistic）必须与 DAE-Lin 使用
**完全相同的输入、相同的聚合规则**，否则两套数字不可比，手稿里也不能出现"新旧"之说。

实现
----
对每个数据集（同一个 normalized 目录、同一预处理）：
  sparse_pca : SparsePCA 主成分，importance_g = sum_k |loading_gk| * var_k
  pca_logit  : PCA + 逻辑回归，importance_g = sum_k |loading_gk| * |coef_k|
  lasso      : L1 逻辑回归，importance_g = |coef_g|
  elastic_net: L1+L2 逻辑回归，importance_g = |coef_g|
输出与 DAE-Lin 相同的 <dataset>_<method>_importance.csv，可直接交给聚合/比较脚本。

用法
----
    python3 24_baselines.py --input normalized_symbols --out results/24_baselines \
        --methods sparse_pca,pca_logit,lasso,elastic_net --device cpu
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

try:
    from sklearn.decomposition import PCA
    try:
        from sklearn.decomposition import MiniBatchSparsePCA as _SparsePCA
        SPCA_KIND = 'minibatch'
    except Exception:
        from sklearn.decomposition import SparsePCA as _SparsePCA
        SPCA_KIND = 'full'
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, SGDClassifier
    from sklearn.preprocessing import StandardScaler
    HAS_SK = True
except Exception:
    HAS_SK = False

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


def preprocess(X, max_genes=20000):
    X = np.asarray(X, dtype=np.float32)
    if X.max() > 100:
        mn = X.min()
        if mn < 0:
            X = X - mn
        X = np.log2(X + 1.0)
    if X.shape[1] > max_genes:
        idx = np.argsort(-X.var(0))[:max_genes]
        X = X[:, idx]
        keep = idx
    else:
        keep = np.arange(X.shape[1])
    X = StandardScaler().fit_transform(X)
    return X, keep


def fit_method(X, y, method, seed=42, fixed=False):
    n_comp = int(min(32, X.shape[1] - 1, max(2, X.shape[0] // 5)))
    if method == 'sparse_pca':
        # 与原实现一致：alpha=0.1, n_components=32；用 MiniBatch 版本控制耗时
        if SPCA_KIND == 'minibatch':
            m = _SparsePCA(n_components=n_comp, alpha=0.1, batch_size=128,
                           max_iter=100, random_state=seed)
        else:
            m = _SparsePCA(n_components=n_comp, alpha=0.1, max_iter=200, random_state=seed)
        m.fit(X)
        load = np.abs(m.components_).T
        return (load * m.components_.var(axis=1)).sum(axis=1)
    if method == 'pca_logit':
        p = PCA(n_components=n_comp, random_state=seed)
        Z = p.fit_transform(X)
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(Z, y)
        load = np.abs(p.components_).T
        return (load * np.abs(clf.coef_[0])).sum(axis=1)
    if method == 'lasso':
        # liblinear + 交叉验证选 C（原实现即用 liblinear）；固定 C 会在高维小样本下把系数全压成 0
        # 固定 C 网格，由强正则向弱正则搜索，取第一个使非零系数 >= 100 的解。
        # 不用 CV 选出的 C 做倍数放大：CV 可能选出极小的 C，放大 30 倍仍然全零。
        coef = None
        grid = (1.0,) if fixed else (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
        for C in grid:
            clf = LogisticRegression(penalty='l1', solver='liblinear', C=C,
                                     max_iter=3000, random_state=seed)
            clf.fit(X, y)
            coef = np.abs(clf.coef_[0])
            if int((coef > 0).sum()) >= 100:
                break
        return coef
    if method == 'elastic_net':
        # 原实现用 saga + CV；这里用 SGD 的 elastic net，并自适应选 alpha，
        # 使非零系数落在 50~2000 之间（否则解几乎是稠密的，排序无意义）
        best = None
        grid = (1e-2,) if fixed else (1e-2, 3e-2, 1e-1, 3e-1, 1.0)
        for a in grid:
            clf = SGDClassifier(loss='log_loss', penalty='elasticnet', l1_ratio=0.5,
                                alpha=a, max_iter=3000, tol=1e-4, random_state=seed)
            clf.fit(X, y)
            coef = np.abs(clf.coef_[0])
            nz = int((coef > 0).sum())
            best = coef
            if 50 <= nz <= 2000:
                break
        return best
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--methods', default='sparse_pca,pca_logit,lasso,elastic_net')
    ap.add_argument('--max_genes', type=int, default=5000,
                    help='基线统一在方差 top-N 基因上运行（DAE-Lin 可用更多，chance ratio 已按各自基因空间归一）')
    ap.add_argument('--min_samples', type=int, default=6)
    ap.add_argument('--min_class', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--fixed_hyper', action='store_true',
                    help='所有数据集使用同一组超参（lasso C=1.0, elastic net alpha=0.01），不做逐数据集调参')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if not HAS_SK:
        raise SystemExit('需要 scikit-learn')

    files, seen = [], set()
    for root in args.input:
        if not os.path.isdir(root):
            continue
        for f in sorted(glob.glob(os.path.join(root, '*.csv')) +
                        glob.glob(os.path.join(root, '*.xlsx'))):
            ds = os.path.splitext(os.path.basename(f))[0]
            if ds in seen or '_htr2c' in f:
                continue
            seen.add(ds)
            files.append((ds, f))
    if args.smoke:
        files = files[:2]

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    meta = []
    for ds, f in files:
        try:
            X, y, genes = load_matrix(f)
        except Exception as e:
            print('skip %-14s %s' % (ds, e)); continue
        if len(y) < args.min_samples or min((y == 1).sum(), (y == 0).sum()) < args.min_class:
            print('skip %-14s n=%d (%d/%d)' % (ds, len(y), (y == 1).sum(), (y == 0).sum()))
            continue
        Xz, keep = preprocess(X, args.max_genes)
        gk = [genes[i] for i in keep]
        for m in methods:
            t0 = time.time()
            try:
                imp = fit_method(Xz, y, m, args.seed, fixed=args.fixed_hyper)
            except Exception as e:
                print('  %-14s %-12s 失败: %s' % (ds, m, e)); continue
            if imp.shape[0] != len(gk):
                print('  %-14s %-12s 维度不符，跳过' % (ds, m)); continue
            out = pd.DataFrame({'gene': gk, 'importance': imp}) \
                .sort_values('importance', ascending=False)
            out.to_csv(os.path.join(args.out, '%s_%s_importance.csv' % (ds, m)), index=False)
            nz = int((np.asarray(imp) > 0).sum())
            if nz < 20:
                print('    !! 警告: %s 在 %s 上只有 %d 个非零系数，该方法的排序不可用'
                      % (m, ds, nz))
            meta.append(dict(dataset=ds, method=m, n=len(y), n_genes=len(gk), n_nonzero=nz,
                             seconds=round(time.time() - t0, 1)))
            print('  %-14s %-12s n=%-4d genes=%-6d nonzero=%-6d %.1fs'
                  % (ds, m, len(y), len(gk), nz, time.time() - t0))

    if meta:
        pd.DataFrame(meta).to_csv(os.path.join(args.out, 'baseline_meta.csv'), index=False)
    with open(os.path.join(args.out, 'baseline_args.json'), 'w', encoding='utf-8') as fh:
        json.dump(vars(args), fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
