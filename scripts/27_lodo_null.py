#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
27_lodo_null.py — 置换校准的 LODO 稳定性

思路
----
观测统计量：留一数据集后，聚合排序 top-K 与完整聚合排序 top-K 的 Jaccard 平均值。
零模型：保持每个数据集的缺失结构与边际分布不变，只把该数据集内的基因标签独立打乱，
        重算同一统计量。重复 B 次得到零分布。
输出：观测值、零模型均值/SD、z 分数、经验 p 值。

这样 LODO 不再需要被解释成"共有基因数"，而是"排序稳定性是否超过无基因特异性信号的基线"。

用法
----
    python3 27_lodo_null.py --dae results/02_ablation_norm/per_dataset \
        --baselines results/24_baselines_fixed --out results/27_lodo_null \
        --topk 100 200 500 --perms 200
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', message='Mean of empty slice')
warnings.filterwarnings('ignore', category=RuntimeWarning)

PAT_ABL = re.compile(r'^(?P<v>.+?)__(?P<ds>.+?)__seed(?P<s>\d+)\.csv$')
PAT_BASE = re.compile(r'^(?P<ds>.+?)_(?P<method>sparse_pca|pca_logit|lasso|elastic_net)_importance$')


def load_dae(path):
    per = {}
    for f in glob.glob(os.path.join(path, '*.csv')):
        m = PAT_ABL.match(os.path.basename(f))
        if not m or m.group('v') != 'Full':
            continue
        df = pd.read_csv(f)
        if len(df) < 100:
            continue
        per[m.group('ds')] = dict(zip(df['gene'].astype(str), df['importance'].astype(float)))
    return per


def load_baselines(path):
    out = {}
    for f in glob.glob(os.path.join(path, '*_importance.csv')):
        m = PAT_BASE.match(os.path.splitext(os.path.basename(f))[0])
        if not m:
            continue
        df = pd.read_csv(f)
        out.setdefault(m.group('method'), {})[m.group('ds')] = \
            dict(zip(df['gene'].astype(str), df['importance'].astype(float)))
    return out


def to_matrix(per):
    """返回 (基因列表, G x D 的 z 矩阵, 数据集名)"""
    names = sorted(per)
    genes = sorted(set().union(*[set(d) for d in per.values()]))
    idx = {g: i for i, g in enumerate(genes)}
    M = np.full((len(genes), len(names)), np.nan, dtype=np.float32)
    for j, ds in enumerate(names):
        d = per[ds]
        v = np.array(list(d.values()), dtype=np.float64)
        lg = np.log1p(v)
        sd = lg.std()
        z = (lg - lg.mean()) / sd if sd > 0 else np.zeros_like(lg)
        for g, val in zip(d.keys(), z):
            M[idx[g], j] = val
    return genes, M, names


def agg_order(M, cols, min_ds):
    sub = M[:, cols]
    cnt = np.sum(~np.isnan(sub), axis=1)
    cnt_safe = np.where(cnt == 0, 1, cnt)
    avg = np.nansum(sub, axis=1) / cnt_safe
    ok = cnt >= min_ds
    order = np.argsort(-np.where(ok, avg, -np.inf))
    n_ok = int(ok.sum())
    return order[:n_ok]


def lodo_stat(M, k, min_ds, drop=None):
    cols = [j for j in range(M.shape[1]) if drop is None or j != drop]
    md = max(2, int(math.ceil(0.5 * len(cols))))
    full = set(agg_order(M, cols, md)[:k])
    vals = []
    for j in cols:
        rest = [c for c in cols if c != j]
        md2 = max(2, int(math.ceil(0.5 * len(rest))))
        t = set(agg_order(M, rest, md2)[:k])
        vals.append(len(full & t) / max(1, len(full | t)))
    return float(np.mean(vals))


def calibrated(M, k, min_ds, perms, rng):
    obs = lodo_stat(M, k, min_ds)
    null = np.empty(perms)
    G, D = M.shape
    for b in range(perms):
        Mp = M.copy()
        for j in range(D):
            col = Mp[:, j]
            pos = np.where(~np.isnan(col))[0]
            vals = col[pos].copy()
            rng.shuffle(vals)
            col[pos] = vals
            Mp[:, j] = col
        null[b] = lodo_stat(Mp, k, min_ds)
    mu, sd = float(null.mean()), float(null.std(ddof=1))
    z = (obs - mu) / sd if sd > 0 else np.nan
    p = (1 + int((null >= obs).sum())) / (perms + 1)
    return dict(obs=round(obs, 4), null_mean=round(mu, 4), null_sd=round(sd, 4),
                excess=round(obs - mu, 4),
                degenerate=int(mu > 0.95),
                z=round(z, 3) if np.isfinite(z) else np.nan,
                p_perm=round(p, 4), k=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dae', required=True)
    ap.add_argument('--baselines', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--topk', nargs='+', type=int, default=[100, 200, 500])
    ap.add_argument('--perms', type=int, default=200)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--smoke', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    methods = {'DAE-Lin': load_dae(args.dae)}
    if args.baselines and os.path.isdir(args.baselines):
        methods.update(load_baselines(args.baselines))
    if args.smoke:
        methods = dict(list(methods.items())[:args.smoke])
        args.perms = min(args.perms, 20)

    rng = np.random.default_rng(args.seed)
    rows = []
    for name, per in methods.items():
        if len(per) < 4:
            print('跳过', name, '(数据集不足)')
            continue
        genes, M, names = to_matrix(per)
        min_ds = max(2, int(math.ceil(0.5 * len(names))))
        print('%-12s G=%-6d D=%-3d min_ds=%d' % (name, len(genes), len(names), min_ds))
        for k in args.topk:
            r = calibrated(M, k, min_ds, args.perms, rng)
            r['method'] = name
            rows.append(r)
            print('   top-%-5d obs=%.3f null=%.3f±%.3f excess=%+.3f z=%.2f p=%.4f%s'
                  % (k, r['obs'], r['null_mean'], r['null_sd'], r['excess'], r['z'], r['p_perm'],
                     '  [退化：零模型接近1]' if r['degenerate'] else ''))

    T = pd.DataFrame(rows)[['method', 'k', 'obs', 'null_mean', 'null_sd', 'excess',
                            'degenerate', 'z', 'p_perm']]
    T.to_csv(os.path.join(args.out, 'lodo_null.csv'), index=False)
    print()
    print(T.to_string(index=False))
    with open(os.path.join(args.out, 'args.json'), 'w', encoding='utf-8') as fh:
        json.dump(vars(args), fh, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    sys.exit(main())
