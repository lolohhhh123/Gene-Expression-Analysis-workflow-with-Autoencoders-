#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
25_ranking_comparison.py — 在同一聚合规则下比较 DAE-Lin 与各基线的排序一致性

输入
----
  --dae         : DAE-Lin 的逐数据集重要性（两种格式均可）
                   (a) 目录下 Full__<ds>__seed42.csv（来自 02）
                   (b) processed_* 目录，每个子目录一个 importance.csv
  --baselines   : 24_baselines.py 的输出目录（<ds>_<method>_importance.csv）

对每个方法
----------
  1. 固定基因池：在**该方法的全部数据集**上覆盖 >= ceil(0.5 × 数据集数) 的基因
  2. 逐数据集 z 均值聚合
  3. 跨数据集一致性：平均 pairwise Jaccard@K 及 chance ratio（观测/期望）
  4. LODO：丢一个数据集后 top-200 的 Jaccard

用法
----
    python3 25_ranking_comparison.py \
        --dae results/02_ablation_norm/per_dataset \
        --baselines results/24_baselines \
        --out results/25_comparison --topk 100 200 500 1000
"""
import argparse
import glob
import itertools
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

PAT_ABL = re.compile(r'^(?P<v>.+?)__(?P<ds>.+?)__seed(?P<s>\d+)\.csv$')


def load_dae(path):
    """返回 {dataset: {gene: importance}}"""
    per = {}
    if os.path.isdir(path) and glob.glob(os.path.join(path, '*.csv')):
        files = glob.glob(os.path.join(path, '*.csv'))
        abl = [f for f in files if PAT_ABL.match(os.path.basename(f))]
        if abl:
            for f in abl:
                m = PAT_ABL.match(os.path.basename(f))
                if m.group('v') != 'Full':
                    continue
                df = pd.read_csv(f)
                if len(df) < 100:
                    continue
                per[m.group('ds')] = dict(zip(df['gene'].astype(str), df['importance'].astype(float)))
            return per, 'ablation_files'
    # processed_* 结构
    for sub in sorted(os.listdir(path)):
        f = os.path.join(path, sub, 'importance.csv')
        if os.path.exists(f):
            df = pd.read_csv(f)
            col = 'importance_mean' if 'importance_mean' in df.columns else 'importance'
            per[sub] = dict(zip(df['gene'].astype(str), df[col].astype(float)))
    return per, 'processed_dirs'


def load_baselines(path):
    out = {}
    for f in glob.glob(os.path.join(path, '*_importance.csv')):
        base = os.path.splitext(os.path.basename(f))[0]
        m = re.match(r'^(?P<ds>.+?)_(?P<method>sparse_pca|pca_logit|lasso|elastic_net)_importance$', base)
        if not m:
            continue
        df = pd.read_csv(f)
        out.setdefault(m.group('method'), {})[m.group('ds')] = \
            dict(zip(df['gene'].astype(str), df['importance'].astype(float)))
    return out


def z_aggregate(per_ds):
    zs = {}
    for ds, d in per_ds.items():
        v = np.array(list(d.values()), dtype=float)
        pos = v[v > 0]
        off = pos.min() * 0.01 if len(pos) else 1e-6
        lg = np.log1p(v)
        sd = lg.std()
        zs[ds] = dict(zip(d.keys(), (lg - lg.mean()) / sd if sd > 0 else np.zeros_like(lg)))
    return zs


def aggregate(per_ds, min_ds):
    zs = z_aggregate(per_ds)
    genes = set()
    for z in zs.values():
        genes |= set(z)
    rows = []
    for g in genes:
        v = [z[g] for z in zs.values() if g in z]
        if len(v) >= min_ds:
            rows.append((g, float(np.mean(v))))
    rows.sort(key=lambda t: -t[1])
    return [g for g, _ in rows], zs


def jacc(a, b, k):
    A, B = set(a[:k]), set(b[:k])
    return len(A & B) / max(1, len(A | B))


def chance_ratio(per_ds, ranks, k):
    obs, exp = [], []
    for a, b in itertools.combinations(sorted(per_ds), 2):
        A, B = set(ranks[a][:k]), set(ranks[b][:k])
        u = len(A | B)
        if u:
            obs.append(len(A & B) / u)
        G = len(set(per_ds[a]) & set(per_ds[b]))
        kk = min(k, G)
        if G > 1000 and kk > 0:
            exp.append(kk * kk / (2.0 * kk * G - kk * kk))
    if not obs or not exp:
        return np.nan, np.nan
    o, e = float(np.mean(obs)), float(np.mean(exp))
    return o, (o / e if e > 0 else np.nan)


def evaluate(per_ds, label, topk):
    n = len(per_ds)
    min_ds = max(2, int(math.ceil(0.5 * n)))
    genes, zs = aggregate(per_ds, min_ds)
    kk_max = max(topk)
    # 每个数据集自己的排序（按该数据集内的 z 值降序），不是全局顺序
    ranks = {ds: [g for g in sorted(zs[ds], key=lambda g: -zs[ds][g])][:kk_max] for ds in zs}
    row = dict(method=label, n_datasets=n, min_ds=min_ds, n_genes=len(genes))
    for k in topk:
        o, r = chance_ratio(per_ds, ranks, k)
        row['jaccard_top%d' % k] = round(o, 5)
        row['ratio_top%d' % k] = round(r, 4)
    # LODO
    vals = []
    ref = set(genes[:200])
    for ds in sorted(per_ds):
        sub = {x: y for x, y in per_ds.items() if x != ds}
        g2, _ = aggregate(sub, max(2, int(math.ceil(0.5 * (n - 1)))))
        vals.append(jacc(list(ref), g2, 200))
    row['lodo_mean'] = round(float(np.mean(vals)), 4)
    row['lodo_sd'] = round(float(np.std(vals)), 4)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dae', required=True)
    ap.add_argument('--baselines', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--topk', nargs='+', type=int, default=[100, 200, 500, 1000])
    ap.add_argument('--restrict_common', action='store_true',
                    help='所有方法限制在各数据集共有的基因上，保证同源比较')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dae, how = load_dae(args.dae)
    print('DAE-Lin: %d 个数据集（%s）' % (len(dae), how))

    base = load_baselines(args.baselines)
    for method, per in sorted(base.items()):
        print('%-12s: %d 个数据集' % (method, len(per)))

    if args.restrict_common:
        # 每个数据集取所有方法共有的基因，再各自重排，保证同源比较
        all_methods = [dae] + [base[m] for m in sorted(base)]
        common = {}
        for ds in dae:
            sets = [set(m[ds]) for m in all_methods if ds in m]
            if len(sets) == len(all_methods):
                common[ds] = set.intersection(*sets)
        dae = {ds: {g: v for g, v in d.items() if g in common.get(ds, set())}
               for ds, d in dae.items() if ds in common}
        base = {m: {ds: {g: v for g, v in d.items() if g in common.get(ds, set())}
                    for ds, d in per.items() if ds in common}
                for m, per in base.items()}
        print('共同基因池模式：%d 个数据集，交集基因中位 %d'
              % (len(common), int(np.median([len(v) for v in common.values()])) if common else 0))

    rows = [evaluate(dae, 'DAE-Lin', args.topk)]
    for method, per in sorted(base.items()):
        rows.append(evaluate(per, method, args.topk))

    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(args.out, 'ranking_comparison.csv'), index=False)
    print()
    cols = ['method', 'n_datasets', 'n_genes'] + ['ratio_top%d' % k for k in args.topk] + ['lodo_mean', 'lodo_sd']
    print(T[cols].to_string(index=False))
    with open(os.path.join(args.out, 'comparison_args.json'), 'w', encoding='utf-8') as fh:
        json.dump(vars(args), fh, ensure_ascii=False, indent=2)
    print('\n输出:', args.out)


if __name__ == '__main__':
    sys.exit(main())
