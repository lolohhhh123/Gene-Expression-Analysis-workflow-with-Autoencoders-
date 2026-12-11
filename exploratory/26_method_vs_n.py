#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
26_method_vs_n.py — 方法间比较是否随数据集数量 N 改变

问题
----
ratio（跨数据集一致性）和 LODO 都随数据集数量上升。在 N=20 上方法 A 低于方法 B，
不代表全量下仍然如此。本脚本对每个 N 做多次随机子采样，报告每个方法的 metric(N)，
用来判断方法排序是否稳定。

用法
----
    python3 26_method_vs_n.py \
        --dae results/02_ablation_norm/per_dataset \
        --baselines results/24_baselines_full \
        --out results/26_vs_n --reps 5 --topk 500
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
PAT_BASE = re.compile(r'^(?P<ds>.+?)_(?P<method>sparse_pca|pca_logit|lasso|elastic_net)_importance$')
JUNK_OK = True


def load_dae(path):
    per = {}
    files = glob.glob(os.path.join(path, '*.csv'))
    for f in files:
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


def zscores(per):
    """预先算好每个数据集的 z（与 N 无关，可复用）。"""
    out = {}
    for ds, d in per.items():
        v = np.array(list(d.values()), dtype=float)
        lg = np.log1p(v)
        sd = lg.std()
        out[ds] = dict(zip(d.keys(), (lg - lg.mean()) / sd if sd > 0 else np.zeros_like(lg)))
    return out


def agg_from_z(zs, names, min_ds):
    genes = set()
    for n in names:
        genes |= set(zs[n])
    rows = []
    for g in genes:
        v = [zs[n][g] for n in names if g in zs[n]]
        if len(v) >= min_ds:
            rows.append((g, float(np.mean(v))))
    rows.sort(key=lambda t: -t[1])
    return [g for g, _ in rows]


def ratio_at(zs, names, k):
    ranks = {n: sorted(zs[n], key=lambda g: -zs[n][g])[:k] for n in names}
    obs, exp = [], []
    for a, b in itertools.combinations(names, 2):
        A, B = set(ranks[a]), set(ranks[b])
        u = len(A | B)
        if u:
            obs.append(len(A & B) / u)
        G = len(set(zs[a]) & set(zs[b]))
        kk = min(k, G)
        if G > 1000 and kk > 0:
            exp.append(kk * kk / (2.0 * kk * G - kk * kk))
    if not obs or not exp:
        return np.nan
    o, e = float(np.mean(obs)), float(np.mean(exp))
    return o / e if e > 0 else np.nan


def lodo_at(zs, names, k=200):
    min_ds = max(2, int(math.ceil(0.5 * len(names))))
    ref = set(agg_from_z(zs, names, min_ds)[:k])
    vals = []
    for n in names:
        sub = [x for x in names if x != n]
        md = max(2, int(math.ceil(0.5 * len(sub))))
        t = set(agg_from_z(zs, sub, md)[:k])
        vals.append(len(ref & t) / max(1, len(ref | t)))
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dae', required=True)
    ap.add_argument('--baselines', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--topk', type=int, default=500)
    ap.add_argument('--ns', nargs='+', type=int, default=[4, 6, 8, 10, 15, 20])
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dae = load_dae(args.dae)
    methods = {'DAE-Lin': zscores(dae)}
    for m, per in load_baselines(args.baselines).items():
        methods[m] = zscores(per)
    names_all = sorted(set.intersection(*[set(z) for z in methods.values()]))
    print('共有数据集 %d 个: %s' % (len(names_all), ','.join(names_all)))

    rng = np.random.default_rng(args.seed)
    rows = []
    for m, zs in methods.items():
        for n in args.ns:
            n = min(n, len(names_all))
            reps = 1 if n == len(names_all) else args.reps
            r_list, l_list = [], []
            for _ in range(reps):
                names = names_all if n == len(names_all) else list(rng.choice(names_all, n, replace=False))
                r_list.append(ratio_at(zs, names, args.topk))
                l_list.append(lodo_at(zs, names))
            rows.append(dict(method=m, N=n, reps=reps,
                             ratio=round(float(np.nanmean(r_list)), 4),
                             ratio_sd=round(float(np.nanstd(r_list)), 4),
                             lodo=round(float(np.mean(l_list)), 4),
                             lodo_sd=round(float(np.std(l_list)), 4)))
            print('  %-12s N=%-3d ratio=%.3f  lodo=%.3f' % (m, n, np.nanmean(r_list), np.mean(l_list)))

    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(args.out, 'method_vs_n.csv'), index=False)
    print()
    for metric in ('ratio', 'lodo'):
        piv = T.pivot(index='method', columns='N', values=metric)
        print('=== %s by N ===' % metric)
        print(piv.round(3).to_string())
        print()
    with open(os.path.join(args.out, 'vs_n_args.json'), 'w', encoding='utf-8') as fh:
        json.dump(vars(args), fh, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    sys.exit(main())
