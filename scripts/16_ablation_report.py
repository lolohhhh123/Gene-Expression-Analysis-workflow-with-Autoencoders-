#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
16_ablation_report.py — 从已保存的逐数据集重要性重算消融汇总（不重训）

为什么需要
----------
02 的逐数据集结果（per_dataset/*.csv）已经落盘。Jaccard、Spearman、误差棒都可以
从这些文件重算，不需要再跑 GPU。这样可以：
  - 给单 seed 的结果加上**数据集层面 bootstrap 的误差棒**（回答"差异是否超过抽样波动"）；
  - 在补跑出错变体（如 nonlinear）后，直接把新结果合并进汇总；
  - 将来加跑更多 seed 时，自动给出 seed 间 mean ± SD。

用法
----
    python3 16_ablation_report.py --dir results/02_ablation --bootstrap 500
"""
import argparse
import glob
import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd

TOPK = [100, 200, 500, 1000]


def load_per_dataset(root):
    """返回 {(variant, seed): {dataset: {gene: importance}}}"""
    out = {}
    pat = re.compile(r'^(?P<v>.+?)__(?P<ds>.+?)__seed(?P<s>\d+)\.csv$')
    for f in glob.glob(os.path.join(root, 'per_dataset', '*.csv')):
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        df = pd.read_csv(f)
        if 'gene' not in df.columns or 'importance' not in df.columns:
            continue
        # 维度体检：非线性 bug 的特征是基因数异常少
        if len(df) < 100:
            print('  !! %s 只有 %d 个基因，疑似维度错误，跳过'
                  % (os.path.basename(f), len(df)))
            continue
        out.setdefault((m.group('v'), int(m.group('s'))), {})[m.group('ds')] = \
            dict(zip(df['gene'].astype(str), df['importance']))
    return out


def rank_lists(per_ds):
    return {ds: [g for g, _ in sorted(d.items(), key=lambda kv: -kv[1])]
            for ds, d in per_ds.items()}


def mean_jaccard_ratio(per_ds, k):
    """观测 Jaccard / 均匀随机期望。期望 = k^2 / (2kG - k^2)，G = 两数据集共享基因数。
    比值 <1 表示排序低于随机（平台特异），>1 表示跨数据集一致性好。"""
    names = sorted(per_ds)
    obs, exp = [], []
    for a, b in itertools.combinations(names, 2):
        A = set(per_ds[a][:k])
        B = set(per_ds[b][:k])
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


def mean_pairwise_jaccard(lists, k):
    lst = [set(r[:k]) for r in lists]
    if len(lst) < 2:
        return np.nan
    vals = []
    for a, b in itertools.combinations(lst, 2):
        u = len(a | b)
        if u:
            vals.append(len(a & b) / u)
    return float(np.mean(vals)) if vals else np.nan


def spearman(a, b):
    ra = np.asarray(pd.Series(a).rank().to_numpy(), dtype=float)
    rb = np.asarray(pd.Series(b).rank().to_numpy(), dtype=float)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den else np.nan


def aggregate(per_ds, min_datasets=3):
    zs = {}
    for ds, d in per_ds.items():
        genes = list(d)
        v = np.array([d[g] for g in genes], dtype=float)
        pos = v[v > 0]
        off = pos.min() * 0.01 if len(pos) else 1e-6
        lg = np.log(v + off)
        sd = lg.std()
        zs[ds] = dict(zip(genes, (lg - lg.mean()) / sd if sd > 0 else np.zeros_like(lg)))
    genes = set()
    for d in zs.values():
        genes |= set(d)
    rows = []
    for g in genes:
        v = [d[g] for d in zs.values() if g in d]
        if len(v) >= min_datasets:
            rows.append((g, float(np.mean(v))))
    rows.sort(key=lambda x: -x[1])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--bootstrap', type=int, default=300)
    ap.add_argument('--min_datasets', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    out_dir = args.out or args.dir
    os.makedirs(out_dir, exist_ok=True)

    data = load_per_dataset(args.dir)
    if not data:
        raise SystemExit('没有可用的逐数据集文件: %s/per_dataset' % args.dir)
    variants = sorted({v for v, _ in data})
    seeds = sorted({s for _, s in data})
    print('变体: %s' % ', '.join(variants))
    print('seed: %s' % seeds)

    rows = []
    for seed in seeds:
        full = aggregate(data.get(('Full', seed), {}), args.min_datasets) \
            if ('Full', seed) in data else []
        pos_full = {g: i for i, (g, _) in enumerate(full)}
        for v in variants:
            if (v, seed) not in data:
                continue
            per_ds = data[(v, seed)]
            lists = list(rank_lists(per_ds).values())
            row = dict(variant=v, seed=seed, n_datasets=len(lists))
            rng = np.random.default_rng(seed)
            for k in TOPK:
                row['Jaccard_top%d' % k] = mean_pairwise_jaccard(lists, k)
                _, ratio = mean_jaccard_ratio(rank_lists(per_ds), k)
                row['JaccardRatio_top%d' % k] = ratio
                if args.bootstrap > 0 and len(lists) >= 3:
                    vals = []
                    for b in range(args.bootstrap):
                        pick = rng.integers(0, len(lists), len(lists))
                        vals.append(mean_pairwise_jaccard([lists[i] for i in pick], k))
                    vals = [x for x in vals if np.isfinite(x)]
                    row['Jaccard_top%d_sd' % k] = float(np.std(vals)) if vals else np.nan
            agg = aggregate(per_ds, args.min_datasets)
            common = [g for g, _ in agg if g in pos_full]
            if len(common) > 10:
                pos_self = {g: i for i, (g, _) in enumerate(agg)}
                row['Spearman_vs_Full'] = spearman(
                    [pos_self[g] for g in common], [pos_full[g] for g in common])
            else:
                row['Spearman_vs_Full'] = np.nan
            row['n_aggregated'] = len(agg)
            rows.append(row)

    S = pd.DataFrame(rows).sort_values(['variant', 'seed'])
    csv_out = os.path.join(out_dir, 'ablation_summary_recomputed.csv')
    S.to_csv(csv_out, index=False)

    print('\n=== 重算汇总（bootstrap=%d）===' % args.bootstrap)
    cols = ['variant'] + [c for c in S.columns
                           if c in ('Jaccard_top500', 'JaccardRatio_top500', 'Spearman_vs_Full')]
    print(S[cols].round(4).to_string(index=False))

    if S['seed'].nunique() > 1:
        agg = S.groupby('variant')[[c for c in S.columns if c.startswith('Jaccard') or c == 'Spearman_vs_Full']] \
            .agg(['mean', 'std']).round(5)
        agg.to_csv(os.path.join(out_dir, 'ablation_summary_seed_mean_sd.csv'))
        print('\n=== seed 间 mean ± SD ===')
        print(agg.to_string())
    else:
        print('\n只有 1 个 seed，seed 间 SD 无法计算；上面的 *_sd 是**数据集 bootstrap** 的标准差，'
              '可用作误差棒（回答"变体差异是否超过数据集抽样波动"）。')

    with open(os.path.join(out_dir, 'ablation_report_args.json'), 'w', encoding='utf-8') as fh:
        json.dump(vars(args), fh, ensure_ascii=False, indent=2)
    print('\n输出:', csv_out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
